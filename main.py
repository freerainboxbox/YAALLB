"""YAALLB server entrypoint.

Hosts the OpenAI-compatible surface: /v1/chat/completions decodes the model
ID, schedules a provider/model under a VRAM budget, and reverse-proxies the
request to the resolved provider; /v1/models aggregates the model lists of
every provider.
"""

import argparse
import asyncio
import functools
import json
import os
import select
import shutil
import subprocess
import sys
import termios
import tty
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import httpx
from fastapi import FastAPI
from starlette.responses import JSONResponse, Response, StreamingResponse

import log
from abstractions.load_options import LoadOptions
from abstractions.provider import Provider
from abstractions.routing import lookup_model
from providers.dflash import DflashProvider
from providers.dflash_cache import ensure_dflash_cache
from providers.dwarfstar import (
    DwarfStarProvider,
    build_dwarfstar_estimators,
    warm_dwarfstar_estimates,
)
from providers.llama_cpp import LlamaCppProvider
from providers.lmstudio import LMStudioProvider
from providers.mlx_lm import MlxLmProvider
from providers.mlx_vlm import MlxVlmProvider
from providers.omlx import OmlxProvider
from providers.splash import SplashProvider
from scheduling import ModelNotFound, Scheduler
import uvicorn

DEFAULT_WIRED_LIMIT_MIB = 24576
DEFAULT_CTX_LENGTH = 4096
STARTUP_ATTEMPTS = 10

DEFAULT_YAALLB_CONFIG = {
    "address": "127.0.0.1",
    "port": 4343,
    "ctx_length": DEFAULT_CTX_LENGTH,
}

# Providers whose non-200 must be relayed to the client rather than retried as
# a readiness signal:
#   - lms answers /chat/completions while models load, and only its 404 means
#     "still loading" (see the branch that handles it);
#   - ds4-server loads its GGUF at launch, so loadModel here does not mark a
#     model loaded until /v1/models already answers (wait_server_ready): by the
#     time a request is forwarded, everything it says about this request is
#     final. Retrying a deterministic 400 ten times only hides it.
#   - mlx-vlm, omlx, and splash verify model readiness (/health model_ready=True,
#     POST /v1/models/{id}/load, or GET /ready == 200) before loadModel returns,
#     so any non-200 on /chat/completions is an upstream error for this request.
# llama_cpp, dflash-mlx, and mlx-lm keep being treated as still starting up on a non-200.
_RELAYS_UPSTREAM_ERRORS = ("lms", "ds4", "mlx-vlm", "omlx", "splash")

# Spawned subprocess providers whose load_state tracks readiness on connection
# and startup retries.
_SPAWNED_PROVIDERS = ("llama_cpp", "ds4", "dflash-mlx", "mlx-lm", "mlx-vlm", "omlx", "splash")

PROVIDER_TYPES = {
    "lms": LMStudioProvider,
    "ds4": DwarfStarProvider,
    "llama_cpp": LlamaCppProvider,
    "dflash-mlx": DflashProvider,
    "mlx-lm": MlxLmProvider,
    "mlx-vlm": MlxVlmProvider,
    "omlx": OmlxProvider,
    "splash": SplashProvider,
}

# YAALLB-internal per-model override keys: they configure YAALLB behavior
# (ctx_length, on_start preload, streaming policy, manual VRAM override) and
# must never be forwarded to the upstream chat-completions API.
INTERNAL_OVERRIDE_KEYS = frozenset(
    {"ctx_length", "on_start", "allow_non_streaming", "supports_streaming", "vram_mib"}
)


def _default_max_tokens(provider: Provider) -> int | None:
    """Upstream max_tokens default for spawned providers that declare a
    provider-level context length (dflash/llama_cpp/ds4): their CLI fallback
    is often a small value (e.g. dflash's --max-tokens default 512) that stops
    generation mid-thought, so default to the provider's generation capacity.
    LM Studio has no provider-level ctx_length and keeps its own default, so
    this returns None there and no max_tokens default is injected."""
    provider_ctx = getattr(provider, "ctx_length", None)
    return provider_ctx if provider_ctx else None


def _forward_body(body: dict, overrides: dict, provider: Provider) -> dict:
    """Build the upstream chat-completions body: the client body + non-
    internal model overrides as defaults, defaulting max_tokens to the
    provider's generation capacity so a spawned provider never falls back to a
    small CLI max_tokens and stops mid-thought. An explicit client max_tokens
    is always respected (setdefault only fills when absent).

    The model id is rewritten to the spelling the engine knows, which is the
    client's own unless the provider publishes ids its engine does not answer
    to (ds4's `custom-prefix`)."""
    forward_body = dict(body)
    for key, value in overrides.items():
        if key in INTERNAL_OVERRIDE_KEYS:
            continue
        forward_body.setdefault(key, value)
    default_max_tokens = _default_max_tokens(provider)
    if default_max_tokens is not None:
        forward_body.setdefault("max_tokens", default_max_tokens)
    model_id = forward_body.get("model")
    if isinstance(model_id, str):
        forward_body["model"] = provider.upstream_model_id(model_id)
    return forward_body


# ctrl+e (ENQ, byte 0x05) triggers a manual prune of all idle models.
CTRL_E = b"\x05"


async def _aclose_quietly(client: "httpx.AsyncClient") -> None:
    """Close an upstream client without letting the close cancel the request.

    A client disconnect reaches us as a cancellation of this very task, so a
    plain `await client.aclose()` on the way out can be re-cancelled and never
    return. Shielded, the connection still gets closed and a failing close
    never masks the request's own outcome.
    """
    with anyio.CancelScope(shield=True):
        try:
            await client.aclose()
        except Exception:
            pass


async def input_monitor(scheduler: "Scheduler") -> None:
    """Watch stdin for ctrl+e and evict every idle (non-serving) model.

    ctrl+e is not a signal, so it needs an input loop rather than a signal
    handler. We put stdin in cbreak mode (per-character delivery, echo kept)
    and read one byte at a time off the event loop; on 0x05 we ask the
    scheduler to evict_idle(). If stdin is not a TTY (headless, background,
    piped, or a test harness) the monitor silently no-ops.
    """
    try:
        fd = sys.stdin.fileno()
        if not os.isatty(fd):
            return
        old_attrs = termios.tcgetattr(fd)
        tty.setcbreak(fd)
    except Exception:
        return
    loop = asyncio.get_running_loop()
    try:
        while True:
            # Non-blocking poll (bounded by a 1s select timeout) so the loop
            # stays cancellable; each select call is off-thread, so no thread
            # is ever parked on an uninterruptible blocking read.
            ready, _, _ = await loop.run_in_executor(
                None, functools.partial(select.select, [fd], [], [], 1.0)
            )
            if ready:
                data = os.read(fd, 1)
                if not data:
                    break
                if data == CTRL_E:
                    log.info("ctrl+e received; evicting idle models")
                    await scheduler.evict_idle()
            else:
                await asyncio.sleep(0)
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSAFLUSH, old_attrs)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    if SCHEDULER is not None:
        await SCHEDULER.start()
        await _preload_on_start()
        monitor = asyncio.create_task(input_monitor(SCHEDULER))
    else:
        monitor = None
    yield
    if SCHEDULER is not None:
        if monitor is not None:
            monitor.cancel()
            try:
                await monitor
            except (asyncio.CancelledError, Exception):
                pass
        await SCHEDULER.stop()
        for model in SCHEDULER.resident:
            try:
                model.unloadModel()
                log.info(
                    f"shutdown unloaded model={model.descriptor.modelId} "
                    f"provider={model.descriptor.provider._type_id}"
                    f"#{getattr(model.descriptor.provider, '_instance_id', 0)}"
                )
            except Exception as e:
                log.error(
                    f"shutdown failed to unload "
                    f"model={model.descriptor.modelId}: {e}"
                )


app = FastAPI(lifespan=lifespan)

# Populated at runtime from config.json; tests inject fakes.
PROVIDERS: list[Provider] = []
SCHEDULER: Scheduler | None = None


def load_providers(config_path: str) -> list[Provider]:
    providers = []
    if not Path(config_path).exists():
        return providers
    with open(config_path) as f:
        config = json.load(f)
    for type_id, instances in config.items():
        provider_cls = PROVIDER_TYPES.get(type_id)
        if provider_cls is None:
            continue
        for instance_id, instance_config in enumerate(instances):
            providers.append(provider_cls(instance_id, instance_config))
    return providers


def load_wired_limit(config_path: str) -> int:
    """Read the macOS Metal VRAM cap (``wired_limit_mb``), in MiB.

    This is the value YAALLB writes to ``iogpu.wired_limit_mb`` via sudo
    sysctl. Falls back to the default when the key is absent.
    """
    if not Path(config_path).exists():
        return DEFAULT_WIRED_LIMIT_MIB
    with open(config_path) as f:
        config = json.load(f)
    return config.get("wired_limit_mb", DEFAULT_WIRED_LIMIT_MIB)


def load_vram_limit(config_path: str) -> int:
    """Read the scheduler VRAM budget (``vram_limit_mb``), in MiB.

    This is the *software* budget YAALLB's scheduler enforces (the wired
    limit is the hardware cap, set separately). ``vram_limit_mb`` is optional:
    when absent it defaults to the wired limit (no breathing room), and when
    present it is clamped to be strictly <= wired_limit_mb so the software
    scheduler never asks for more headroom than the hardware allows.
    """
    wired = load_wired_limit(config_path)
    if not Path(config_path).exists():
        return wired
    with open(config_path) as f:
        config = json.load(f)
    vram = config.get("vram_limit_mb", wired)
    if vram > wired:
        log.warning(
            f"vram_limit_mb={vram} exceeds wired_limit_mb={wired}; "
            f"clamping scheduler budget to {wired}"
        )
        return wired
    return vram


def load_ttl(config_path: str) -> int | None:
    """Read the TTL (seconds) for auto-evicting idle models.

    None (key absent) or 0 disables the feature. A positive value means a
    resident model that has not finished a request for >= ttl seconds is
    auto-evicted (unless protected or still in-flight).
    """
    if not Path(config_path).exists():
        return None
    with open(config_path) as f:
        config = json.load(f)
    return config.get("ttl")


def load_yaallb_config(config_path: str) -> dict:
    """Read the server-level settings (bind address, port, default ctx_length).

    Falls back to defaults for keys that are absent.
    """
    cfg = dict(DEFAULT_YAALLB_CONFIG)
    if not Path(config_path).exists():
        return cfg
    with open(config_path) as f:
        config = json.load(f)
    cfg.update(config.get("yaallb", {}))
    return cfg


def model_overrides_for(provider: Provider, model_id: str) -> dict:
    """Per-model overrides configured on a provider, or {} if none."""
    overrides = getattr(provider, "model_overrides", None) or {}
    return overrides.get(model_id, {}) or {}


def collect_on_start_targets() -> list[tuple]:
    """Deterministic on_start preload plan.

    Iterates providers in config order and each provider's model_overrides in
    insertion order. Returns [(model_id, ctx_length, protected)] for models
    whose on_start is 'always' or 'once'. 'always' models are protected from
    eviction; 'once' models are preloaded but evicted like normal.
    """
    targets = []
    for provider in PROVIDERS:
        overrides = getattr(provider, "model_overrides", None) or {}
        for model_id, ov in overrides.items():
            on_start = ov.get("on_start")
            if on_start not in ("always", "once"):
                continue
            ctx = ov.get("ctx_length") or DEFAULT_CTX_LENGTH
            targets.append((model_id, ctx, on_start == "always"))
    return targets


async def _preload_on_start() -> None:
    targets = collect_on_start_targets()
    if not targets:
        return
    log.info(f"preloading on_start models: {[t[0] for t in targets]}")
    try:
        await SCHEDULER.preload_on_start(targets)
    except Exception as e:
        # A singular on_start model that cannot fit the VRAM budget (or any
        # other load error) fails startup: red log.error + non-zero exit
        # (uvicorn exits STARTUP_FAILURE when lifespan startup raises).
        log.error(f"on_start preload failed: {e}")
        # Unload whatever was preloaded so far so spawned providers don't orphan.
        for model in list(SCHEDULER.resident):
            try:
                model.unloadModel()
            except Exception as ue:
                log.error(f"failed to unload {model.descriptor.modelId}: {ue}")
        raise


def read_iogpu_wired_limit() -> int | None:
    """Read the current macOS Metal VRAM cap in MiB (no privileges needed).

    Returns None if the sysctl is unavailable or cannot be read.
    """
    sysctl = shutil.which("sysctl")
    if sysctl is None:
        return None
    try:
        proc = subprocess.run(
            [sysctl, "-n", "iogpu.wired_limit_mb"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    try:
        return int(proc.stdout.strip())
    except ValueError:
        return None


def set_iogpu_wired_limit(wired_limit_mb: int) -> bool:
    """Set the macOS Metal VRAM cap to match YAALLB's wired limit.

    The kernel sysctl is privileged, so the write runs under sudo. Returns
    True on success. On failure logs a warning; YAALLB's own scheduler still
    enforces its (software) VRAM budget regardless.
    """
    current = read_iogpu_wired_limit()
    if current == wired_limit_mb:
        log.info(
            f"iogpu.wired_limit_mb already {wired_limit_mb}; no sudo needed"
        )
        return True
    log.info(
        f"iogpu.wired_limit_mb={current if current is not None else '?'}, "
        f"target={wired_limit_mb} -> requesting sudo write"
    )
    sysctl = shutil.which("sysctl")
    sudo = shutil.which("sudo")
    if sysctl is None:
        log.warning("sysctl unavailable; cannot set iogpu.wired_limit_mb")
        return False
    if sudo is None:
        log.warning("sudo unavailable; cannot set iogpu.wired_limit_mb")
        return False
    try:
        proc = subprocess.run(
            [sudo, sysctl, "-w", f"iogpu.wired_limit_mb={wired_limit_mb}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as e:
        log.warning(f"failed to set iogpu.wired_limit_mb: {e}")
        return False
    if proc.returncode != 0:
        log.warning(
            f"could not set iogpu.wired_limit_mb={wired_limit_mb} "
            f"(sudo denied or requires a password): {proc.stderr.strip()}"
        )
        return False
    log.info(f"set iogpu.wired_limit_mb={wired_limit_mb}")
    return True


def _sse(data: dict) -> bytes:
    return f"data: {json.dumps(data)}\n\n".encode()


def _sse_error(code: str, message: str) -> bytes:
    return _sse(
        {
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "param": None,
                "code": code,
            }
        }
    )


def _bump_startup_failures(provider: Provider, detail: str) -> int:
    failures = getattr(provider, "startup_failures", 0) + 1
    provider.startup_failures = failures
    log.warning(
        f"provider {provider.endpoint_uri} not ready "
        f"({failures}/{STARTUP_ATTEMPTS}): {detail}; retrying"
    )
    return failures


async def _forward_non_streaming(
    model_id: str,
    overrides: dict,
    ctx_length: int,
    body: dict,
):
    """Best-effort direct forward for models that allow non-streaming.

    Schedules/loads the model, forwards the request once to the downstream
    API, and returns the upstream status/body as-is. There is no prelim SSE,
    no startup-failure retry loop, and no success-code guarantee: a non-200
    upstream is passed through unchanged.
    """
    lease = SCHEDULER.lease(model_id, LoadOptions(ctx_length=ctx_length))
    try:
        model = await lease.acquire()
    except ModelNotFound:
        log.error(f"model not found: {model_id}")
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": (
                        f"The model `{model_id}` does not exist or you do not "
                        "have access to it."
                    ),
                    "type": "invalid_request_error",
                    "param": None,
                    "code": "model_not_found",
                }
            },
        )
    except Exception as e:
        # A load failure (VRAM exhaustion, impossible-to-load model, ...) is
        # refused with an error; it never kills the YAALLB process.
        log.error(f"model load failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "error": {
                    "message": f"failed to load model `{model_id}`: {e}",
                    "type": "server_error",
                    "param": None,
                    "code": "model_load_failed",
                }
            },
        )

    provider = model.descriptor.provider

    # Apply generation-param model overrides as defaults; force non-streaming
    # upstream. YAALLB-internal keys (ctx_length, on_start, streaming policy)
    # are filtered out so they never leak onto the wire. max_tokens defaults
    # to the provider's context capacity (so dflash's CLI fallback of 512
    # never caps generation mid-thought).
    forward_body = _forward_body(body, overrides, provider)
    forward_body["stream"] = False
    log.info(
        f"chat request model={model_id} "
        f"provider={provider._type_id}#{getattr(provider, '_instance_id', 0)} "
        f"stream=false ctx={ctx_length}"
    )

    url = provider.endpoint_uri + "/chat/completions"
    headers = provider._auth_headers()

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            upstream = await client.post(url, json=forward_body, headers=headers)
    finally:
        # Always give the claim back, even when the upstream post raises
        # (network error, upstream reset) or this task is cancelled (the client
        # hung up): a claim that outlives its request leaves the model resident
        # and unevictable, wedges eviction and hangs stop()'s drain. The lease
        # release is synchronous and first, so nothing can be skipped.
        lease.release()
    return Response(
        upstream.content,
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type"),
    )


@app.post("/v1/chat/completions")
async def chat_completions(body: dict):
    model_id = body.get("model")

    # lookup_model hits provider HTTP on a descriptor-cache miss (LM Studio),
    # so keep it off the event loop.
    provider = await asyncio.to_thread(lookup_model, PROVIDERS, model_id)
    overrides = model_overrides_for(provider, model_id) if provider else {}
    default_ctx = overrides.get("ctx_length") or DEFAULT_CTX_LENGTH
    ctx_length = body.get("context_length") or default_ctx

    # Streaming-mode decision. By default the endpoint is streaming-only. A
    # model may opt out via per-model overrides:
    #   - allow_non_streaming=true permits serving stream=false requests by
    #     forwarding them directly (best-effort, no success guarantee).
    #   - supports_streaming=false marks a model that physically cannot stream
    #     (e.g. diffusion LLMs); such a model must reject stream=true.
    client_stream = bool(body.get("stream", False))
    supports_streaming = overrides.get("supports_streaming")  # None -> assume True
    allow_non_streaming = overrides.get("allow_non_streaming")  # None -> False

    if not client_stream:
        # Non-streaming request: serve directly only if the model explicitly
        # allows it; otherwise refuse (streaming-only by default).
        if allow_non_streaming is not True:
            log.warning(f"chat request model={model_id} rejected: stream required")
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "message": (
                            "streaming must be enabled (stream=true) for this "
                            "endpoint to work"
                        ),
                        "type": "invalid_request_error",
                        "param": "stream",
                        "code": "stream_required",
                    }
                },
            )
        return await _forward_non_streaming(
            model_id, overrides, ctx_length, body
        )

    # Streaming request: refuse if the model is known not to support streaming.
    if supports_streaming is False:
        log.warning(
            f"chat request model={model_id} rejected: model does not stream"
        )
        return JSONResponse(
            status_code=400,
            content={
                "error": {
                    "message": (
                        f"model `{model_id}` does not support streaming; "
                        "send stream=false"
                    ),
                    "type": "invalid_request_error",
                    "param": "stream",
                    "code": "model_does_not_support_streaming",
                }
            },
        )

    async def event_stream():
        # Prelim event so the client sees a 200 and knows YAALLB is awake
        # before the scheduler finishes a potentially long model load.
        yield _sse({"status": "processing", "model": model_id, "choices": []})

        lease = SCHEDULER.lease(model_id, LoadOptions(ctx_length=ctx_length))
        try:
            model = await lease.acquire()
        except ModelNotFound:
            log.error(f"model not found: {model_id}")
            yield _sse_error(
                "model_not_found",
                f"The model `{model_id}` does not exist or you do not have "
                "access to it.",
            )
            return
        except Exception as e:
            # Any other scheduler-side failure (VRAM exhaustion, memory
            # estimate, load error) must become an SSE error event too — the
            # prelim 200 is already committed, so an uncaught exception would
            # abort the stream with no error event.
            log.error(f"model load failed: {e}")
            yield _sse_error(
                "model_load_failed",
                f"failed to load model `{model_id}`: {e}",
            )
            return

        # Apply generation-param model overrides (temperature, top_p, ...) as
        # defaults when the client didn't specify them; they ride along in the
        # body. YAALLB-internal keys (ctx_length, on_start, streaming policy)
        # are filtered out so they never leak onto the wire. max_tokens
        # defaults to the provider's context capacity (so dflash's CLI fallback
        # of 512 never caps generation mid-thought).
        provider = model.descriptor.provider
        forward_body = _forward_body(body, overrides, provider)
        forward_body["stream"] = True
        log.info(
            f"chat request model={model_id} "
            f"provider={provider._type_id}#{getattr(provider, '_instance_id', 0)} "
            f"stream=true ctx={ctx_length}"
        )

        url = provider.endpoint_uri + "/chat/completions"
        headers = provider._auth_headers()

        # Forward as an SSE stream, retrying transient failures internally
        # (bounded by STARTUP_ATTEMPTS) instead of surfacing a 503/500 or an
        # LM Studio "still loading" 4XX. Exhaustion becomes an SSE error event.
        #
        # LM Studio's 404/4XX on an unloaded model is NOT a provider startup
        # problem: the model is loading in the background. Resolve it against
        # the model's real readiness signal (wait_loaded) rather than a blind
        # retry budget, so a slow background load doesn't exhaust the retry
        # budget and SSE-error while LM Studio later completes the request
        # "into the void".
        #
        # Everything after the model is ours -- the startup retry loop and
        # the relay -- sits under one finally. A client that hangs up gets
        # cancelled at whatever await it is parked on (waiting for a
        # provider to answer, sitting in a retry sleep, parked in
        # wait_loaded, or mid-generation), and no such path may keep
        # holding the model.
        client = None
        try:
            failures = 0
            ready_retries = 0
            while True:
                client = httpx.AsyncClient(timeout=None)
                try:
                    upstream = await client.send(
                        client.build_request(
                            "POST", url, json=forward_body, headers=headers
                        ),
                        stream=True,
                    )
                except httpx.HTTPError as e:
                    await _aclose_quietly(client)
                    # A spawned provider not answering means its model isn't
                    # actually ready yet; track that load state.
                    if provider._type_id in _SPAWNED_PROVIDERS:
                        model._load_state = "loading"
                    failures = _bump_startup_failures(provider, f"connection error: {e}")
                else:
                    if upstream.status_code == 200:
                        provider.startup_failures = 0
                        # A spawned provider that transiently 4XX'd/errored was
                        # marked "loading"; a successful forward means it is ready.
                        if provider._type_id in _SPAWNED_PROVIDERS:
                            model._load_state = "ready"
                        break

                    if provider._type_id in _RELAYS_UPSTREAM_ERRORS:
                        # Of these, only LM Studio says "still loading", and only
                        # with a 404 on /chat/completions; anything else is a
                        # genuine upstream error. Distinguish them so a slow
                        # background load doesn't exhaust the retry budget (404)
                        # while a malformed request or over-long prompt doesn't fire
                        # a hot loop of duplicate retries and misreport as "model
                        # not ready" (other 4XX).
                        if provider._type_id == "lms" and upstream.status_code == 404:
                            await _aclose_quietly(client)
                            try:
                                await asyncio.to_thread(
                                    provider.wait_loaded, model.descriptor.modelId
                                )
                            except Exception as e:
                                log.error(
                                    f"model {model_id} never became ready on "
                                    f"{provider.endpoint_uri}: {e}"
                                )
                                yield _sse_error(
                                    "model_not_ready",
                                    f"model `{model_id}` never became ready: {e}",
                                )
                                return
                            ready_retries += 1
                            if ready_retries >= STARTUP_ATTEMPTS:
                                log.error(
                                    f"model {model_id} kept returning "
                                    f"{upstream.status_code} on "
                                    f"{provider.endpoint_uri} after "
                                    f"{STARTUP_ATTEMPTS} readiness waits"
                                )
                                yield _sse_error(
                                    "model_not_ready",
                                    f"model `{model_id}` is not ready on "
                                    f"{provider.endpoint_uri}",
                                )
                                return
                            continue
                        # Any other non-200 (400 malformed request, 422 context
                        # overflow, 401 auth, 5XX) is a genuine upstream error, not
                        # a readiness signal: relay the upstream error body as an
                        # SSE error instead of retrying in a hot loop. (Named
                        # err_body — NOT `body`, which shadows the request-body
                        # parameter and would trip UnboundLocalError in this scope.)
                        err_body = b""
                        try:
                            async for chunk in upstream.aiter_raw():
                                err_body += chunk
                        except httpx.HTTPError:
                            err_body = b""
                        await _aclose_quietly(client)
                        yield _sse_error(
                            "upstream_error",
                            f"upstream {provider.endpoint_uri} returned "
                            f"{upstream.status_code}: "
                            f"{err_body.decode(errors='replace')[:512]}",
                        )
                        return

                    await _aclose_quietly(client)
                    # A spawned provider returning non-200 (when not relaying
                    # upstream errors) means its model isn't actually ready yet;
                    # track that load state so the retry below continues.
                    if provider._type_id in _SPAWNED_PROVIDERS:
                        model._load_state = "loading"
                    failures = _bump_startup_failures(
                        provider, f"upstream status {upstream.status_code}"
                    )
                if failures < STARTUP_ATTEMPTS:
                    await asyncio.sleep(2)
                    continue
                log.error(
                    f"provider {provider.endpoint_uri} failed to start "
                    f"after {STARTUP_ATTEMPTS} attempts"
                )
                # Read the tracked load state to classify the exhaustion: a spawned
                # provider whose model never became ready (load_state still
                # "loading") is a readiness failure (model_not_ready), not a
                # generic provider-start failure.
                if provider._type_id in _SPAWNED_PROVIDERS and model.load_state != "ready":
                    yield _sse_error(
                        "model_not_ready",
                        f"model `{model_id}` is not ready on "
                        f"{provider.endpoint_uri}",
                    )
                else:
                    yield _sse_error(
                        "provider_start_failed",
                        f"provider {provider.endpoint_uri} failed to start",
                    )
                return

            # Relay the upstream SSE stream chunk-for-chunk.
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            # Release first, and synchronously. This finally can run while
            # the task is being cancelled by a client disconnect, where any
            # await raises again and would skip whatever came after it. A
            # claim left here keeps the model resident and unevictable by
            # ctrl+e, the TTL sweep and reallocation until YAALLB restarts.
            lease.release()
            if client is not None:
                await _aclose_quietly(client)

    return StreamingResponse(
        event_stream(),
        status_code=200,
        media_type="text/event-stream",
    )


@app.get("/v1/models")
def list_models() -> dict:
    data = []
    for provider in PROVIDERS:
        data.extend(provider.getOAIModels())
    return {"object": "list", "data": data}


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="yaallb",
        description="Yet Another Apple LLM Load Balancer",
    )
    parser.add_argument(
        "--address",
        default="127.0.0.1",
        help="Address to bind. Use 0.0.0.0 to bind everywhere. (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=4343,
        help="Port to listen on. (default: %(default)s)",
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config.json"),
        help="Path to config.json. (default: %(default)s)",
    )
    args = parser.parse_args()

    yaallb = load_yaallb_config(args.config)

    global SCHEDULER, PROVIDERS
    providers = load_providers(args.config)
    PROVIDERS.extend(providers)
    # Precompute (or recall) the dflash VRAM impact cache before the scheduler
    # starts, so Model.memory() can draw from it during on_start preload and
    # request serving.
    ensure_dflash_cache(args.config, providers)
    # wired_limit_mb is the hardware cap written to iogpu.wired_limit_mb;
    # vram_limit_mb is the software scheduler budget, optional and clamped to
    # <= wired_limit_mb to leave breathing room for other VRAM-heavy tasks.
    wired_limit_mb = load_wired_limit(args.config)
    vram_limit_mb = load_vram_limit(args.config)
    ttl = load_ttl(args.config)
    SCHEDULER = Scheduler(PROVIDERS, vram_limit_mb, ttl=ttl)

    # CLI flags override config only when explicitly passed (differs from the
    # CLI defaults); otherwise config.json is the source of truth.
    address = yaallb["address"] if args.address == "127.0.0.1" else args.address
    port = yaallb["port"] if args.port == 4343 else args.port
    global DEFAULT_CTX_LENGTH
    DEFAULT_CTX_LENGTH = yaallb["ctx_length"]

    # ds4's footprint comes from the ds4 build itself (a subprocess that reads
    # the GGUF shape), so that helper is built into each configured ds4 tree
    # first (additively) and the configured contexts are warmed before serving.
    # Both must succeed: without them a ds4 model would be scheduled blind.
    build_dwarfstar_estimators(providers)
    warm_dwarfstar_estimates(providers, DEFAULT_CTX_LENGTH)

    set_iogpu_wired_limit(wired_limit_mb)

    log.info(
        f"starting yaallb on {address}:{port} "
        f"providers={[p._type_id for p in providers]} "
        f"wired_limit={wired_limit_mb} MiB vram_limit={vram_limit_mb} MiB "
        f"default_ctx={yaallb['ctx_length']}"
    )

    uvicorn.run(app, host=address, port=port)


if __name__ == "__main__":
    main()
