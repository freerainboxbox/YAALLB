"""Splash provider: spawns and terminates ``splash serve`` per YAALLB instance."""

from __future__ import annotations

import os
import shlex
import subprocess
import time

import httpx

from abstractions.descriptor import ModelDescriptor
from abstractions.load_options import LoadOptions
from abstractions.model import Model as BaseModel
from abstractions.provider import Provider
from abstractions.ready import READY_POLL_INTERVAL
from providers.mlx_vram import manual_vram_override_mib
from providers.splash_vram import (
    estimate_splash_vram_mib,
    parse_splash_context,
    resolve_splash_binary,
)

SPLASH_BINARY = "splash"
SPLASH_DEFAULT_HOST = "127.0.0.1"
SPLASH_DEFAULT_PORT = 8000
SPLASH_READY_TIMEOUT = 180
SPLASH_DEFAULT_CTX = 262144

# Splash drains running requests on SIGTERM up to --shutdown-timeout (default 5s,
# maximum 15s), then exits cleanly.
UNLOAD_SIGTERM_TIMEOUT = 15.0

# Flag registry for ``splash serve``: config key -> (flag, kind, default).
# Covers all engine, memory, cache, reasoning, sampling, and API double-dash
# options from Splash's ``docs/api.md`` and ``splash serve --help``.
#
# Kinds:
#   - "value": emit [flag, str(value)] when value is not None and value != default
#   - "flag": emit [flag] when value is True
#   - "repeat": emit [flag, str(item)] for each entry in a list/tuple (or scalar)
#   - "kv_repeat": emit [flag, "k=v"] from a dict or list of "k=v" strings
SPLASH_OPTIONS: dict[str, tuple[str, str, object]] = {
    # Model & source
    "model_dir": ("--model-dir", "value", None),
    "mmproj": ("--mmproj", "value", None),
    "revision": ("--revision", "value", None),
    "draft_model": ("--draft-model", "value", None),
    "draft_revision": ("--draft-revision", "value", None),
    "language_only": ("--language-only", "flag", False),
    "offline": ("--offline", "flag", False),
    # Memory & context (--max-context is emitted by _build_command directly)
    "max_memory": ("--max-memory", "value", None),
    "ple_memory": ("--ple-memory", "value", None),
    "expert_memory": ("--expert-memory", "value", None),
    "sparse_kv_memory": ("--sparse-kv-memory", "value", None),
    "weights": ("--weights", "value", "original"),
    "kv_format": ("--kv-format", "value", "int8"),
    "state_format": ("--state-format", "value", "fp32"),
    "cached_states": ("--cached-states", "value", "int8"),
    "idle_release": ("--idle-release", "value", None),
    # SSD prefix cache
    "max_cache_disk": ("--max-cache-disk", "value", None),
    "max_cache_disk_writes": ("--max-cache-disk-writes", "value", 0),
    "cache_history_spacing": ("--cache-history-spacing", "value", 8192),
    "persistent_cache": ("--persistent-cache", "flag", False),
    "cache_dir": ("--cache-dir", "value", None),
    # Sampling, reasoning, and API behavior
    "sampling_default": ("--sampling-default", "kv_repeat", None),
    "reasoning_effort": ("--reasoning-effort", "value", None),
    "default_reasoning_effort": ("--default-reasoning-effort", "value", None),
    "thinking_token_budget": ("--thinking-token-budget", "value", None),
    "strict_thinking": ("--strict-thinking", "flag", False),
    "thinking_end_text": ("--thinking-end-text", "value", None),
    "chat_template_file": ("--chat-template-file", "value", None),
    "served_model_name": ("--served-model-name", "repeat", None),
    "announce_served_name": ("--announce-served-name", "flag", False),
    # Requests & engine execution
    "max_request_size": ("--max-request-size", "value", None),
    "max_image_pixels": ("--max-image-pixels", "value", None),
    "request_timeout": ("--request-timeout", "value", None),
    "shutdown_timeout": ("--shutdown-timeout", "value", None),
    "queue_size": ("--queue-size", "value", 32),
    "max_concurrent_requests": ("--max-concurrent-requests", "value", 4),
    "decode_share": ("--decode-share", "value", None),
    "disable_ane": ("--disable-ane", "flag", False),
    "recalibrate_ane": ("--recalibrate-ane", "flag", False),
    "activations": ("--activations", "value", None),
    "loop_adapter": ("--loop-adapter", "value", None),
    "verify_rows": ("--verify-rows", "value", "auto"),
    "allow_idle_sleep": ("--allow-idle-sleep", "flag", False),
    # Network & UI
    "allowed_host": ("--allowed-host", "repeat", None),
    "allowed_origin": ("--allowed-origin", "repeat", None),
    "no_webui": ("--no-webui", "flag", False),
}


def _options_flags(options: dict) -> list[str]:
    flags: list[str] = []
    for key, (flag, kind, default) in SPLASH_OPTIONS.items():
        if key == "no_webui":
            # Disable the chat web UI by default under YAALLB unless explicitly enabled.
            if options.get("no_webui") is not False:
                flags.append(flag)
            continue
        if key == "idle_release":
            # Disable Splash's internal idle weight release by default so YAALLB's
            # scheduler owns residency and TTL eviction.
            value = options.get("idle_release")
            flags += [flag, "off" if value is None else str(value)]
            continue
        if key not in options:
            continue
        value = options[key]
        if value is None:
            continue
        if kind == "flag":
            if value is True:
                flags.append(flag)
        elif kind == "repeat":
            items = value if isinstance(value, (list, tuple)) else [value]
            for item in items:
                if item is not None:
                    flags += [flag, str(item)]
        elif kind == "kv_repeat":
            if isinstance(value, dict):
                for param, val in value.items():
                    if val is not None:
                        flags += [flag, f"{param}={val}"]
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if item is not None:
                        flags += [flag, str(item)]
            else:
                flags += [flag, str(value)]
        elif value != default:
            flags += [flag, str(value)]
    return flags


def _wait_splash_ready(base_url: str, process: subprocess.Popen | None, timeout: float) -> None:
    """Poll Splash's public ``GET /ready`` endpoint until it returns 200."""
    deadline = time.monotonic() + timeout
    url = base_url + "/ready"
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError("splash exited before becoming ready")
        try:
            resp = httpx.get(url)
            if resp.status_code == 200:
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(f"splash not ready within {timeout}s")
        time.sleep(READY_POLL_INTERVAL)


class SplashProvider(Provider):
    _type_id = "splash"
    single_resident = True

    class Model(BaseModel):
        def memory(self) -> float:
            provider: SplashProvider = self.descriptor.provider
            override = manual_vram_override_mib(provider, self.descriptor.modelId)
            if override is not None:
                return override
            if provider.model_ref is None:
                raise ValueError("model_ref must be set in config before estimating memory")
            ctx = provider._memory_ctx(self)
            return estimate_splash_vram_mib(
                provider.model_ref,
                ctx,
                options=provider.options,
            )

    def __init__(self, _instance_id: int = 0, config: dict | None = None) -> None:
        self.host: str = SPLASH_DEFAULT_HOST
        self.port: int = SPLASH_DEFAULT_PORT
        self.model_ref: str | None = None
        self.alias: str | None = None
        self.binary: str = SPLASH_BINARY
        self.ctx_length: int | None = None
        self.options: dict = {}
        self.extra_options: str | None = None
        self.env: dict = {}
        self.ready_timeout: float = SPLASH_READY_TIMEOUT
        self.vram_overrides: dict = {}
        self.vram_mib: float | None = None
        self.resident_model: BaseModel | None = None
        self._process: subprocess.Popen | None = None
        super().__init__(_instance_id, config)

    @property
    def _base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def endpoint_uri(self) -> str:
        return f"{self._base_url}/v1"

    def _configured_max_context(self) -> int | None:
        raw = self.options.get("max_context")
        if raw is None:
            return None
        return parse_splash_context(raw)

    def _effective_ctx(self, model: BaseModel | None = None) -> int:
        if self.ctx_length is not None:
            return self.ctx_length
        opt_ctx = self._configured_max_context()
        if opt_ctx is not None:
            return opt_ctx
        if model is not None:
            return model.loadOptions.ctx_length
        if self.resident_model is not None:
            return self.resident_model.loadOptions.ctx_length
        raise ValueError("ctx_length unknown: set provider-level ctx_length or pass a model")

    def _memory_ctx(self, model: BaseModel) -> int | None:
        if self.ctx_length is not None:
            return self.ctx_length
        if "max_context" in self.options:
            # Returns None when options["max_context"] == "auto" so the estimator
            # uses the model family's native context window.
            return self._configured_max_context()
        return model.loadOptions.ctx_length

    def _presented_ctx(self) -> int:
        if self.ctx_length is not None:
            return self.ctx_length
        opt_ctx = self._configured_max_context()
        if opt_ctx is not None:
            return opt_ctx
        if self.resident_model is not None:
            return self.resident_model.loadOptions.ctx_length
        return SPLASH_DEFAULT_CTX

    def getModelsDescriptors(self) -> list[ModelDescriptor]:
        return [ModelDescriptor(self.alias, self)]

    def getOAIModels(self) -> list[dict]:
        ctx_length = self._presented_ctx()
        return [
            {
                "id": self.alias,
                "object": "model",
                "created": 1767225600,
                "owned_by": "splash",
                "name": self.alias,
                "context_length": ctx_length,
                "top_provider": {
                    "context_length": ctx_length,
                    "max_completion_tokens": ctx_length,
                    "is_moderated": False,
                },
                "supported_parameters": [
                    "tools",
                    "tool_choice",
                    "parallel_tool_calls",
                    "response_format",
                    "reasoning_effort",
                    "max_tokens",
                    "max_completion_tokens",
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "presence_penalty",
                    "frequency_penalty",
                    "repetition_penalty",
                    "stop",
                    "seed",
                    "stream",
                    "ignore_eos",
                ],
            }
        ]

    def upstream_model_id(self, model_id: str) -> str:
        # Splash checks the request's model ID against its --model value (or
        # --served-model-name aliases) and rejects unknown names with 404.
        return self.model_ref if self.model_ref is not None else model_id

    def createModel(
        self, descriptor: ModelDescriptor, loadOptions: LoadOptions
    ) -> BaseModel:
        return self.Model(descriptor, loadOptions)

    def _build_command(self, model: BaseModel) -> list[str]:
        command = [
            resolve_splash_binary(self.binary),
            "serve",
            "--model",
            self.model_ref,
        ]
        if self.host != SPLASH_DEFAULT_HOST:
            command += ["--host", self.host]
        if self.port != SPLASH_DEFAULT_PORT:
            command += ["--port", str(self.port)]

        if self.ctx_length is not None:
            command += ["--max-context", str(self.ctx_length)]
        elif "max_context" in self.options and self.options["max_context"] is not None:
            raw_ctx = str(self.options["max_context"]).strip()
            if raw_ctx.lower() != "auto":
                command += ["--max-context", raw_ctx]
        else:
            command += ["--max-context", str(model.loadOptions.ctx_length)]

        command += _options_flags(self.options)
        if self.extra_options:
            command += shlex.split(self.extra_options)
        return command

    def _spawn_env(self) -> dict | None:
        if not self.env and not self.api_key:
            return None
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in self.env.items()})
        if self.api_key:
            env["SPLASH_API_KEY"] = str(self.api_key)
        return env

    def loadModel(self, model: BaseModel) -> None:
        if self.model_ref is None:
            raise ValueError("model_ref must be set in config before loading")

        command = self._build_command(model)
        self._process = subprocess.Popen(command, env=self._spawn_env())
        self.resident_model = model
        model._loaded = False
        model._load_state = "loading"
        try:
            _wait_splash_ready(self._base_url, self._process, self.ready_timeout)
        except Exception:
            self.unloadModel(model)
            raise
        model._loaded = True
        model._load_state = "ready"

    def unloadModel(self, model: BaseModel) -> None:
        process = self._process
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=UNLOAD_SIGTERM_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self._process = None
        self.resident_model = None
        model._loaded = False
