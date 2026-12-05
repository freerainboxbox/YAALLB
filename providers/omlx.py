"""oMLX provider: spawns and terminates ``omlx serve`` per YAALLB instance.

Unlike ``mlx-lm`` and ``mlx-vlm``, ``omlx`` supports SSD offloading for large
Engram / PLE n-gram lookup tables (Qwen4 / Qwen4-Exp / Qwen3.8-Flash-Next,
DeepSeek V4.1 Flash, and Tencent Hy4 Flash), so ``OmlxProvider.Model.memory()``
excludes those table tensors from the resident VRAM projection.
"""

import os
import shlex
import subprocess
import time
from pathlib import Path
from urllib.parse import quote

import httpx

import log
from abstractions.descriptor import ModelDescriptor
from abstractions.load_options import LoadOptions
from abstractions.model import Model as BaseModel
from abstractions.provider import Provider
from abstractions.ready import wait_server_ready
from providers.mlx_vram import (
    estimate_mlx_vram_mib,
    manual_vram_override_mib,
    resolve_model_path,
    resolve_uv_tool_binary,
)

OMLX_BINARY = "omlx"
OMLX_DEFAULT_HOST = "127.0.0.1"
OMLX_DEFAULT_PORT = 8000
OMLX_READY_TIMEOUT = 120
OMLX_LOAD_TIMEOUT = 300
OMLX_LOAD_MAX_WAIT = 600
OMLX_LOAD_POLL_INTERVAL = 1.0
OMLX_DEFAULT_CTX = 4096

UNLOAD_TERMINATE_TIMEOUT = 10.0

# Flag registry for ``omlx serve``: config key -> (flag, kind, default).
# ``bool_optional`` emits ``--<name>`` for True and ``--no-<name>`` for False.
OMLX_OPTIONS = {
    "log_level": ("--log-level", "value", None),
    "sse_keepalive_mode": ("--sse-keepalive-mode", "value", None),
    "max_audio_upload_size": ("--max-audio-upload-size", "value", None),
    "max_image_upload_size": ("--max-image-upload-size", "value", None),
    "max_image_side_length": ("--max-image-side-length", "value", None),
    "max_concurrent_requests": ("--max-concurrent-requests", "value", None),
    "embedding_batch_size": ("--embedding-batch-size", "value", None),
    "memory_guard": ("--memory-guard", "value", None),
    "memory_guard_gb": ("--memory-guard-gb", "value", None),
    "paged_ssd_cache_dir": ("--paged-ssd-cache-dir", "value", None),
    "paged_ssd_cache_max_size": ("--paged-ssd-cache-max-size", "value", None),
    "hot_cache_max_size": ("--hot-cache-max-size", "value", None),
    "hot_cache_write_through": ("--hot-cache-write-through", "flag", False),
    "no_cache": ("--no-cache", "flag", False),
    "initial_cache_blocks": ("--initial-cache-blocks", "value", None),
    "mcp_config": ("--mcp-config", "value", None),
    "hf_endpoint": ("--hf-endpoint", "value", None),
    "hf_cache": ("--hf-cache", "bool_optional", None),
    "ms_endpoint": ("--ms-endpoint", "value", None),
    "base_path": ("--base-path", "value", None),
}


def _options_flags(options: dict) -> list[str]:
    flags: list[str] = []
    for key, (flag, kind, default) in OMLX_OPTIONS.items():
        if key not in options:
            continue
        value = options[key]
        if kind == "flag":
            if value is True:
                flags.append(flag)
        elif kind == "bool_optional":
            if value is True:
                flags.append(flag)
            elif value is False:
                flags.append("--no-" + flag.lstrip("-"))
        elif value is not None and value != default:
            flags += [flag, str(value)]
    return flags


class OmlxProvider(Provider):
    _type_id = "omlx"
    single_resident = True

    class Model(BaseModel):
        def memory(self) -> float:
            provider: OmlxProvider = self.descriptor.provider
            override = manual_vram_override_mib(provider, self.descriptor.modelId)
            if override is not None:
                return override
            if provider.model_ref is None:
                raise ValueError("model_ref must be set in config before estimating memory")
            model_path = provider._resolve_local_model_path()
            ctx = provider._effective_ctx(self)
            # omlx supports engram table disk offloading: exclude_engram=True.
            return estimate_mlx_vram_mib(
                model_path,
                ctx,
                exclude_engram=True,
            )

    def __init__(self, _instance_id: int = 0, config: dict | None = None) -> None:
        self.host: str = OMLX_DEFAULT_HOST
        self.port: int = OMLX_DEFAULT_PORT
        self.model_ref: str | None = None
        self.model_dir: str | None = None
        self.alias: str | None = None
        self.binary: str = OMLX_BINARY
        self.ctx_length: int | None = None
        self.options: dict = {}
        self.extra_options: str | None = None
        self.env: dict = {}
        self.ready_timeout: float = OMLX_READY_TIMEOUT
        self.load_timeout: float = OMLX_LOAD_TIMEOUT
        self.load_max_wait: float = OMLX_LOAD_MAX_WAIT
        self.vram_overrides: dict = {}
        self.vram_mib: float | None = None
        self.resident_model: BaseModel | None = None
        self._process: subprocess.Popen | None = None
        self._upstream_model_id: str | None = None
        super().__init__(_instance_id, config)

    @property
    def endpoint_uri(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def _effective_ctx(self, model: BaseModel | None = None) -> int:
        if self.ctx_length is not None:
            return self.ctx_length
        if model is not None:
            return model.loadOptions.ctx_length
        if self.resident_model is not None:
            return self.resident_model.loadOptions.ctx_length
        raise ValueError(
            "ctx_length unknown: set provider-level ctx_length or pass a model"
        )

    def _presented_ctx(self) -> int:
        if self.ctx_length is not None:
            return self.ctx_length
        if self.resident_model is not None:
            return self.resident_model.loadOptions.ctx_length
        return OMLX_DEFAULT_CTX

    def _search_dirs(self) -> list[str]:
        dirs: list[str] = []
        if self.model_dir:
            dirs.append(self.model_dir)
        dirs.append(os.path.expanduser("~/.omlx/models"))
        return dirs

    def _resolve_local_model_path(self) -> str:
        return resolve_model_path(self.model_ref, extra_search_dirs=self._search_dirs())

    def _effective_model_dir(self) -> str | None:
        if self.model_dir:
            return os.path.abspath(os.path.expanduser(self.model_dir))
        if self.model_ref:
            expanded = os.path.expanduser(self.model_ref)
            if os.path.isdir(expanded):
                return os.path.dirname(os.path.abspath(expanded))
        return None

    def getModelsDescriptors(self) -> list[ModelDescriptor]:
        return [ModelDescriptor(self.alias, self)]

    def getOAIModels(self) -> list[dict]:
        ctx_length = self._presented_ctx()
        return [
            {
                "id": self.alias,
                "object": "model",
                "created": 1767225600,
                "owned_by": "omlx",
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
                    "max_tokens",
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "stop",
                    "seed",
                    "stream",
                ],
            }
        ]

    def upstream_model_id(self, model_id: str) -> str:
        if self._upstream_model_id:
            return self._upstream_model_id
        if self.model_ref:
            expanded = os.path.expanduser(self.model_ref)
            if os.path.isdir(expanded):
                return os.path.basename(os.path.abspath(expanded))
            return self.model_ref.replace("/", "--")
        return model_id

    def createModel(
        self, descriptor: ModelDescriptor, loadOptions: LoadOptions
    ) -> BaseModel:
        return self.Model(descriptor, loadOptions)

    def _build_command(self, model: BaseModel) -> list[str]:
        command = [resolve_uv_tool_binary(self.binary), "serve"]
        model_dir = self._effective_model_dir()
        if model_dir:
            command += ["--model-dir", model_dir]
        if self.host != OMLX_DEFAULT_HOST:
            command += ["--host", self.host]
        if self.port != OMLX_DEFAULT_PORT:
            command += ["--port", str(self.port)]
        if self.api_key:
            command += ["--api-key", self.api_key]
        if self.options.get("headless", True) is True:
            command.append("--headless")
        command += _options_flags(self.options)
        if self.extra_options:
            command += shlex.split(self.extra_options)
        return command

    def _spawn_env(self) -> dict | None:
        if not self.env:
            return None
        env = dict(os.environ)
        env.update({str(k): str(v) for k, v in self.env.items()})
        return env

    def _discover_upstream_id(self) -> str:
        """Match our configured model_ref against oMLX's discovered models."""
        resp = httpx.get(
            self.endpoint_uri + "/models/status",
            headers=self._auth_headers(),
        )
        resp.raise_for_status()
        models = resp.json().get("models", [])

        resolved_path: str | None = None
        try:
            resolved_path = str(Path(self._resolve_local_model_path()).resolve())
        except FileNotFoundError:
            resolved_path = None

        if resolved_path is not None:
            for entry in models:
                mp = entry.get("model_path")
                if mp and str(Path(mp).expanduser().resolve()) == resolved_path:
                    return entry["id"]

        candidates = [self.model_ref, self.model_ref.replace("/", "--")]
        if resolved_path is not None:
            candidates.append(os.path.basename(resolved_path))

        for entry in models:
            if entry.get("id") in candidates or entry.get("source_repo_id") == self.model_ref:
                return entry["id"]

        discovered = [m.get("id") for m in models]
        raise RuntimeError(
            f"omlx did not discover model_ref={self.model_ref!r}; "
            f"discovered models: {discovered}"
        )

    def _wait_model_loaded(self, upstream_id: str) -> None:
        deadline = time.monotonic() + self.load_max_wait
        headers = self._auth_headers()
        while True:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError("omlx serve exited while loading model")
            try:
                resp = httpx.get(self.endpoint_uri + "/models/status", headers=headers)
                if resp.status_code == 200:
                    for m in resp.json().get("models", []):
                        if m.get("id") == upstream_id and m.get("loaded") is True:
                            return
            except httpx.HTTPError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"omlx timed out waiting for {upstream_id} to load"
                )
            time.sleep(OMLX_LOAD_POLL_INTERVAL)

    def _trigger_load(self, upstream_id: str) -> None:
        url = f"{self.endpoint_uri}/models/{quote(upstream_id, safe='')}/load"
        try:
            resp = httpx.post(
                url,
                headers=self._auth_headers(),
                timeout=self.load_timeout,
            )
        except httpx.ReadTimeout:
            log.warning(
                f"omlx load for {upstream_id} timed out; polling /v1/models/status"
            )
            self._wait_model_loaded(upstream_id)
            return

        if resp.status_code == 200:
            return
        if resp.status_code == 409:
            log.warning(
                f"omlx model {upstream_id} still loading (status 409); polling"
            )
            self._wait_model_loaded(upstream_id)
            return
        raise RuntimeError(
            f"omlx load failed for {upstream_id} "
            f"(status {resp.status_code}): {resp.text}"
        )

    def loadModel(self, model: BaseModel) -> None:
        if self.model_ref is None:
            raise ValueError("model_ref must be set in config before loading")

        command = self._build_command(model)
        self._process = subprocess.Popen(command, env=self._spawn_env())
        self.resident_model = model
        model._loaded = False
        model._load_state = "loading"
        try:
            wait_server_ready(
                self.endpoint_uri,
                self._process,
                "omlx",
                self.ready_timeout,
                headers=self._auth_headers(),
            )
            upstream_id = self._discover_upstream_id()
            self._upstream_model_id = upstream_id
            self._trigger_load(upstream_id)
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
                    process.wait(timeout=UNLOAD_TERMINATE_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            self._process = None
        self._upstream_model_id = None
        self.resident_model = None
        model._loaded = False
