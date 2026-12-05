"""mlx-vlm provider: spawns and terminates ``mlx_vlm.server`` per YAALLB instance."""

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
from providers.mlx_vram import (
    estimate_mlx_vram_mib,
    manual_vram_override_mib,
    resolve_model_path,
    resolve_uv_tool_binary,
)

MLX_VLM_BINARY = "mlx_vlm.server"
MLX_VLM_DEFAULT_HOST = "127.0.0.1"
# mlx_vlm.server binds 0.0.0.0 by default on the CLI, so we emit --host when
# self.host differs from 0.0.0.0 (including YAALLB's loopback default).
MLX_VLM_CLI_DEFAULT_HOST = "0.0.0.0"
MLX_VLM_DEFAULT_PORT = 8080
MLX_VLM_READY_TIMEOUT = 300
MLX_VLM_DEFAULT_CTX = 4096

UNLOAD_TERMINATE_TIMEOUT = 10.0

# Flag registry for ``mlx_vlm.server``: config key -> (flag, kind, default).
MLX_VLM_OPTIONS = {
    "adapter_path": ("--adapter-path", "value", None),
    "trust_remote_code": ("--trust-remote-code", "flag", False),
    "vision_cache_size": ("--vision-cache-size", "value", 20),
    "min_pixels": ("--min-pixels", "value", None),
    "max_pixels": ("--max-pixels", "value", None),
    "prefill_step_size": ("--prefill-step-size", "value", None),
    "max_tokens": ("--max-tokens", "value", None),
    "enable_thinking": ("--enable-thinking", "flag", False),
    "thinking_budget": ("--thinking-budget", "value", None),
    "thinking_start_token": ("--thinking-start-token", "value", None),
    "thinking_end_token": ("--thinking-end-token", "value", None),
    "kv_bits": ("--kv-bits", "value", None),
    "kv_key_bits": ("--kv-key-bits", "value", None),
    "kv_value_bits": ("--kv-value-bits", "value", None),
    "kv_key_scheme": ("--kv-key-scheme", "value", None),
    "kv_value_scheme": ("--kv-value-scheme", "value", None),
    "kv_quant_scheme": ("--kv-quant-scheme", "value", None),
    "kv_group_size": ("--kv-group-size", "value", None),
    "max_kv_size": ("--max-kv-size", "value", None),
    "quantized_kv_start": ("--quantized-kv-start", "value", None),
    "draft_model": ("--draft-model", "value", None),
    "draft_kind": ("--draft-kind", "value", None),
    "draft_block_size": ("--draft-block-size", "value", None),
    "max_num_seqs": ("--max-num-seqs", "value", None),
    "log_level": ("--log-level", "value", "INFO"),
}


def _options_flags(options: dict) -> list[str]:
    flags: list[str] = []
    for key, (flag, kind, default) in MLX_VLM_OPTIONS.items():
        if key not in options:
            continue
        value = options[key]
        if kind == "flag":
            if value is True:
                flags.append(flag)
        elif value is not None and value != default:
            flags += [flag, str(value)]
    return flags


class MlxVlmProvider(Provider):
    _type_id = "mlx-vlm"
    single_resident = True

    class Model(BaseModel):
        def memory(self) -> float:
            provider: MlxVlmProvider = self.descriptor.provider
            override = manual_vram_override_mib(provider, self.descriptor.modelId)
            if override is not None:
                return override
            if provider.model_ref is None:
                raise ValueError("model_ref must be set in config before estimating memory")
            model_path = resolve_model_path(provider.model_ref)
            draft_ref = provider.options.get("draft_model")
            draft_path = resolve_model_path(draft_ref) if draft_ref else None
            ctx = provider._effective_ctx(self)
            # mlx-vlm does not support engram disk offloading: exclude_engram=False.
            return estimate_mlx_vram_mib(
                model_path,
                ctx,
                kv_bits=provider.options.get("kv_bits"),
                draft_path=draft_path,
                exclude_engram=False,
            )

    def __init__(self, _instance_id: int = 0, config: dict | None = None) -> None:
        self.host: str = MLX_VLM_DEFAULT_HOST
        self.port: int = MLX_VLM_DEFAULT_PORT
        self.model_ref: str | None = None
        self.alias: str | None = None
        self.binary: str = MLX_VLM_BINARY
        self.ctx_length: int | None = None
        self.options: dict = {}
        self.extra_options: str | None = None
        self.env: dict = {}
        self.ready_timeout: float = MLX_VLM_READY_TIMEOUT
        self.vram_overrides: dict = {}
        self.vram_mib: float | None = None
        self.resident_model: BaseModel | None = None
        self._process: subprocess.Popen | None = None
        self._launched_model: str | None = None
        super().__init__(_instance_id, config)

    @property
    def endpoint_uri(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def _health_uri(self) -> str:
        return f"http://{self.host}:{self.port}/health"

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
        return MLX_VLM_DEFAULT_CTX

    def getModelsDescriptors(self) -> list[ModelDescriptor]:
        return [ModelDescriptor(self.alias, self)]

    def getOAIModels(self) -> list[dict]:
        ctx_length = self._presented_ctx()
        return [
            {
                "id": self.alias,
                "object": "model",
                "created": 1767225600,
                "owned_by": "mlx-vlm",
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

    def _launched_model_arg(self) -> str:
        if self._launched_model is not None:
            return self._launched_model
        if self.model_ref is None:
            return ""
        try:
            return resolve_model_path(self.model_ref)
        except FileNotFoundError:
            return self.model_ref

    def upstream_model_id(self, model_id: str) -> str:
        # mlx_vlm.server keys its in-memory model cache on the exact string
        # passed to --model, so rewrite the YAALLB alias to that value.
        return self._launched_model_arg() or model_id

    def createModel(
        self, descriptor: ModelDescriptor, loadOptions: LoadOptions
    ) -> BaseModel:
        return self.Model(descriptor, loadOptions)

    def _build_command(self, model: BaseModel) -> list[str]:
        model_arg = self._launched_model_arg()
        command = [
            resolve_uv_tool_binary(self.binary),
            "--model",
            model_arg,
        ]
        if self.host != MLX_VLM_CLI_DEFAULT_HOST:
            command += ["--host", self.host]
        if self.port != MLX_VLM_DEFAULT_PORT:
            command += ["--port", str(self.port)]
        if self.api_key:
            command += ["--api-key", self.api_key]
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

    def _wait_ready(self) -> None:
        """Poll GET /health until mlx_vlm.server finishes background preload."""
        deadline = time.monotonic() + self.ready_timeout
        headers = self._auth_headers()
        while True:
            if self._process is not None and self._process.poll() is not None:
                raise RuntimeError("mlx_vlm.server exited before becoming ready")
            try:
                resp = httpx.get(self._health_uri(), headers=headers)
                if resp.status_code == 200:
                    data = resp.json()
                    failures = data.get("preload_failures")
                    if failures:
                        raise RuntimeError(f"mlx_vlm.server preload failed: {failures}")
                    if data.get("model_ready") is True:
                        return
            except httpx.HTTPError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"mlx_vlm.server not ready within {self.ready_timeout}s"
                )
            time.sleep(READY_POLL_INTERVAL)

    def loadModel(self, model: BaseModel) -> None:
        if self.model_ref is None:
            raise ValueError("model_ref must be set in config before loading")

        self._launched_model = self._launched_model_arg()
        command = self._build_command(model)
        self._process = subprocess.Popen(command, env=self._spawn_env())
        self.resident_model = model
        model._loaded = False
        model._load_state = "loading"
        try:
            self._wait_ready()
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
        self._launched_model = None
        self.resident_model = None
        model._loaded = False
