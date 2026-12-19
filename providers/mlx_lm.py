"""mlx-lm provider: spawns and terminates ``mlx_lm.server`` per YAALLB instance."""

import os
import shlex
import signal
import subprocess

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

MLX_LM_BINARY = "mlx_lm.server"
MLX_LM_DEFAULT_HOST = "127.0.0.1"
MLX_LM_DEFAULT_PORT = 8080
MLX_LM_READY_TIMEOUT = 120
MLX_LM_DEFAULT_CTX = 4096

# mlx_lm.server catches KeyboardInterrupt (SIGINT) to call httpd.shutdown() and
# response_generator.stop_and_join(), so unloadModel sends SIGINT first and
# escalates to SIGTERM/SIGKILL on timeout.
UNLOAD_SIGINT_TIMEOUT = 10.0
UNLOAD_SIGTERM_TIMEOUT = 5.0

# Flag registry for ``mlx_lm.server``: config key -> (flag, kind, default).
# Flags are emitted only when their value differs from mlx_lm.server's default.
MLX_LM_OPTIONS = {
    "adapter_path": ("--adapter-path", "value", None),
    "draft_model": ("--draft-model", "value", None),
    "num_draft_tokens": ("--num-draft-tokens", "value", 3),
    "trust_remote_code": ("--trust-remote-code", "flag", False),
    "log_level": ("--log-level", "value", "INFO"),
    "chat_template": ("--chat-template", "value", ""),
    "use_default_chat_template": ("--use-default-chat-template", "flag", False),
    "temp": ("--temp", "value", 0.0),
    "top_p": ("--top-p", "value", 1.0),
    "top_k": ("--top-k", "value", 0),
    "min_p": ("--min-p", "value", 0.0),
    "max_tokens": ("--max-tokens", "value", 512),
    "chat_template_args": ("--chat-template-args", "value", "{}"),
    "decode_concurrency": ("--decode-concurrency", "value", 32),
    "prompt_concurrency": ("--prompt-concurrency", "value", 8),
    "prefill_step_size": ("--prefill-step-size", "value", 2048),
    "prompt_cache_size": ("--prompt-cache-size", "value", 10),
    "prompt_cache_bytes": ("--prompt-cache-bytes", "value", None),
    "kv_bits": ("--kv-bits", "value", None),
    "kv_group_size": ("--kv-group-size", "value", 64),
    "quantized_kv_start": ("--quantized-kv-start", "value", 0),
    "pipeline": ("--pipeline", "flag", False),
}


def _options_flags(options: dict) -> list[str]:
    flags: list[str] = []
    for key, (flag, kind, default) in MLX_LM_OPTIONS.items():
        if key not in options:
            continue
        value = options[key]
        if kind == "flag":
            if value is True:
                flags.append(flag)
        elif value is not None and value != default:
            flags += [flag, str(value)]
    return flags


class MlxLmProvider(Provider):
    _type_id = "mlx-lm"
    single_resident = True

    class Model(BaseModel):
        def memory(self) -> float:
            provider: MlxLmProvider = self.descriptor.provider
            override = manual_vram_override_mib(provider, self.descriptor.modelId)
            if override is not None:
                return override
            if provider.model_ref is None:
                raise ValueError("model_ref must be set in config before estimating memory")
            model_path = resolve_model_path(provider.model_ref)
            draft_ref = provider.options.get("draft_model")
            draft_path = resolve_model_path(draft_ref) if draft_ref else None
            ctx = provider._effective_ctx(self)
            # mlx-lm does not support engram disk offloading: exclude_engram=False.
            return estimate_mlx_vram_mib(
                model_path,
                ctx,
                kv_bits=provider.options.get("kv_bits"),
                draft_path=draft_path,
                exclude_engram=False,
            )

    def __init__(self, _instance_id: int = 0, config: dict | None = None) -> None:
        self.host: str = MLX_LM_DEFAULT_HOST
        self.port: int = MLX_LM_DEFAULT_PORT
        self.model_ref: str | None = None
        self.alias: str | None = None
        self.binary: str = MLX_LM_BINARY
        self.ctx_length: int | None = None
        self.options: dict = {}
        self.extra_options: str | None = None
        self.env: dict = {}
        self.ready_timeout: float = MLX_LM_READY_TIMEOUT
        self.vram_overrides: dict = {}
        self.vram_mib: float | None = None
        self.resident_model: BaseModel | None = None
        self._process: subprocess.Popen | None = None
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
        return MLX_LM_DEFAULT_CTX

    def getModelsDescriptors(self) -> list[ModelDescriptor]:
        return [ModelDescriptor(self.alias, self)]

    def getOAIModels(self) -> list[dict]:
        ctx_length = self._presented_ctx()
        return [
            {
                "id": self.alias,
                "object": "model",
                "created": 1767225600,
                "owned_by": "mlx-lm",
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
        # mlx_lm.server maps "default_model" to its CLI --model (and preserves
        # --adapter-path and --draft-model). Sending the YAALLB alias verbatim
        # would cause mlx_lm.server to attempt a fresh load of that alias.
        return "default_model"

    def createModel(
        self, descriptor: ModelDescriptor, loadOptions: LoadOptions
    ) -> BaseModel:
        return self.Model(descriptor, loadOptions)

    def _launched_model_arg(self) -> str:
        try:
            return resolve_model_path(self.model_ref)
        except FileNotFoundError:
            return self.model_ref

    def _build_command(self, model: BaseModel) -> list[str]:
        command = [
            resolve_uv_tool_binary(self.binary),
            "--model",
            self._launched_model_arg(),
        ]
        if self.host != MLX_LM_DEFAULT_HOST:
            command += ["--host", self.host]
        if self.port != MLX_LM_DEFAULT_PORT:
            command += ["--port", str(self.port)]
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
                "mlx_lm.server",
                self.ready_timeout,
            )
        except Exception:
            self.unloadModel(model)
            raise
        model._loaded = True
        model._load_state = "ready"

    def unloadModel(self, model: BaseModel) -> None:
        process = self._process
        if process is not None:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=UNLOAD_SIGINT_TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=UNLOAD_SIGTERM_TIMEOUT)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            self._process = None
        self.resident_model = None
        model._loaded = False
