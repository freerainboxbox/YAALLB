"""Tests for mlx-lm, mlx-vlm, and omlx providers and their main.py integration."""

import json
import socket
import struct
import sys
from pathlib import Path

import pytest

import main
from abstractions.descriptor import ModelDescriptor
from abstractions.load_options import LoadOptions
from providers.mlx_lm import (
    MLX_LM_DEFAULT_HOST,
    MLX_LM_DEFAULT_PORT,
    MlxLmProvider,
)
from providers.mlx_vlm import (
    MLX_VLM_DEFAULT_HOST,
    MLX_VLM_DEFAULT_PORT,
    MlxVlmProvider,
)
from providers.omlx import (
    OMLX_DEFAULT_HOST,
    OMLX_DEFAULT_PORT,
    OmlxProvider,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _write_safetensors(path: Path, tensors: dict[str, tuple[list[int], str, int]]) -> None:
    header = {}
    offset = 0
    for name, (shape, dtype, nbytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    header_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        f.write(b"\x00" * offset)


def _make_qwen4_model_dir(root: Path, backbone_mb: int = 10, engram_mb: int = 40) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["linear_attention", "qwen_sparse_attention"],
        },
    }
    (root / "config.json").write_text(json.dumps(cfg))
    _write_safetensors(
        root / "model.safetensors",
        {
            "language_model.model.embed_tokens.weight": ([1], "U8", backbone_mb * 2**20),
            "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": (
                [1],
                "U8",
                engram_mb * 2**20,
            ),
        },
    )
    return root


# --------------------------------------------------------------------------- #
# MlxLmProvider tests
# --------------------------------------------------------------------------- #
def test_mlx_lm_defaults_and_descriptors():
    p = MlxLmProvider(0, {"model_ref": "mlx-community/Qwen3-8B-4bit", "alias": "qwen3-8b"})
    assert p._type_id == "mlx-lm"
    assert p.single_resident is True
    assert p.host == MLX_LM_DEFAULT_HOST
    assert p.port == MLX_LM_DEFAULT_PORT
    assert p.endpoint_uri == f"http://{MLX_LM_DEFAULT_HOST}:{MLX_LM_DEFAULT_PORT}/v1"
    assert p.upstream_model_id("qwen3-8b") == "default_model"

    descs = p.getModelsDescriptors()
    assert len(descs) == 1
    assert descs[0].modelId == "qwen3-8b"
    assert descs[0].provider is p

    oai = p.getOAIModels()
    assert len(oai) == 1
    assert oai[0]["id"] == "qwen3-8b"
    assert oai[0]["owned_by"] == "mlx-lm"


def test_mlx_lm_build_command(tmp_path):
    model_dir = _make_qwen4_model_dir(tmp_path / "m")
    p = MlxLmProvider(
        0,
        {
            "model_ref": str(model_dir),
            "alias": "qwen4",
            "binary": "/usr/local/bin/mlx_lm.server",
            "host": "0.0.0.0",
            "port": 9001,
            "options": {
                "kv_bits": 4,
                "trust_remote_code": True,
                "temp": 0.7,
                "top_k": 0,  # default -> omitted
            },
            "extra_options": "--log-level DEBUG",
        },
    )
    model = p.createModel(ModelDescriptor("qwen4", p), LoadOptions(ctx_length=8192))
    cmd = p._build_command(model)
    assert cmd[:3] == ["/usr/local/bin/mlx_lm.server", "--model", str(model_dir.resolve())]
    assert "--host" in cmd and "0.0.0.0" in cmd
    assert "--port" in cmd and "9001" in cmd
    assert "--kv-bits" in cmd and "4" in cmd
    assert "--trust-remote-code" in cmd
    assert "--temp" in cmd and "0.7" in cmd
    assert "--top-k" not in cmd
    assert cmd[-2:] == ["--log-level", "DEBUG"]


def test_mlx_lm_memory_includes_engram_and_supports_manual_override(tmp_path):
    model_dir = _make_qwen4_model_dir(tmp_path / "q4", backbone_mb=10, engram_mb=40)
    p = MlxLmProvider(0, {"model_ref": str(model_dir), "alias": "q4", "ctx_length": 4096})
    mem = p.createModel(ModelDescriptor("q4", p), LoadOptions(ctx_length=4096)).memory()
    # mlx-lm does NOT offload engram tables: 10 + 40 MiB * 1.15 > 55 MiB
    assert mem > 55.0

    # Manual override by model ID works even when model_ref is not on disk
    p_ov = MlxLmProvider(
        0,
        {
            "model_ref": "nonexistent/repo",
            "alias": "q4",
            "model_overrides": {"q4": {"vram_mib": 12345}},
        },
    )
    assert p_ov.createModel(ModelDescriptor("q4", p_ov), LoadOptions()).memory() == 12345.0

    p_vram_map = MlxLmProvider(
        0,
        {
            "model_ref": "nonexistent/repo",
            "alias": "q4",
            "vram_overrides": {"q4": 22222},
        },
    )
    assert p_vram_map.createModel(ModelDescriptor("q4", p_vram_map), LoadOptions()).memory() == 22222.0


def test_mlx_lm_load_and_unload_real_subprocess(tmp_path):
    port = _free_port()
    script = tmp_path / "fake_mlx_lm.py"
    script.write_text(
        "import json, signal, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        self.wfile.write(json.dumps({'object': 'list', 'data': []}).encode())\n"
        "    def log_message(self, *a): pass\n"
        "srv = HTTPServer(('127.0.0.1', port), H)\n"
        "try:\n"
        "    srv.serve_forever()\n"
        "except KeyboardInterrupt:\n"
        "    pass\n"
    )
    wrapper = tmp_path / "run_fake_mlx_lm.sh"
    wrapper.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{script}' \"$@\"\n")
    wrapper.chmod(0o755)

    p = MlxLmProvider(
        0,
        {
            "model_ref": str(tmp_path),
            "alias": "fake-lm",
            "binary": str(wrapper),
            "port": port,
            "ready_timeout": 10,
        },
    )
    model = p.createModel(ModelDescriptor("fake-lm", p), LoadOptions(ctx_length=4096))
    p.loadModel(model)
    try:
        assert model.loaded is True
        assert model.load_state == "ready"
        assert p._process is not None and p._process.poll() is None
    finally:
        p.unloadModel(model)
    assert model.loaded is False
    assert p._process is None


# --------------------------------------------------------------------------- #
# MlxVlmProvider tests
# --------------------------------------------------------------------------- #
def test_mlx_vlm_defaults_command_and_memory(tmp_path):
    model_dir = _make_qwen4_model_dir(tmp_path / "vlm_q4", backbone_mb=10, engram_mb=40)
    p = MlxVlmProvider(
        0,
        {
            "model_ref": str(model_dir),
            "alias": "qwen4-vl",
            "binary": "/usr/local/bin/mlx_vlm.server",
            "port": 9002,
            "api_key": "secret-vlm",
            "options": {
                "kv_bits": 8,
                "enable_thinking": True,
                "draft_model": str(model_dir),  # bundled MTP: must not double-count!
            },
            "extra_options": "--max-pixels 1048576",
        },
    )
    assert p._type_id == "mlx-vlm"
    assert p.single_resident is True
    assert p.host == MLX_VLM_DEFAULT_HOST
    assert p.port == 9002
    assert p.upstream_model_id("qwen4-vl") == str(model_dir.resolve())

    model = p.createModel(ModelDescriptor("qwen4-vl", p), LoadOptions(ctx_length=4096))
    cmd = p._build_command(model)
    assert cmd[:3] == ["/usr/local/bin/mlx_vlm.server", "--model", str(model_dir.resolve())]
    # mlx_vlm.server CLI default host is 0.0.0.0, so 127.0.0.1 must be emitted
    assert "--host" in cmd and "127.0.0.1" in cmd
    assert "--port" in cmd and "9002" in cmd
    assert "--api-key" in cmd and "secret-vlm" in cmd
    assert "--kv-bits" in cmd and "8" in cmd
    assert "--enable-thinking" in cmd
    assert cmd[-2:] == ["--max-pixels", "1048576"]

    mem = model.memory()
    # mlx-vlm does NOT offload engram tables (50 MiB * 1.15 = 57.5 MiB), and
    # bundled draft_model == model_ref must NOT double-count to ~115 MiB.
    assert 55.0 < mem < 75.0


def test_mlx_vlm_waits_for_health_model_ready(tmp_path):
    port = _free_port()
    script = tmp_path / "fake_mlx_vlm.py"
    script.write_text(
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "calls = {'n': 0}\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        calls['n'] += 1\n"
        "        ready = calls['n'] >= 2\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        body = {'status': 'healthy', 'model_ready': ready, 'preload_in_progress': not ready, 'preload_failures': {}}\n"
        "        self.wfile.write(json.dumps(body).encode())\n"
        "    def log_message(self, *a): pass\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
    )
    wrapper = tmp_path / "run_fake_vlm.sh"
    wrapper.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{script}' \"$@\"\n")
    wrapper.chmod(0o755)

    p = MlxVlmProvider(
        0,
        {
            "model_ref": str(tmp_path),
            "alias": "fake-vlm",
            "binary": str(wrapper),
            "port": port,
            "ready_timeout": 10,
        },
    )
    model = p.createModel(ModelDescriptor("fake-vlm", p), LoadOptions(ctx_length=4096))
    p.loadModel(model)
    try:
        assert model.loaded is True
        assert model.load_state == "ready"
    finally:
        p.unloadModel(model)
    assert model.loaded is False


def test_mlx_vlm_fails_fast_on_preload_failure(tmp_path):
    port = _free_port()
    script = tmp_path / "fake_mlx_vlm_fail.py"
    script.write_text(
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        body = {'status': 'healthy', 'model_ready': False, 'preload_in_progress': False, 'preload_failures': {'language model': 'OOM'}}\n"
        "        self.wfile.write(json.dumps(body).encode())\n"
        "    def log_message(self, *a): pass\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
    )
    wrapper = tmp_path / "run_fake_vlm_fail.sh"
    wrapper.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{script}' \"$@\"\n")
    wrapper.chmod(0o755)

    p = MlxVlmProvider(
        0,
        {
            "model_ref": str(tmp_path),
            "alias": "fake-vlm-fail",
            "binary": str(wrapper),
            "port": port,
            "ready_timeout": 10,
        },
    )
    model = p.createModel(ModelDescriptor("fake-vlm-fail", p), LoadOptions(ctx_length=4096))
    with pytest.raises(RuntimeError, match="OOM"):
        p.loadModel(model)
    assert p._process is None
    assert model.loaded is False


# --------------------------------------------------------------------------- #
# OmlxProvider tests
# --------------------------------------------------------------------------- #
def test_omlx_defaults_command_and_engram_exclusion(tmp_path):
    models_root = tmp_path / "omlx_models"
    model_dir = _make_qwen4_model_dir(models_root / "qwen4-flash", backbone_mb=10, engram_mb=40)

    p_omlx = OmlxProvider(
        0,
        {
            "model_ref": str(model_dir),
            "alias": "qwen4-flash",
            "binary": "/usr/local/bin/omlx",
            "port": 9003,
            "api_key": "omlx-key",
            "options": {
                "memory_guard": "off",
                "no_cache": True,
                "hf_cache": False,
            },
            "extra_options": "--log-level debug",
        },
    )
    assert p_omlx._type_id == "omlx"
    assert p_omlx.single_resident is True
    assert p_omlx.host == OMLX_DEFAULT_HOST

    model = p_omlx.createModel(ModelDescriptor("qwen4-flash", p_omlx), LoadOptions(ctx_length=4096))
    cmd = p_omlx._build_command(model)
    assert cmd[:2] == ["/usr/local/bin/omlx", "serve"]
    assert "--model-dir" in cmd
    assert cmd[cmd.index("--model-dir") + 1] == str(models_root.resolve())
    assert "--port" in cmd and "9003" in cmd
    assert "--api-key" in cmd and "omlx-key" in cmd
    assert "--headless" in cmd
    assert "--memory-guard" in cmd and "off" in cmd
    assert "--no-cache" in cmd
    assert "--no-hf-cache" in cmd
    assert cmd[-2:] == ["--log-level", "debug"]

    # Compare omlx vs mlx-lm on the SAME Qwen4 checkpoint:
    # omlx excludes the 40 MiB engram table (+32 MiB mmap overhead -> ~43.5 MiB)
    # Wait: test with a larger engram table (200 MiB) so exclusion is unmistakably smaller!
    big_dir = _make_qwen4_model_dir(models_root / "qwen4-big", backbone_mb=10, engram_mb=200)
    p_omlx_big = OmlxProvider(0, {"model_ref": str(big_dir), "alias": "qwen4-big", "ctx_length": 4096})
    p_lm_big = MlxLmProvider(0, {"model_ref": str(big_dir), "alias": "qwen4-big", "ctx_length": 4096})
    omlx_mem = p_omlx_big.createModel(ModelDescriptor("qwen4-big", p_omlx_big), LoadOptions()).memory()
    lm_mem = p_lm_big.createModel(ModelDescriptor("qwen4-big", p_lm_big), LoadOptions()).memory()
    assert lm_mem > 240.0  # (10 + 200) * 1.15 = 241.5
    assert omlx_mem < 50.0  # 10 * 1.15 + 32 = 43.5


def test_omlx_load_resolves_upstream_id_and_triggers_load(tmp_path):
    port = _free_port()
    models_root = tmp_path / "models"
    model_dir = _make_qwen4_model_dir(models_root / "qwen4-flash", backbone_mb=1, engram_mb=1)
    resolved = str(model_dir.resolve())

    script = tmp_path / "fake_omlx.py"
    script.write_text(
        "import json, sys\n"
        "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
        f"MODEL_PATH = {resolved!r}\n"
        "port = int(sys.argv[sys.argv.index('--port') + 1])\n"
        "state = {'loaded': False}\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        self.send_response(200)\n"
        "        self.end_headers()\n"
        "        if self.path == '/v1/models':\n"
        "            body = {'object': 'list', 'data': [{'id': 'org--qwen4-flash'}]}\n"
        "        elif self.path == '/v1/models/status':\n"
        "            body = {'models': [{'id': 'org--qwen4-flash', 'model_path': MODEL_PATH, 'loaded': state['loaded'], 'is_loading': False}]}\n"
        "        else:\n"
        "            body = {}\n"
        "        self.wfile.write(json.dumps(body).encode())\n"
        "    def do_POST(self):\n"
        "        if self.path == '/v1/models/org--qwen4-flash/load':\n"
        "            state['loaded'] = True\n"
        "            self.send_response(200)\n"
        "            self.end_headers()\n"
        "            self.wfile.write(json.dumps({'status': 'ok'}).encode())\n"
        "            return\n"
        "        self.send_response(404)\n"
        "        self.end_headers()\n"
        "    def log_message(self, *a): pass\n"
        "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
    )
    wrapper = tmp_path / "run_fake_omlx.sh"
    wrapper.write_text(f"#!/bin/sh\nexec '{sys.executable}' '{script}' \"$@\"\n")
    wrapper.chmod(0o755)

    p = OmlxProvider(
        0,
        {
            "model_ref": str(model_dir),
            "alias": "my-qwen4",
            "binary": str(wrapper),
            "port": port,
            "ready_timeout": 10,
            "load_timeout": 10,
        },
    )
    model = p.createModel(ModelDescriptor("my-qwen4", p), LoadOptions(ctx_length=4096))
    p.loadModel(model)
    try:
        assert model.loaded is True
        assert model.load_state == "ready"
        assert p.upstream_model_id("my-qwen4") == "org--qwen4-flash"
    finally:
        p.unloadModel(model)
    assert model.loaded is False
    assert p._process is None


# --------------------------------------------------------------------------- #
# main.py wiring tests
# --------------------------------------------------------------------------- #
def test_main_loads_all_three_providers_and_filters_vram_mib(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mlx-lm": [{"model_ref": "a/b", "alias": "lm-1", "port": 8101}],
                "mlx-vlm": [{"model_ref": "c/d", "alias": "vlm-1", "port": 8102}],
                "omlx": [{"model_ref": "e/f", "alias": "omlx-1", "port": 8103}],
            }
        )
    )
    providers = main.load_providers(str(cfg_path))
    assert [p._type_id for p in providers] == ["mlx-lm", "mlx-vlm", "omlx"]
    assert isinstance(providers[0], MlxLmProvider)
    assert isinstance(providers[1], MlxVlmProvider)
    assert isinstance(providers[2], OmlxProvider)

    # vram_mib is an internal override key and must never leak onto the wire
    assert "vram_mib" in main.INTERNAL_OVERRIDE_KEYS
    fwd = main._forward_body(
        {"model": "lm-1", "messages": []},
        {"vram_mib": 12000, "temperature": 0.6},
        providers[0],
    )
    assert "vram_mib" not in fwd
    assert fwd["temperature"] == 0.6
    assert fwd["model"] == "default_model"

    # mlx-vlm and omlx relay upstream errors directly once loaded
    assert "mlx-vlm" in main._RELAYS_UPSTREAM_ERRORS
    assert "omlx" in main._RELAYS_UPSTREAM_ERRORS
