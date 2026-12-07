"""Tests for SplashProvider CLI flags, lifecycle, readiness, and YAALLB wiring."""

from __future__ import annotations

import socket
import sys
import textwrap
from pathlib import Path

import pytest

import main as yaallb_main
from abstractions.load_options import LoadOptions
from providers import SplashProvider
from providers.splash import SPLASH_OPTIONS


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_stub_splash_script(tmp_path: Path, *, ready_after: int = 2, fail_exit: bool = False) -> Path:
    """Create a real executable Python script mimicking ``splash serve``."""
    script = tmp_path / "fake_splash"
    if fail_exit:
        code = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import sys
            sys.exit(2)
            """
        )
    else:
        code = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import http.server
            import json
            import signal
            import sys
            import threading

            args = sys.argv[1:]
            host = "127.0.0.1"
            port = 8000
            for i, a in enumerate(args):
                if a == "--host" and i + 1 < len(args):
                    host = args[i + 1]
                elif a == "--port" and i + 1 < len(args):
                    port = int(args[i + 1])

            probes = [0]

            class Handler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    if self.path == "/ready":
                        probes[0] += 1
                        if probes[0] < {ready_after}:
                            self.send_response(503)
                            self.send_header("Content-Type", "application/json")
                            self.end_headers()
                            self.wfile.write(b'{{"status":"unavailable"}}')
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(b'{{"status":"ready"}}')
                        return
                    if self.path == "/v1/models":
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({{"object": "list", "data": []}}).encode())
                        return
                    self.send_response(404)
                    self.end_headers()

                def log_message(self, *args):
                    pass

            httpd = http.server.ThreadingHTTPServer((host, port), Handler)

            def _stop(_sig, _frame):
                threading.Thread(target=httpd.shutdown, daemon=True).start()

            signal.signal(signal.SIGTERM, _stop)
            signal.signal(signal.SIGINT, _stop)
            httpd.serve_forever()
            """
        )
    script.write_text(code)
    script.chmod(0o755)
    return script


# --------------------------------------------------------------------------- #
# Wiring & defaults
# --------------------------------------------------------------------------- #
def test_splash_registered_in_main():
    assert yaallb_main.PROVIDER_TYPES["splash"] is SplashProvider
    assert "splash" in yaallb_main._SPAWNED_PROVIDERS
    assert "splash" in yaallb_main._RELAYS_UPSTREAM_ERRORS


def test_splash_provider_defaults_and_descriptors():
    p = SplashProvider(
        0,
        {
            "model_ref": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "alias": "qwen4-35b",
            "ctx_length": 131072,
        },
    )
    assert p._type_id == "splash"
    assert p.single_resident is True
    assert p.host == "127.0.0.1"
    assert p.port == 8000
    assert p.endpoint_uri == "http://127.0.0.1:8000/v1"
    assert p.upstream_model_id("qwen4-35b") == "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"

    descs = p.getModelsDescriptors()
    assert len(descs) == 1
    assert descs[0].modelId == "qwen4-35b"

    oai = p.getOAIModels()
    assert len(oai) == 1
    assert oai[0]["id"] == "qwen4-35b"
    assert oai[0]["owned_by"] == "splash"
    assert oai[0]["context_length"] == 131072


# --------------------------------------------------------------------------- #
# CLI command construction (all double-dash engine & sampling flags from api.md)
# --------------------------------------------------------------------------- #
def test_build_command_default_headless_flags():
    p = SplashProvider(
        0,
        {
            "binary": "/opt/homebrew/bin/splash",
            "model_ref": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "alias": "qwen4-35b",
            "port": 8010,
            "ctx_length": 131072,
        },
    )
    model = p.createModel(p.getModelsDescriptors()[0], LoadOptions(ctx_length=4096))
    cmd = p._build_command(model)
    assert cmd[:4] == [
        "/opt/homebrew/bin/splash",
        "serve",
        "--model",
        "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
    ]
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "8010"
    assert "--max-context" in cmd and cmd[cmd.index("--max-context") + 1] == "131072"
    # Default YAALLB headless safeguards: disable webui and idle-release unless configured
    assert "--no-webui" in cmd
    assert "--idle-release" in cmd and cmd[cmd.index("--idle-release") + 1] == "off"
    # Default host is omitted
    assert "--host" not in cmd


def test_build_command_supports_all_api_md_engine_and_sampling_flags():
    options = {
        # Model / source
        "model_dir": "/models/qwen4",
        "mmproj": "/models/mmproj-BF16.gguf",
        "revision": "main",
        "draft_model": "/models/draft",
        "draft_revision": "v1",
        "language_only": True,
        "offline": True,
        # Memory & context
        "max_memory": "28G",
        "ple_memory": "2G",
        "expert_memory": "16G",
        "sparse_kv_memory": "1200M",
        "weights": "auto",
        "kv_format": "bf16",
        "state_format": "bf16",
        "cached_states": "exact",
        "idle_release": "30m",
        # SSD cache
        "max_cache_disk": "16G",
        "max_cache_disk_writes": "200G",
        "cache_history_spacing": "16K",
        "persistent_cache": True,
        "cache_dir": "/tmp/splash-cache",
        # Sampling & reasoning & API
        "sampling_default": {
            "temperature": 0.6,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "presence_penalty": 1.5,
            "frequency_penalty": 0.2,
            "repetition_penalty": 1.05,
        },
        "reasoning_effort": "high",
        "default_reasoning_effort": "medium",
        "thinking_token_budget": 4096,
        "strict_thinking": True,
        "thinking_end_text": "Done.\n</think>",
        "chat_template_file": "/tmp/template.jinja",
        "served_model_name": ["qwen4-alias", "qwen4-alt"],
        "announce_served_name": True,
        # Requests & engine execution
        "max_request_size": "256M",
        "max_image_pixels": 2097152,
        "request_timeout": "30m",
        "shutdown_timeout": "10s",
        "queue_size": 64,
        "max_concurrent_requests": 6,
        "decode_share": 0.25,
        "disable_ane": True,
        "recalibrate_ane": True,
        "activations": "bf16",
        "loop_adapter": "sliderforthewin/Looped-Qwen4-35B-A3B:mlx/default_t2",
        "verify_rows": "all",
        "allow_idle_sleep": True,
        # Network
        "allowed_host": ["mymac.local"],
        "allowed_origin": ["http://localhost:3000"],
        "no_webui": False,
    }
    p = SplashProvider(
        0,
        {
            "binary": "/opt/homebrew/bin/splash",
            "host": "0.0.0.0",
            "port": 8005,
            "model_ref": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "alias": "qwen4-35b",
            "api_key": "secret-token",
            "options": options,
            "extra_options": "--custom-flag 1",
        },
    )
    model = p.createModel(p.getModelsDescriptors()[0], LoadOptions(ctx_length=65536))
    cmd = p._build_command(model)

    expected_pairs = [
        ("--host", "0.0.0.0"),
        ("--port", "8005"),
        ("--max-context", "65536"),
        ("--model-dir", "/models/qwen4"),
        ("--mmproj", "/models/mmproj-BF16.gguf"),
        ("--revision", "main"),
        ("--draft-model", "/models/draft"),
        ("--draft-revision", "v1"),
        ("--max-memory", "28G"),
        ("--ple-memory", "2G"),
        ("--expert-memory", "16G"),
        ("--sparse-kv-memory", "1200M"),
        ("--weights", "auto"),
        ("--kv-format", "bf16"),
        ("--state-format", "bf16"),
        ("--cached-states", "exact"),
        ("--idle-release", "30m"),
        ("--max-cache-disk", "16G"),
        ("--max-cache-disk-writes", "200G"),
        ("--cache-history-spacing", "16K"),
        ("--cache-dir", "/tmp/splash-cache"),
        ("--reasoning-effort", "high"),
        ("--default-reasoning-effort", "medium"),
        ("--thinking-token-budget", "4096"),
        ("--thinking-end-text", "Done.\n</think>"),
        ("--chat-template-file", "/tmp/template.jinja"),
        ("--max-request-size", "256M"),
        ("--max-image-pixels", "2097152"),
        ("--request-timeout", "30m"),
        ("--shutdown-timeout", "10s"),
        ("--queue-size", "64"),
        ("--max-concurrent-requests", "6"),
        ("--decode-share", "0.25"),
        ("--activations", "bf16"),
        ("--loop-adapter", "sliderforthewin/Looped-Qwen4-35B-A3B:mlx/default_t2"),
        ("--verify-rows", "all"),
        ("--served-model-name", "qwen4-alias"),
        ("--served-model-name", "qwen4-alt"),
        ("--allowed-host", "mymac.local"),
        ("--allowed-origin", "http://localhost:3000"),
        ("--sampling-default", "temperature=0.6"),
        ("--sampling-default", "top_p=0.9"),
        ("--sampling-default", "top_k=40"),
        ("--sampling-default", "min_p=0.05"),
        ("--sampling-default", "presence_penalty=1.5"),
        ("--sampling-default", "frequency_penalty=0.2"),
        ("--sampling-default", "repetition_penalty=1.05"),
        ("--custom-flag", "1"),
    ]
    for flag, value in expected_pairs:
        indices = [i for i, tok in enumerate(cmd) if tok == flag]
        assert indices, f"missing flag {flag} in {cmd}"
        assert any(cmd[i + 1] == value for i in indices), f"missing {flag} {value} in {cmd}"

    expected_flags = [
        "--language-only",
        "--offline",
        "--persistent-cache",
        "--strict-thinking",
        "--announce-served-name",
        "--disable-ane",
        "--recalibrate-ane",
        "--allow-idle-sleep",
    ]
    for flag in expected_flags:
        assert flag in cmd, f"missing boolean flag {flag}"

    # no_webui=False suppresses --no-webui
    assert "--no-webui" not in cmd

    # api_key is passed via SPLASH_API_KEY env var (never leaked on argv)
    assert "--api-key" not in cmd
    env = p._spawn_env()
    assert env is not None and env["SPLASH_API_KEY"] == "secret-token"


def test_sampling_default_also_accepts_list_form():
    p = SplashProvider(
        0,
        {
            "binary": "/opt/homebrew/bin/splash",
            "model_ref": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "alias": "qwen4",
            "options": {
                "sampling_default": ["temperature=0.7", "presence_penalty=1.5"],
                "max_context": "128K",
            },
        },
    )
    model = p.createModel(p.getModelsDescriptors()[0], LoadOptions(ctx_length=4096))
    cmd = p._build_command(model)
    assert cmd[cmd.index("--max-context") + 1] == "128K"
    assert p._effective_ctx(model) == 128 * 1024
    indices = [i for i, tok in enumerate(cmd) if tok == "--sampling-default"]
    assert [cmd[i + 1] for i in indices] == ["temperature=0.7", "presence_penalty=1.5"]


def test_all_api_md_double_dash_flags_are_covered():
    """Every engine/sampling double-dash flag documented in Splash's docs/api.md is supported."""
    api_md_flags = {
        "--no-webui",
        "--request-timeout",
        "--max-request-size",
        "--queue-size",
        "--sampling-default",
        "--activations",
        "--state-format",
        "--verify-rows",
        "--max-image-pixels",
        "--language-only",
        "--idle-release",
        "--cached-states",
        "--weights",
        "--max-cache-disk-writes",
        "--persistent-cache",
        "--max-concurrent-requests",
        "--max-memory",
        "--expert-memory",
        "--reasoning-effort",
    }
    registered_flags = {spec[0] for spec in SPLASH_OPTIONS.values()}
    assert api_md_flags <= registered_flags


# --------------------------------------------------------------------------- #
# Manual VRAM override
# --------------------------------------------------------------------------- #
def test_manual_vram_override_precedence():
    p = SplashProvider(
        0,
        {
            "model_ref": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "alias": "qwen4",
            "vram_mib": 10000,
            "vram_overrides": {"qwen4": 20000},
            "model_overrides": {"qwen4": {"vram_mib": 28000}},
        },
    )
    model = p.createModel(p.getModelsDescriptors()[0], LoadOptions(ctx_length=4096))
    assert model.memory() == 28000.0


# --------------------------------------------------------------------------- #
# Real local subprocess lifecycle + /ready polling
# --------------------------------------------------------------------------- #
def test_load_and_unload_polls_ready_endpoint_and_stops_cleanly(tmp_path):
    port = _free_port()
    stub = _make_stub_splash_script(tmp_path, ready_after=2)
    p = SplashProvider(
        0,
        {
            "binary": str(stub),
            "port": port,
            "model_ref": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "alias": "qwen4",
            "ready_timeout": 10,
        },
    )
    model = p.createModel(p.getModelsDescriptors()[0], LoadOptions(ctx_length=8192))
    try:
        p.loadModel(model)
        assert model.loaded is True
        assert model.load_state == "ready"
        assert p.resident_model is model
        assert p._process is not None and p._process.poll() is None
    finally:
        p.unloadModel(model)

    assert model.loaded is False
    assert p.resident_model is None
    assert p._process is None


def test_load_fails_fast_when_splash_exits_early(tmp_path):
    port = _free_port()
    stub = _make_stub_splash_script(tmp_path, fail_exit=True)
    p = SplashProvider(
        0,
        {
            "binary": str(stub),
            "port": port,
            "model_ref": "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            "alias": "qwen4",
            "ready_timeout": 10,
        },
    )
    model = p.createModel(p.getModelsDescriptors()[0], LoadOptions(ctx_length=8192))
    with pytest.raises(RuntimeError, match="exited before becoming ready"):
        p.loadModel(model)
    assert model.loaded is False
    assert p._process is None
