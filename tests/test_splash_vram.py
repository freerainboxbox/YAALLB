"""Tests for Splash GPU + ANE memory residency estimation and GGUF/MLX parsing."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from providers.splash_vram import (
    DEFAULT_DRAFTS,
    SplashMemoryBreakdown,
    estimate_splash_vram_breakdown,
    estimate_splash_vram_mib,
    parse_gguf_header,
    parse_splash_context,
    parse_splash_size,
    resolve_splash_binary,
    split_splash_model_id,
)

MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

# GGUF value type codes
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8

# GGML tensor type codes
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q4_0 = 2
_GGML_TYPE_Q8_0 = 8
_GGML_TYPE_Q4_K = 12
_GGML_TYPE_IQ4_NL = 20
_GGML_TYPE_BF16 = 30


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    metadata: dict[str, object],
    tensors: list[tuple[str, tuple[int, ...], int]],
) -> None:
    """Write a minimal valid GGUF v3 header (no tensor payload bytes needed)."""
    parts: list[bytes] = [
        b"GGUF",
        struct.pack("<IQQ", 3, len(tensors), len(metadata)),
    ]
    for key, value in metadata.items():
        parts.append(_pack_gguf_str(key))
        if isinstance(value, str):
            parts.append(struct.pack("<I", _GGUF_TYPE_STRING))
            parts.append(_pack_gguf_str(value))
        elif isinstance(value, int):
            parts.append(struct.pack("<II", _GGUF_TYPE_UINT32, value))
        else:
            raise TypeError(f"unsupported test metadata type: {type(value)}")

    offset = 0
    for name, dims, ggml_type in tensors:
        parts.append(_pack_gguf_str(name))
        parts.append(struct.pack("<I", len(dims)))
        for d in dims:
            parts.append(struct.pack("<Q", d))
        parts.append(struct.pack("<IQ", ggml_type, offset))
        offset += 64

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(parts))


def _write_safetensors_stub(path: Path, tensors: dict[str, tuple[str, list[int], int]]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name, (dtype, shape, nbytes) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        if offset > 0:
            f.seek(8 + len(raw) + offset - 1)
            f.write(b"\x00")


def _make_draft_dir(root: Path, nbytes: int = 750 * MiB) -> Path:
    draft = root / "draft"
    draft.mkdir(parents=True, exist_ok=True)
    (draft / "config.json").write_text(json.dumps({"model_type": "dflash", "torch_dtype": "bfloat16"}))
    _write_safetensors_stub(
        draft / "model.safetensors",
        {"layers.0.weight": ("BF16", [1024, nbytes // 2048], nbytes)},
    )
    return draft


def _make_dense_qwen38_gguf(root: Path) -> Path:
    """Create a synthetic Qwen3.8-27B dense GGUF directory."""
    model_dir = root / "qwen38_27b"
    meta = {
        "general.architecture": "qwen35",
        "general.name": "Qwen3.8-27B",
        "qwen35.block_count": 64,
        "qwen35.context_length": 262144,
        "qwen35.embedding_length": 5120,
        "qwen35.feed_forward_length": 17408,
        "qwen35.attention.head_count": 24,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256,
        "qwen35.full_attention_interval": 4,
        "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 16,
        "qwen35.ssm.time_step_rank": 48,
        "qwen35.ssm.inner_size": 6144,
        "qwen35.ssm.conv_kernel": 4,
    }
    # 16 GiB worth of dense Q4_K weights + 1 GiB BF16 output head
    # Q4_K = 144 bytes per 256 elements => 16 GiB ≈ 30,541,989,632 elements
    tensors = [
        ("blk.0.ffn_gate.weight", (5120, 17408 * 340), _GGML_TYPE_Q4_K),
        ("output.weight", (5120, 102400), _GGML_TYPE_BF16),
    ]
    _write_synthetic_gguf(model_dir / "Qwen3.8-27B-UD-Q4_K_M.gguf", meta, tensors)
    mmproj = model_dir / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"GGUF" + b"\x00" * (100 * MiB - 4))
    return model_dir


def _make_qwen4_moe_ple_gguf(root: Path) -> Path:
    """Create a synthetic two-part Qwen4-35B-A3B GGUF with routed experts and PLE table."""
    model_dir = root / "qwen4_35b"
    meta = {
        "general.architecture": "qwen4exp",
        "general.name": "Qwen4-35B-A3B",
        "qwen4exp.block_count": 41,
        "qwen4exp.context_length": 1048576,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "qwen4exp.expert_count": 256,
        "qwen4exp.expert_used_count": 8,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.ssm.state_size": 128,
        "qwen4exp.ssm.group_count": 16,
        "qwen4exp.ssm.time_step_rank": 32,
        "qwen4exp.ssm.inner_size": 4096,
        "qwen4exp.ssm.conv_kernel": 4,
        "qwen4exp.embedding_length_per_layer_input": 128,
    }
    # Part 1: backbone (~2 GiB Q8_0) + routed experts (~16 GiB Q4_K)
    part1_tensors = [
        ("token_embd.weight", (2048, 983040), _GGML_TYPE_Q8_0),
        ("blk.0.ffn_gate_exps.weight", (2048, 512, 256 * 114), _GGML_TYPE_Q4_K),
    ]
    # Part 2: 10.73 GiB IQ4_NL PLE table (128 x 160,003,584 -> 72 bytes/row)
    part2_tensors = [
        ("per_layer_token_embd.weight", (128, 160003584), _GGML_TYPE_IQ4_NL),
    ]
    _write_synthetic_gguf(
        model_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", meta, part1_tensors
    )
    _write_synthetic_gguf(
        model_dir / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", meta, part2_tensors
    )
    mmproj = model_dir / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"GGUF" + b"\x00" * (800 * MiB - 4))
    return model_dir


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def test_split_splash_model_id():
    assert split_splash_model_id("unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M") == (
        "unsloth/Qwen4-35B-A3B-GGUF",
        "UD-Q4_K_M",
    )
    assert split_splash_model_id("mlx-community/Qwen3.8-27B-4bit") == (
        "mlx-community/Qwen3.8-27B-4bit",
        None,
    )


def test_parse_splash_size_and_context():
    assert parse_splash_size("auto") is None
    assert parse_splash_size("28G") == 28 * GiB
    assert parse_splash_size("2.5G") == int(2.5 * GiB)
    assert parse_splash_size("512M") == 512 * MiB
    assert parse_splash_size("0") == 0
    assert parse_splash_size(1024) == 1024

    assert parse_splash_context("auto") is None
    assert parse_splash_context("128K") == 128 * 1024
    assert parse_splash_context("1M") == 1_000_000
    assert parse_splash_context(262144) == 262144


def test_gguf_header_parser_reads_metadata_and_tensor_sizes(tmp_path):
    gguf_path = tmp_path / "tiny.gguf"
    _write_synthetic_gguf(
        gguf_path,
        {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41},
        [
            ("per_layer_token_embd.weight", (128, 160003584), _GGML_TYPE_IQ4_NL),
            ("output.weight", (2048, 1024), _GGML_TYPE_BF16),
        ],
    )
    header = parse_gguf_header(gguf_path)
    assert header.metadata["general.architecture"] == "qwen4exp"
    assert header.metadata["qwen4exp.block_count"] == 41
    by_name = {t.name: t for t in header.tensors}
    # 128 * 160,003,584 / 32 * 18 = 11,520,258,048 bytes (exact IQ4_NL size)
    assert by_name["per_layer_token_embd.weight"].nbytes == (128 * 160003584 // 32) * 18
    assert by_name["output.weight"].nbytes == 2048 * 1024 * 2


# --------------------------------------------------------------------------- #
# GPU + ANE memory residency tests
# --------------------------------------------------------------------------- #
def test_dense_model_includes_gpu_and_ane_residency_and_respects_disable_ane(tmp_path):
    model_dir = _make_dense_qwen38_gguf(tmp_path)
    draft_dir = _make_draft_dir(tmp_path, 750 * MiB)

    with_ane = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        ctx_length=65536,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={},
    )
    assert isinstance(with_ane, SplashMemoryBreakdown)
    assert with_ane.family == "Qwen3.8-27B"
    # AneFfn::plannedBytes for hidden=5120, intermediate=17408, layers=64 (~555 MiB)
    assert 450 * MiB < with_ane.ane_metal_bytes < 650 * MiB
    # aned compiled program intermediate buffers (~660 MiB)
    assert 550 * MiB < with_ane.ane_service_bytes < 800 * MiB
    assert with_ane.ane_total_bytes == with_ane.ane_metal_bytes + with_ane.ane_service_bytes

    without_ane = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        ctx_length=65536,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"disable_ane": True},
    )
    assert without_ane.ane_metal_bytes == 0
    assert without_ane.ane_service_bytes == 0
    assert without_ane.ane_total_bytes == 0
    assert with_ane.total_bytes - without_ane.total_bytes == with_ane.ane_total_bytes


def test_max_memory_caps_gpu_metal_budget_but_preserves_outside_metal_ane_service(tmp_path):
    model_dir = _make_dense_qwen38_gguf(tmp_path)
    draft_dir = _make_draft_dir(tmp_path, 750 * MiB)

    capped = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        ctx_length=65536,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"max_memory": "12G"},
    )
    assert capped.effective_gpu_bytes == 12 * GiB
    assert capped.ane_service_bytes > 500 * MiB
    assert capped.total_bytes == 12 * GiB + capped.ane_service_bytes


def test_weights_auto_shrinks_16bit_tensors_to_q8_0(tmp_path):
    model_dir = _make_dense_qwen38_gguf(tmp_path)
    draft_dir = _make_draft_dir(tmp_path, 750 * MiB)

    original = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        ctx_length=32768,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"weights": "original", "disable_ane": True},
    )
    auto = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M",
        ctx_length=32768,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"weights": "auto", "disable_ane": True},
    )
    # output.weight is 1000 MiB BF16 -> ~531 MiB Q8_0 (saves ~469 MiB)
    saved = original.target_weights_bytes - auto.target_weights_bytes
    assert 400 * MiB < saved < 550 * MiB


def test_moe_ple_model_has_zero_ane_and_handles_ple_expert_vision_kv_state_options(tmp_path):
    model_dir = _make_qwen4_moe_ple_gguf(tmp_path)
    draft_dir = _make_draft_dir(tmp_path, 750 * MiB)

    base = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={},
    )
    assert base.family == "Qwen4-35B-A3B"
    # MoE target never uses ANE
    assert base.ane_metal_bytes == 0
    assert base.ane_service_bytes == 0
    # Default ple_memory=auto streams the 10.73 GiB table through ~237 MiB cache
    assert 150 * MiB <= base.streamed_table_bytes <= 350 * MiB
    assert base.vision_weights_bytes == 800 * MiB
    # BF16 draft (750 MiB) quantized to 4-bit (~250 MiB)
    assert 200 * MiB <= base.draft_weights_bytes <= 300 * MiB

    # ple_memory="off" loads the entire 10.73 GiB PLE table into RAM
    ple_off = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"ple_memory": "off"},
    )
    assert ple_off.streamed_table_bytes == 0
    assert ple_off.total_bytes - base.total_bytes > 10 * GiB

    # ple_memory="2G" sets the streamed table store to 2 GiB
    ple_2g = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"ple_memory": "2G"},
    )
    assert ple_2g.streamed_table_bytes == 2 * GiB

    # expert_memory="8G" streams the ~16 GiB routed experts through an 8 GiB store
    exp_8g = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"expert_memory": "8G"},
    )
    assert exp_8g.streamed_experts_bytes == 8 * GiB
    assert base.total_bytes - exp_8g.total_bytes > 7 * GiB

    # language_only=True excludes the 800 MiB mmproj
    lang_only = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"language_only": True},
    )
    assert lang_only.vision_weights_bytes == 0
    assert base.total_bytes - lang_only.total_bytes == 800 * MiB

    # kv_format="bf16" nearly doubles KV cache bytes vs "int8"
    kv_bf16 = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"kv_format": "bf16"},
    )
    assert kv_bf16.kv_cache_bytes > int(base.kv_cache_bytes * 1.8)

    # state_format="bf16" halves recurrent lane states vs "fp32"
    state_bf16 = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        model_dir=str(model_dir),
        draft_model=str(draft_dir),
        options={"state_format": "bf16"},
    )
    assert state_bf16.lane_state_bytes < int(base.lane_state_bytes * 0.6)


def test_real_cached_qwen4_35b_if_present():
    """Verify estimation against the real cached Qwen4-35B-A3B GGUF when present on disk."""
    cache_root = Path.home() / ".cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF"
    if not cache_root.is_dir():
        pytest.skip("unsloth/Qwen4-35B-A3B-GGUF not cached locally")

    auto_bd = estimate_splash_vram_breakdown(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        options={},
    )
    assert auto_bd.family == "Qwen4-35B-A3B"
    assert auto_bd.ane_total_bytes == 0
    # ~22.0 GiB weights + ~0.23 GiB PLE + ~0.84 GiB mmproj + ~0.25 GiB draft + ~1.3 GiB KV + ~0.3 GiB states + ~1.3 GiB runtime
    assert 24 * GiB < auto_bd.total_bytes < 30 * GiB

    ple_off_mib = estimate_splash_vram_mib(
        model_ref="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
        ctx_length=131072,
        options={"ple_memory": "off"},
    )
    assert 34 * 1024 < ple_off_mib < 42 * 1024


def test_resolve_splash_binary_handles_absolute_path():
    assert resolve_splash_binary("/custom/bin/splash") == "/custom/bin/splash"
    assert DEFAULT_DRAFTS["Qwen4-35B-A3B"] == "RadixArk/Qwen4-35B-A3B-Dflash2"
