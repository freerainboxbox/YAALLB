"""Tests for shared MLX VRAM estimation, engram offload filtering, and path/binary resolution."""

import json
import os
import struct
from pathlib import Path

import pytest

from providers.mlx_vram import (
    ENGRAM_MMAP_OVERHEAD_BYTES,
    WORKING_SET_OVERHEAD,
    engram_offload_family,
    estimate_mlx_vram_mib,
    is_engram_offload_tensor,
    kv_cache_bytes,
    manual_vram_override_mib,
    resolve_model_path,
    resolve_uv_tool_binary,
    weight_bytes_from_checkpoint,
)


def _write_safetensors(path: Path, tensors: dict[str, tuple[list[int], str, int]]) -> None:
    """Write a valid minimal safetensors file with exact header data_offsets.

    ``tensors`` maps tensor_name -> (shape, dtype_str, nbytes).
    Payload bytes are zero-filled to match the declared offsets so header size
    validation passes cleanly.
    """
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


def _make_sharded_checkpoint(
    root: Path,
    config: dict,
    shards: dict[str, dict[str, tuple[list[int], str, int]]],
    extra_files: dict[str, dict[str, tuple[list[int], str, int]]] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config))
    weight_map = {}
    for shard_name, tensors in shards.items():
        shard_path = root / shard_name
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        _write_safetensors(shard_path, tensors)
        for key in tensors:
            weight_map[key] = shard_name
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    if extra_files:
        for rel_name, tensors in extra_files.items():
            file_path = root / rel_name
            file_path.parent.mkdir(parents=True, exist_ok=True)
            _write_safetensors(file_path, tensors)
    return root


# --------------------------------------------------------------------------- #
# Basic safetensors weight reading (single-file and sharded)
# --------------------------------------------------------------------------- #
def test_single_file_safetensors_weight_bytes(tmp_path):
    cfg = {
        "model_type": "llama",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _write_safetensors(
        tmp_path / "model.safetensors",
        {
            "model.embed_tokens.weight": ([128, 64], "BF16", 16384),
            "model.layers.0.self_attn.q_proj.weight": ([64, 16], "U32", 4096),
            "model.layers.0.self_attn.q_proj.scales": ([64, 2], "BF16", 256),
            "model.layers.0.self_attn.q_proj.biases": ([64, 2], "BF16", 256),
            "model.layers.0.mlp.gate_proj.weight": ([128, 64], "F8_E4M3", 8192),
            "model.layers.0.mlp.gate_proj.scale": ([4, 2], "F8_E8M0", 8),
        },
    )
    resident, excluded = weight_bytes_from_checkpoint(tmp_path, cfg, exclude_engram=False)
    assert resident == 16384 + 4096 + 256 + 256 + 8192 + 8
    assert excluded == 0


# --------------------------------------------------------------------------- #
# Engram table detection & exclusion across Qwen4, DeepSeek V4.1, Hy4 Flash
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "model_type",
    [
        "qwen4",
        "qwen4_text",
        "qwen4_exp",
        "qwen4_exp_text",
        "qwen4exp",
        "qwen4_moe",
        "qwen4_moe_text",
    ],
)
def test_qwen4_engram_table_excluded_only_when_enabled(tmp_path, model_type):
    cfg = {
        "model_type": model_type,
        "text_config": {
            "model_type": model_type,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "qwen_sparse_attention",
            ],
        },
    }
    assert engram_offload_family(cfg) == "qwen4"

    # Mix all known Qwen4 / Qwen4-Exp / Qwen3.8-Flash-Next PLE n-gram table
    # naming variants alongside regular backbone + non-table PLE tensors.
    backbone_bytes = 20_000
    engram_bytes = 500_000 + 20_000 + 20_000 + 400_000 + 300_000 + 100_000 + 4
    ckpt = _make_sharded_checkpoint(
        tmp_path / model_type,
        cfg,
        {
            "model-00001-of-00002.safetensors": {
                "language_model.model.embed_tokens.weight": ([100, 100], "BF16", 12_000),
                "language_model.model.layers.0.ple.proj.weight": ([64, 64], "BF16", 8_000),
            },
            "model-00002-of-00002.safetensors": {
                "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": (
                    [1000, 125],
                    "U32",
                    500_000,
                ),
                "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.scales": (
                    [1000, 10],
                    "BF16",
                    20_000,
                ),
                "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.biases": (
                    [1000, 10],
                    "BF16",
                    20_000,
                ),
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": (
                    [1000, 100],
                    "U32",
                    400_000,
                ),
                "model.layers.2.ple.ple_embedding.ngram_embedding.0.weight": (
                    [1000, 75],
                    "U32",
                    300_000,
                ),
                "model.layers.3.ple.ple_embedding.ngram_embedding.weight": (
                    [1000, 50],
                    "F8_E4M3",
                    100_000,
                ),
                "model.layers.3.ple.ple_embedding.ngram_embedding.weight_scale": (
                    [1],
                    "F32",
                    4,
                ),
            },
        },
    )

    # mlx-lm / mlx-vlm: NO disk offloading -> engram tables included!
    full_bytes, full_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=False)
    assert full_bytes == backbone_bytes + engram_bytes
    assert full_excl == 0

    # omlx: engram tables excluded! Non-table PLE projection kept!
    offload_bytes, offload_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=True)
    assert offload_bytes == backbone_bytes
    assert offload_excl == engram_bytes


def test_deepseek_v41_standard_engram_excluded_only_when_enabled(tmp_path):
    cfg = {
        "model_type": "deepseek_v41",
        "n_layers": 2,
        "dim": 64,
        "n_heads": 4,
        "kv_lora_rank": 32,
        "rope_head_dim": 16,
        "engram_layer_ids": [1],
    }
    assert engram_offload_family(cfg) == "deepseek_v41"

    backbone_bytes = 10_000 + 5_000 + 256
    engram_bytes = 800_000 + 16_000 + 16_000
    ckpt = _make_sharded_checkpoint(
        tmp_path / "ds41",
        cfg,
        {
            "model-00001-of-00001.safetensors": {
                "embed.weight": ([100, 50], "BF16", 10_000),
                "layers.1.engram.wkv.weight": ([50, 50], "BF16", 5_000),
                "layers.1.engram.q_weight": ([2, 64], "BF16", 256),
                "layers.1.engram.embed.weight": ([1000, 200], "U32", 800_000),
                "layers.1.engram.embed.scales": ([1000, 8], "BF16", 16_000),
                "layers.1.engram.embed.biases": ([1000, 8], "BF16", 16_000),
            }
        },
    )

    full_bytes, full_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=False)
    assert full_bytes == backbone_bytes + engram_bytes
    assert full_excl == 0

    offload_bytes, offload_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=True)
    assert offload_bytes == backbone_bytes
    assert offload_excl == engram_bytes


def test_deepseek_v41_converted_omlx_engram_tables(tmp_path):
    cfg = {
        "model_type": "deepseek_v41",
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "num_attention_heads": 4,
        "kv_lora_rank": 32,
        "qk_rope_head_dim": 16,
        "omlx_deepseek_v41": {
            "version": 1,
            "engram_tables": {
                "language_model.layers.1.engram.embed": {
                    "weight_file": "engram/table-1.safetensors",
                    "weight_key": "custom.engram.table.weight",
                    "scale_file": "engram/table-1.safetensors",
                    "scale_key": "custom.engram.table.scales",
                    "bias_key": "custom.engram.table.biases",
                }
            },
        },
    }
    backbone_bytes = 24_000
    engram_bytes = 600_000 + 12_000 + 12_000
    ckpt = _make_sharded_checkpoint(
        tmp_path / "ds41_converted",
        cfg,
        {
            "model-00001-of-00001.safetensors": {
                "language_model.embed.weight": ([200, 60], "BF16", 24_000),
            }
        },
        extra_files={
            "engram/table-1.safetensors": {
                "custom.engram.table.weight": ([1000, 150], "U32", 600_000),
                "custom.engram.table.scales": ([1000, 6], "BF16", 12_000),
                "custom.engram.table.biases": ([1000, 6], "BF16", 12_000),
            }
        },
    )

    offload_bytes, offload_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=True)
    assert offload_bytes == backbone_bytes
    assert offload_excl == engram_bytes

    full_bytes, full_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=False)
    assert full_bytes == backbone_bytes + engram_bytes
    assert full_excl == 0


@pytest.mark.parametrize("model_type", ["hy_v4_flash", "hy_v4", "hy4_flash"])
def test_hy4_flash_engram_excluded_only_when_enabled(tmp_path, model_type):
    cfg = {
        "model_type": model_type,
        "text_config": {
            "model_type": model_type,
            "hidden_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "kv_lora_rank": 32,
            "qk_rope_head_dim": 16,
            "engram_layer_ids": [2],
        },
    }
    assert engram_offload_family(cfg) == "hy_v4"

    backbone_bytes = 12_000 + 4_000 + 8_000
    engram_bytes = 700_000 + 14_000 + 14_000
    ckpt = _make_sharded_checkpoint(
        tmp_path / model_type,
        cfg,
        {
            "model-00001-of-00001.safetensors": {
                "language_model.model.embed_tokens.weight": ([100, 60], "BF16", 12_000),
                "language_model.model.layers.1.engram_layer.lookup_table": (
                    [1000],
                    "I32",
                    4_000,
                ),
                "language_model.model.layers.1.engram_layer.value_proj.weight": (
                    [64, 64],
                    "BF16",
                    8_000,
                ),
                "language_model.model.layers.1.engram_layer.multi_head_embedding.embedding.weight": (
                    [1000, 175],
                    "U32",
                    700_000,
                ),
                "language_model.model.layers.1.engram_layer.multi_head_embedding.embedding.scales": (
                    [1000, 7],
                    "BF16",
                    14_000,
                ),
                "language_model.model.layers.1.engram_layer.multi_head_embedding.embedding.biases": (
                    [1000, 7],
                    "BF16",
                    14_000,
                ),
            }
        },
    )

    full_bytes, full_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=False)
    assert full_bytes == backbone_bytes + engram_bytes
    assert full_excl == 0

    offload_bytes, offload_excl = weight_bytes_from_checkpoint(ckpt, cfg, exclude_engram=True)
    assert offload_bytes == backbone_bytes
    assert offload_excl == engram_bytes


def test_non_engram_model_excludes_nothing():
    cfg = {"model_type": "llama", "num_hidden_layers": 2}
    assert engram_offload_family(cfg) is None
    assert not is_engram_offload_tensor("model.layers.0.ngram_embedding.weight", cfg)


# --------------------------------------------------------------------------- #
# KV cache & full projected VRAM estimation
# --------------------------------------------------------------------------- #
def test_kv_cache_scales_with_ctx_and_kv_bits():
    cfg = {
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "hidden_size": 512,
    }
    bf16_4k = kv_cache_bytes(cfg, 4096)
    bf16_8k = kv_cache_bytes(cfg, 8192)
    q4_8k = kv_cache_bytes(cfg, 8192, kv_bits=4)
    assert bf16_8k == 2 * bf16_4k
    assert q4_8k == pytest.approx(bf16_8k / 4)


def test_kv_cache_mla_and_hybrid_layers():
    mla_cfg = {
        "model_type": "hy_v4_flash",
        "text_config": {
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "hidden_size": 1024,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "sliding_window": 512,
            "layer_types": [
                "deepseek_sparse_attention",
                "sliding_attention",
                "sliding_attention",
                "deepseek_sparse_attention",
            ],
        },
    }
    kv = kv_cache_bytes(mla_cfg, 4096)
    per_tok = (512 + 64) * 2
    expected = (2 * 4096 + 2 * 512) * per_tok
    assert kv == expected


def test_estimate_mlx_vram_mib_omlx_excludes_engram_and_adds_mmap_overhead(tmp_path):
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
    backbone_bytes = 50 * 2**20  # 50 MiB
    engram_bytes = 200 * 2**20  # 200 MiB
    ckpt = _make_sharded_checkpoint(
        tmp_path / "q4",
        cfg,
        {
            "model-00001-of-00001.safetensors": {
                "language_model.model.embed_tokens.weight": ([1], "U8", backbone_bytes),
                "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": (
                    [1],
                    "U8",
                    engram_bytes,
                ),
            }
        },
    )
    kv = kv_cache_bytes(cfg, 4096)
    mib_full = estimate_mlx_vram_mib(ckpt, 4096, exclude_engram=False)
    mib_omlx = estimate_mlx_vram_mib(ckpt, 4096, exclude_engram=True)

    assert mib_full == pytest.approx(
        (backbone_bytes + engram_bytes + kv) * WORKING_SET_OVERHEAD / (2**20)
    )
    assert mib_omlx == pytest.approx(
        ((backbone_bytes + kv) * WORKING_SET_OVERHEAD + ENGRAM_MMAP_OVERHEAD_BYTES)
        / (2**20)
    )
    assert mib_omlx < mib_full


# --------------------------------------------------------------------------- #
# Manual VRAM override lookup & validation
# --------------------------------------------------------------------------- #
class _DummyProvider:
    def __init__(self, **attrs):
        for k, v in attrs.items():
            setattr(self, k, v)


def test_manual_vram_override_precedence_and_validation():
    p = _DummyProvider(
        model_overrides={"m1": {"vram_mib": 12345}},
        vram_overrides={"m1": 9999, "m2": 4096},
        vram_mib=2048,
    )
    assert manual_vram_override_mib(p, "m1") == 12345.0
    assert manual_vram_override_mib(p, "m2") == 4096.0
    assert manual_vram_override_mib(p, "m3") == 2048.0

    p_none = _DummyProvider()
    assert manual_vram_override_mib(p_none, "m1") is None

    with pytest.raises(ValueError):
        manual_vram_override_mib(_DummyProvider(vram_overrides={"m1": -5}), "m1")
    with pytest.raises(ValueError):
        manual_vram_override_mib(_DummyProvider(vram_overrides={"m1": True}), "m1")


# --------------------------------------------------------------------------- #
# uv tool binary resolution & model path resolution
# --------------------------------------------------------------------------- #
def test_resolve_uv_tool_binary_prefers_uv_tool_dir(tmp_path, monkeypatch):
    tool_bin = tmp_path / "uv_tools_bin"
    tool_bin.mkdir()
    exe = tool_bin / "mlx_lm.server"
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setenv("UV_TOOL_BIN_DIR", str(tool_bin))

    assert resolve_uv_tool_binary("mlx_lm.server") == str(exe)
    assert resolve_uv_tool_binary("/custom/bin/omlx") == "/custom/bin/omlx"


def test_resolve_model_path_local_and_search_dir(tmp_path):
    models_root = tmp_path / "models"
    m = models_root / "my-qwen4"
    m.mkdir(parents=True)
    (m / "config.json").write_text("{}")

    assert resolve_model_path(str(m)) == str(m.resolve())
    assert resolve_model_path("my-qwen4", extra_search_dirs=[str(models_root)]) == str(
        m.resolve()
    )
    with pytest.raises(FileNotFoundError):
        resolve_model_path("definitely-does-not-exist-xyz", cache_dir=tmp_path / "empty_hf")
