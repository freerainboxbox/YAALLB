"""Shared MLX VRAM estimation, engram offload filtering, and tool/model resolution.

Used by the ``mlx-lm``, ``mlx-vlm``, and ``omlx`` providers. Estimates run in
pure Python by reading only ``config.json`` and safetensors JSON headers (zero
weight I/O, zero Metal allocation), so they work across every dtype (including
``F8_E4M3``/``F8_E8M0``/``U32``) without importing ``mlx``.

Engram table disk offloading
----------------------------
Only ``omlx`` supports SSD offloading for large n-gram / Engram lookup tables
(``mlx-lm`` and ``mlx-vlm`` keep them resident). When ``exclude_engram=True``
(``omlx`` only), the estimator omits the disk-offloaded table tensors while
keeping all backbone weights and small Engram/PLE projections in the resident
total:

- **Qwen4 / Qwen4-Exp / Qwen3.8-Flash-Next** (``qwen4*``): tensors containing
  ``.ngram_embedding.`` (covers ``shard_<N>``, ``shards.<N>``, ``.<N>.``,
  unsharded ``weight``/``scales``/``biases``/``weight_scale``).
- **DeepSeek V4.1 Flash** (``deepseek_v41``): explicit
  ``omlx_deepseek_v41.engram_tables`` entries for converted oMLX checkpoints,
  or tensors containing ``.engram.embed.`` for original/MLX checkpoints.
- **Tencent Hy4 Flash** (``hy_v4_flash`` / ``hy_v4``): tensors containing
  ``.engram_layer.multi_head_embedding.`` (covers ``embedding.weight``,
  ``embedding.scales``, ``embedding.biases`` while preserving ``lookup_table``
  and small projections).
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path

import log

# Working-set overhead factor (activations, Metal buffers) beyond weights + KV.
WORKING_SET_OVERHEAD = 1.15

# Small mmap page-cache / reader overhead when Engram tables are SSD-offloaded
# (mirrors omlx's deepseek_v41 residency allowance of 32 MiB).
ENGRAM_MMAP_OVERHEAD_BYTES = 32 * 1024 * 1024

_LINEAR_LAYER_TYPES = frozenset(
    {"linear_attention", "gated_delta", "mamba", "ssm", "recurrent"}
)
_SLIDING_LAYER_TYPES = frozenset(
    {"sliding_attention", "sliding_window", "sliding_window_attention"}
)


def _norm_model_type(value: str | None) -> str:
    return str(value or "").strip().lower().replace("-", "_")


def _text_config(config: dict) -> dict:
    tc = config.get("text_config")
    return tc if isinstance(tc, dict) else config


def _config_model_types(config: dict) -> tuple[str, ...]:
    tc = config.get("text_config")
    raw = [config.get("model_type")]
    if isinstance(tc, dict):
        raw.append(tc.get("model_type"))
    return tuple(_norm_model_type(v) for v in raw if v)


# --------------------------------------------------------------------------- #
# Engram table detection (omlx disk offloading only)
# --------------------------------------------------------------------------- #
def engram_offload_family(config: dict) -> str | None:
    """Return the engram-offloadable architecture family, or None."""
    if isinstance(config.get("omlx_deepseek_v41"), dict):
        return "deepseek_v41"
    for mt in _config_model_types(config):
        if mt.startswith("qwen4"):
            return "qwen4"
        if mt == "deepseek_v41" or mt.startswith("deepseek_v41_"):
            return "deepseek_v41"
        if mt in ("hy_v4_flash", "hy_v4", "hy4_flash", "hy4") or mt.startswith(
            ("hy_v4_", "hy4_")
        ):
            return "hy_v4"
    return None


def _omlx_deepseek_v41_engram_keys(config: dict) -> set[str]:
    spec = config.get("omlx_deepseek_v41")
    if not isinstance(spec, dict):
        return set()
    tables = spec.get("engram_tables")
    if not isinstance(tables, dict):
        return set()
    keys: set[str] = set()
    for table in tables.values():
        if not isinstance(table, dict):
            continue
        for field in ("weight_key", "scale_key", "bias_key"):
            key = table.get(field)
            if isinstance(key, str) and key:
                keys.add(key)
    return keys


def is_engram_offload_tensor(tensor_key: str, config: dict) -> bool:
    """Return True if ``tensor_key`` belongs to a disk-offloaded engram table."""
    family = engram_offload_family(config)
    if family == "qwen4":
        return ".ngram_embedding." in tensor_key
    if family == "deepseek_v41":
        if tensor_key in _omlx_deepseek_v41_engram_keys(config):
            return True
        return ".engram.embed." in tensor_key
    if family == "hy_v4":
        return ".engram_layer.multi_head_embedding." in tensor_key
    return False


# --------------------------------------------------------------------------- #
# Pure-Python safetensors header inspection (no weight payload I/O)
# --------------------------------------------------------------------------- #
def _safetensors_header(path: Path) -> dict:
    """Read only the JSON header of a ``.safetensors`` file."""
    size = path.stat().st_size
    with path.open("rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise RuntimeError(f"truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len > size - 8:
            raise RuntimeError(f"invalid safetensors header length in {path}")
        return json.loads(f.read(header_len))


def _tensor_nbytes(entry: dict, path: Path, key: str) -> int:
    offsets = entry.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise RuntimeError(f"missing data_offsets for tensor {key!r} in {path}")
    start, end = int(offsets[0]), int(offsets[1])
    if start < 0 or end < start:
        raise RuntimeError(f"invalid data_offsets for tensor {key!r} in {path}")
    return end - start


def weight_bytes_from_checkpoint(
    model_path: str | Path,
    config: dict,
    *,
    exclude_engram: bool = False,
) -> tuple[int, int]:
    """Sum stored tensor bytes from safetensors headers in ``model_path``.

    Returns ``(resident_bytes, excluded_engram_bytes)``. When
    ``exclude_engram`` is True (``omlx`` only), engram lookup table tensors
    for Qwen4/Qwen4-Exp, DeepSeek V4.1 Flash, and Tencent Hy4 Flash are
    excluded from ``resident_bytes`` and reported in ``excluded_engram_bytes``.
    """
    root = Path(model_path)
    headers_cache: dict[Path, dict] = {}

    def get_header(file_path: Path) -> dict:
        resolved = file_path.resolve()
        if resolved not in headers_cache:
            headers_cache[resolved] = _safetensors_header(resolved)
        return headers_cache[resolved]

    index_path = root / "model.safetensors.index.json"
    tensor_locations: dict[str, Path] = {}
    if index_path.is_file():
        with index_path.open() as f:
            weight_map = json.load(f).get("weight_map") or {}
        for key, shard_name in weight_map.items():
            tensor_locations[key] = root / shard_name
    else:
        shards = sorted(root.glob("*.safetensors"))
        if not shards:
            raise RuntimeError(f"no safetensors shards found in {root}")
        for shard in shards:
            header = get_header(shard)
            for key in header:
                if key != "__metadata__":
                    tensor_locations[key] = shard

    # Converted oMLX DeepSeek V4.1 checkpoints can place Engram tables in
    # separate ``engram/*.safetensors`` files referenced from
    # ``config["omlx_deepseek_v41"]["engram_tables"]`` rather than the main
    # ``model.safetensors.index.json``.
    spec = config.get("omlx_deepseek_v41")
    extra_engram_tensors: dict[str, Path] = {}
    if isinstance(spec, dict):
        tables = spec.get("engram_tables") or {}
        if isinstance(tables, dict):
            for table in tables.values():
                if not isinstance(table, dict):
                    continue
                weight_file = table.get("weight_file")
                weight_key = table.get("weight_key")
                if weight_file and weight_key and weight_key not in tensor_locations:
                    extra_engram_tensors[weight_key] = root / weight_file
                scale_file = table.get("scale_file") or weight_file
                for field in ("scale_key", "bias_key"):
                    key = table.get(field)
                    if scale_file and key and key not in tensor_locations:
                        extra_engram_tensors[key] = root / scale_file

    resident = 0
    excluded = 0

    for key, shard_path in tensor_locations.items():
        header = get_header(shard_path)
        nbytes = _tensor_nbytes(header[key], shard_path, key)
        if exclude_engram and is_engram_offload_tensor(key, config):
            excluded += nbytes
        else:
            resident += nbytes

    for key, shard_path in extra_engram_tensors.items():
        if not shard_path.is_file():
            continue
        header = get_header(shard_path)
        if key not in header:
            continue
        nbytes = _tensor_nbytes(header[key], shard_path, key)
        if exclude_engram:
            excluded += nbytes
        else:
            resident += nbytes

    return resident, excluded


# --------------------------------------------------------------------------- #
# Analytical KV cache estimation
# --------------------------------------------------------------------------- #
def kv_cache_bytes(
    config: dict,
    ctx_length: int,
    *,
    kv_bits: float | None = None,
) -> int:
    """Analytical KV cache + hybrid recurrent state bytes at ``ctx_length``.

    Handles standard GQA/MHA, quantized KV (``kv_bits``), MLA architectures
    (``kv_lora_rank`` + ``qk_rope_head_dim``, e.g. DeepSeek V4.1 and Hy4
    Flash), sliding-window layers, and hybrid linear/GDN layers (Qwen3.5 /
    Qwen4 / Qwen3.8-Flash-Next).
    """
    tc = _text_config(config)
    layers = tc.get("num_hidden_layers") or tc.get("n_layers")
    if not layers:
        return 0

    bytes_per_el: float = (
        float(kv_bits) / 8.0
        if kv_bits is not None
        else float(tc.get("kv_bytes_per_element", 2))
    )

    hidden = tc.get("hidden_size") or tc.get("dim") or 0
    attn_heads = tc.get("num_attention_heads") or tc.get("n_heads") or 1
    kv_lora_rank = tc.get("kv_lora_rank")

    if kv_lora_rank:
        rope_dim = tc.get("qk_rope_head_dim", tc.get("rope_head_dim", 0)) or 0
        per_tok_attn = (kv_lora_rank + rope_dim) * bytes_per_el
        kv_heads = tc.get("num_key_value_heads") or attn_heads
        head_dim = tc.get("head_dim") or (hidden // max(attn_heads, 1))
    else:
        kv_heads = tc.get("num_key_value_heads") or attn_heads
        head_dim = tc.get("head_dim") or (hidden // max(attn_heads, 1))
        per_tok_attn = kv_heads * head_dim * 2 * bytes_per_el

    layer_types = tc.get("layer_types")
    sliding_window = tc.get("sliding_window") or ctx_length
    if layer_types:
        full_layers = 0
        sliding_layers = 0
        linear_layers = 0
        for kind in layer_types:
            norm = _norm_model_type(kind)
            if norm in _LINEAR_LAYER_TYPES:
                linear_layers += 1
            elif norm in _SLIDING_LAYER_TYPES:
                sliding_layers += 1
            else:
                full_layers += 1
        kv = full_layers * ctx_length * per_tok_attn
        kv += sliding_layers * min(ctx_length, sliding_window) * per_tok_attn
        if linear_layers:
            lin_k = tc.get("linear_num_key_heads", kv_heads) * tc.get(
                "linear_key_head_dim", head_dim
            )
            lin_v = tc.get("linear_num_value_heads", lin_k) * tc.get(
                "linear_value_head_dim", head_dim
            )
            kv += linear_layers * (lin_k + lin_v) * bytes_per_el
    else:
        kv = layers * ctx_length * per_tok_attn

    gdn = tc.get("gdn_recurrent_bytes", config.get("gdn_recurrent_bytes", 0))
    captured = tc.get("captured_hidden_bytes", config.get("captured_hidden_bytes", 0))
    rollback = tc.get("rollback_tape_bytes", config.get("rollback_tape_bytes", 0))
    return int(round(kv + gdn + captured + rollback))


def estimate_mlx_vram_mib(
    model_path: str | Path,
    ctx_length: int,
    *,
    kv_bits: float | None = None,
    draft_path: str | Path | None = None,
    exclude_engram: bool = False,
    overhead: float = WORKING_SET_OVERHEAD,
) -> float:
    """Programmatic VRAM projection in MiB for an MLX checkpoint directory."""
    root = Path(model_path)
    config_path = root / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found in {root}")
    with config_path.open() as f:
        config = json.load(f)

    resident_weights, excluded_engram = weight_bytes_from_checkpoint(
        root, config, exclude_engram=exclude_engram
    )
    if exclude_engram and excluded_engram > 0:
        log.info(
            f"omlx engram SSD offload ({engram_offload_family(config)}): "
            f"excluding {excluded_engram / (2**20):.1f} MiB from VRAM estimate "
            f"for {root.name}"
        )

    draft_weights = 0
    if draft_path is not None and Path(draft_path).resolve() != root.resolve():
        draft_root = Path(draft_path)
        draft_cfg_path = draft_root / "config.json"
        draft_cfg = json.loads(draft_cfg_path.read_text()) if draft_cfg_path.is_file() else {}
        draft_weights, _ = weight_bytes_from_checkpoint(
            draft_root, draft_cfg, exclude_engram=False
        )

    kv = kv_cache_bytes(config, ctx_length, kv_bits=kv_bits)
    total_bytes = (resident_weights + draft_weights + kv) * overhead
    if exclude_engram and excluded_engram > 0:
        total_bytes += ENGRAM_MMAP_OVERHEAD_BYTES
    return total_bytes / (2**20)


# --------------------------------------------------------------------------- #
# Manual VRAM overrides by model ID
# --------------------------------------------------------------------------- #
def _validate_vram_mib(value, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source} must be a non-negative number, got {value!r}")
    if value < 0:
        raise ValueError(f"{source} must be non-negative, got {value!r}")
    return float(value)


def manual_vram_override_mib(provider, model_id: str) -> float | None:
    """Return a manual VRAM override in MiB for ``model_id``, or None.

    Lookup order:
      1. ``provider.model_overrides[model_id]["vram_mib"]``
      2. ``provider.vram_overrides[model_id]``
      3. ``provider.vram_mib``
    """
    model_overrides = getattr(provider, "model_overrides", None)
    if isinstance(model_overrides, dict):
        entry = model_overrides.get(model_id)
        if isinstance(entry, dict) and "vram_mib" in entry and entry["vram_mib"] is not None:
            return _validate_vram_mib(
                entry["vram_mib"], f"model_overrides[{model_id!r}].vram_mib"
            )

    vram_overrides = getattr(provider, "vram_overrides", None)
    if isinstance(vram_overrides, dict) and model_id in vram_overrides:
        val = vram_overrides[model_id]
        if val is not None:
            return _validate_vram_mib(val, f"vram_overrides[{model_id!r}]")

    direct = getattr(provider, "vram_mib", None)
    if direct is not None:
        return _validate_vram_mib(direct, "vram_mib")
    return None


# --------------------------------------------------------------------------- #
# uv tool binary resolution & local/HF-cache model path resolution
# --------------------------------------------------------------------------- #
def resolve_uv_tool_binary(binary: str) -> str:
    """Resolve a console script installed via ``uv tool install``.

    Absolute paths are returned verbatim. Bare names check ``UV_TOOL_BIN_DIR``
    and ``~/.local/bin`` before falling back to ``PATH`` so an older version in
    YAALLB's own ``.venv/bin`` does not shadow the user's ``uv tool`` install.
    """
    if os.path.isabs(binary):
        return binary

    candidates: list[str] = []
    uv_bin_dir = os.environ.get("UV_TOOL_BIN_DIR")
    if uv_bin_dir:
        candidates.append(os.path.join(os.path.expanduser(uv_bin_dir), binary))
    candidates.append(os.path.join(os.path.expanduser("~/.local/bin"), binary))

    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    found = shutil.which(binary)
    if found:
        return found
    return binary


def _find_in_hf_cache(repo_id: str, cache_dir=None) -> str | None:
    from huggingface_hub import scan_cache_dir

    try:
        info = scan_cache_dir(cache_dir=cache_dir)
    except Exception:
        return None
    for repo in info.repos:
        if repo.repo_id != repo_id:
            continue
        for rev in repo.revisions:
            snapshot = rev.snapshot_path
            if (snapshot / "config.json").exists():
                return str(snapshot)
    return None


def resolve_model_path(
    model_ref: str,
    *,
    extra_search_dirs: list[str] | None = None,
    cache_dir=None,
) -> str:
    """Resolve ``model_ref`` to a real local model directory.

    Searches:
      1. Direct local path (with ``~`` expansion)
      2. Subdirectories under ``extra_search_dirs`` (e.g. ``omlx`` ``model_dir``)
      3. Local HuggingFace Hub cache snapshot
    """
    expanded = os.path.expanduser(model_ref)
    if os.path.isdir(expanded):
        return os.path.abspath(expanded)

    if extra_search_dirs:
        for base in extra_search_dirs:
            if not base:
                continue
            candidate = os.path.join(os.path.expanduser(base), model_ref)
            if os.path.isdir(candidate):
                return os.path.abspath(candidate)

    cached = _find_in_hf_cache(model_ref, cache_dir=cache_dir)
    if cached is not None:
        return cached

    raise FileNotFoundError(
        f"model '{model_ref}' not found locally or in the HF Hub cache"
    )
