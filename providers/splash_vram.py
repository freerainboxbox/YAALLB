"""Splash GPU (Metal) + ANE (Apple Neural Engine) memory residency estimator.

Computes unified memory residency for models served by ``splash serve`` without
loading tensor payloads or initializing Metal. Supports both GGUF (single and
split multi-part files, parsed in pure Python) and MLX safetensors checkpoints.

Memory model (derived from Splash's ``MemoryPlan.cpp``, ``StreamedMemoryPlan.cpp``,
``AneFfn.cpp``, and ``docs/internals.md``):

- **GPU / Metal residency**:
  - Target weights (with ``--weights auto`` shrinking 16-bit projections/experts/
    heads to Q8_0 at ``34/64`` stored bytes).
  - PLE n-gram table streaming (``--ple-memory auto`` streams from SSD through a
    small RAM row cache; ``off`` keeps the full table resident; a byte size sets
    the exact cache size).
  - MoE routed expert streaming (``--expert-memory SIZE`` streams routed experts
    through a fixed RAM store; ``off`` / ``auto`` keeps all routed experts
    resident unless bounded by ``--max-memory``).
  - Vision projector (``mmproj*.gguf`` for GGUF targets unless ``--language-only``).
  - DFlash2 draft model (BF16 checkpoints quantize to 4-bit affine at load,
    about 1/3 stored bytes).
  - Paged KV cache (``int8`` or ``bf16``) + 89 bytes/token lookup index + 15
    speculative scratch tokens, plus optional ``--sparse-kv-memory``.
  - GDN recurrent lane states (``fp32`` or ``bf16``) across
    ``--max-concurrent-requests`` lanes plus one SSD-cache staging buffer.
  - Fixed engine reserves (256 MiB pipeline + 512 MiB runtime overhead) and
    shared prefill/decode arenas.
  - ANE FFN Metal/IOSurface split (``AneFfn::plannedBytes``) for dense FFN
    targets (e.g. ``Qwen3.8-27B``) when ``--disable-ane`` is not set.
- **ANE service residency (outside Metal, still in unified RAM)**:
  - Compiled ANE program intermediate buffers held by macOS ``aned`` for dense
    FFN targets when ``--disable-ane`` is not set. Because these live outside
    Metal, ``--max-memory`` caps Metal allocations but does not cap ``aned``.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import BinaryIO

from providers.mlx_vram import weight_bytes_from_checkpoint

MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

# Splash engine constants (from Splash Model.hpp / AneFfn.hpp / serve_options.py)
PIPELINE_RESERVE_BYTES = 256 * MiB
RUNTIME_OVERHEAD_RESERVE_BYTES = 512 * MiB
LOOKUP_INDEX_TOKEN_BYTES = 89
SPECULATIVE_SCRATCH_TOKENS = 15
DEFAULT_CONCURRENT_REQUESTS = 4
DEFAULT_DRAFT_4BIT_BYTES = 260 * MiB
PAGE_ALIGN_BYTES = 16384
ANE_CHANNEL_UNIT = 512
ANE_MAX_ROWS = 2048

# Splash 1.7.8 family capability table and default DFlash2 draft repos.
@dataclass(frozen=True)
class SplashFamilySpec:
    name: str
    dense_ffn: bool
    experts: bool
    recurrent_state: bool
    ple_table: bool
    sparse_kv: bool
    vision: bool
    native_ctx: int
    max_ctx: int
    default_draft: str | None


SPLASH_FAMILIES: dict[str, SplashFamilySpec] = {
    "Qwen3.8-27B": SplashFamilySpec(
        name="Qwen3.8-27B",
        dense_ffn=True,
        experts=False,
        recurrent_state=True,
        ple_table=False,
        sparse_kv=False,
        vision=True,
        native_ctx=262144,
        max_ctx=1010000,
        default_draft="incoai/Qwen3.8-27B-DFlash2",
    ),
    "Qwen3.6-35B-A3B": SplashFamilySpec(
        name="Qwen3.6-35B-A3B",
        dense_ffn=False,
        experts=True,
        recurrent_state=True,
        ple_table=False,
        sparse_kv=False,
        vision=True,
        native_ctx=262144,
        max_ctx=1010000,
        default_draft="incoai/Qwen3.6-35B-A3B-DFlash2",
    ),
    "Qwen3.5-122B-A10B": SplashFamilySpec(
        name="Qwen3.5-122B-A10B",
        dense_ffn=False,
        experts=True,
        recurrent_state=True,
        ple_table=False,
        sparse_kv=False,
        vision=True,
        native_ctx=262144,
        max_ctx=1010000,
        default_draft="incoai/Ornith-1.5-122B-DFlash2",
    ),
    "Qwen3.8-Flash-Next": SplashFamilySpec(
        name="Qwen3.8-Flash-Next",
        dense_ffn=False,
        experts=True,
        recurrent_state=True,
        ple_table=True,
        sparse_kv=True,
        vision=True,
        native_ctx=262144,
        max_ctx=1010000,
        default_draft="incoai/Qwen3.8-Flash-Next-DFlash2",
    ),
    "Qwen4-35B-A3B": SplashFamilySpec(
        name="Qwen4-35B-A3B",
        dense_ffn=False,
        experts=True,
        recurrent_state=True,
        ple_table=True,
        sparse_kv=True,
        vision=True,
        native_ctx=1048576,
        max_ctx=1048576,
        default_draft="RadixArk/Qwen4-35B-A3B-Dflash2",
    ),
    "Flint": SplashFamilySpec(
        name="Flint",
        dense_ffn=False,
        experts=True,
        recurrent_state=False,
        ple_table=False,
        sparse_kv=False,
        vision=False,
        native_ctx=262144,
        max_ctx=262144,
        default_draft="incoai/Flint-DFlash2",
    ),
    "Inkling-2-Mini": SplashFamilySpec(
        name="Inkling-2-Mini",
        dense_ffn=False,
        experts=True,
        recurrent_state=False,
        ple_table=False,
        sparse_kv=False,
        vision=True,
        native_ctx=1010000,
        max_ctx=1010000,
        default_draft="incoai/Inkling-2-Mini-DFlash2",
    ),
}

DEFAULT_DRAFTS: dict[str, str] = {
    name: spec.default_draft
    for name, spec in SPLASH_FAMILIES.items()
    if spec.default_draft is not None
}

# --------------------------------------------------------------------------- #
# CLI value parsers (mirroring splash server/serve_options.py)
# --------------------------------------------------------------------------- #
_SIZE_UNITS = {
    unit + suffix: 1024**power
    for power, unit in enumerate(("K", "M", "G", "T"), 1)
    for suffix in ("", "B", "IB")
}
_SIZE_NUMBER = re.compile(r"\d+(\.\d+)?")
_CONTEXT_UNITS = {"K": 1024, "M": 1_000_000}


def split_splash_model_id(model_ref: str) -> tuple[str, str | None]:
    """Split ``OWNER/REPO[:VARIANT]`` into ``(repo_id, variant)``."""
    repo_id, sep, variant = model_ref.partition(":")
    if not sep:
        return repo_id, None
    return repo_id, variant or None


def parse_splash_size(value: str | int | float | None) -> int | None:
    """Parse a Splash byte size like ``'28G'``, ``'2.5G'``, ``'512M'``, ``'0'``, or ``'auto'``.

    Returns ``None`` for ``None`` or ``'auto'``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid Splash size: {value!r}")
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(f"invalid Splash size: {value!r}")
        return int(value)

    text = str(value).strip().upper()
    if not text or text == "AUTO":
        return None
    if text == "0":
        return 0

    multiplier = 1
    for suffix in sorted(_SIZE_UNITS, key=len, reverse=True):
        if text.endswith(suffix):
            text, multiplier = text[: -len(suffix)], _SIZE_UNITS[suffix]
            break
    match = _SIZE_NUMBER.fullmatch(text)
    if not match or (multiplier == 1 and match.group(1)):
        raise ValueError(f"invalid Splash size: {value!r}")
    return int(Decimal(text) * multiplier)


def parse_splash_context(value: str | int | None) -> int | None:
    """Parse a Splash ``--max-context`` value like ``'128K'``, ``'1M'``, or ``'auto'``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid Splash context length: {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"invalid Splash context length: {value!r}")
        return value

    text = str(value).strip().upper()
    if not text or text == "AUTO":
        return None
    multiplier = 1
    if text[-1:] in _CONTEXT_UNITS:
        multiplier = _CONTEXT_UNITS[text[-1]]
        text = text[:-1]
    tokens = int(text) * multiplier
    if tokens <= 0:
        raise ValueError(f"invalid Splash context length: {value!r}")
    return tokens


def resolve_splash_binary(binary: str = "splash") -> str:
    """Resolve the ``splash`` binary across Homebrew, local bin, and PATH."""
    if os.path.isabs(binary):
        return binary

    candidates = [
        os.path.join("/opt/homebrew/bin", binary),
        os.path.join("/usr/local/bin", binary),
        os.path.join(os.path.expanduser("~/.local/bin"), binary),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate

    found = shutil.which(binary)
    return found if found else binary


# --------------------------------------------------------------------------- #
# Pure-Python GGUF v2/v3 header parser (zero tensor payload I/O)
# --------------------------------------------------------------------------- #
# GGML tensor type ID -> (block_elements, block_bytes)
_GGML_TYPE_BLOCK: dict[int, tuple[int, int]] = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    2: (32, 18),    # Q4_0
    3: (32, 20),    # Q4_1
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    9: (32, 36),    # Q8_1
    10: (256, 84),  # Q2_K
    11: (256, 110), # Q3_K
    12: (256, 144), # Q4_K
    13: (256, 176), # Q5_K
    14: (256, 210), # Q6_K
    15: (256, 292), # Q8_K
    16: (256, 66),  # IQ2_XXS
    17: (256, 74),  # IQ2_XS
    18: (256, 98),  # IQ3_XXS
    19: (256, 50),  # IQ1_S
    20: (32, 18),   # IQ4_NL
    21: (256, 110), # IQ3_S
    22: (256, 82),  # IQ2_S
    23: (256, 136), # IQ4_XS
    24: (1, 1),     # I8
    25: (1, 2),     # I16
    26: (1, 4),     # I32
    27: (1, 8),     # I64
    28: (1, 8),     # F64
    29: (256, 56),  # IQ1_M
    30: (1, 2),     # BF16
    34: (256, 54),  # TQ1_0
    35: (256, 66),  # TQ2_0
    39: (32, 17),   # MXFP4
}
_GGML_16BIT_TYPES = frozenset({1, 30})  # F16, BF16

_GGUF_SCALAR_FMT: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


@dataclass(frozen=True)
class GgufTensorInfo:
    name: str
    dims: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int


@dataclass(frozen=True)
class GgufHeader:
    version: int
    metadata: dict[str, object]
    tensors: tuple[GgufTensorInfo, ...]
    data_offset: int
    file_size: int


def _read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise RuntimeError("truncated GGUF header")
    return buf


def _read_gguf_str(f: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(f, 8))[0]
    return _read_exact(f, length).decode("utf-8", errors="replace")


def _skip_gguf_str(f: BinaryIO) -> None:
    length = struct.unpack("<Q", _read_exact(f, 8))[0]
    f.seek(length, os.SEEK_CUR)


def _read_gguf_value(f: BinaryIO, vtype: int, *, skip: bool = False):
    if vtype == 8:  # STRING
        if skip:
            _skip_gguf_str(f)
            return None
        return _read_gguf_str(f)
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _GGUF_SCALAR_FMT:
            fmt, size = _GGUF_SCALAR_FMT[elem_type]
            if skip:
                f.seek(size * count, os.SEEK_CUR)
                return None
            raw = _read_exact(f, size * count)
            return [v[0] for v in struct.iter_unpack(fmt, raw)]
        if elem_type == 8:
            if skip:
                for _ in range(count):
                    _skip_gguf_str(f)
                return None
            return [_read_gguf_str(f) for _ in range(count)]
        out = []
        for _ in range(count):
            val = _read_gguf_value(f, elem_type, skip=skip)
            if not skip:
                out.append(val)
        return None if skip else out
    if vtype in _GGUF_SCALAR_FMT:
        fmt, size = _GGUF_SCALAR_FMT[vtype]
        if skip:
            f.seek(size, os.SEEK_CUR)
            return None
        return struct.unpack(fmt, _read_exact(f, size))[0]
    raise RuntimeError(f"unsupported GGUF metadata value type: {vtype}")


def _ggml_tensor_nbytes(dims: tuple[int, ...], ggml_type: int) -> int | None:
    spec = _GGML_TYPE_BLOCK.get(ggml_type)
    if spec is None:
        return None
    block_elems, block_bytes = spec
    total_elems = math.prod(dims) if dims else 0
    if total_elems == 0:
        return 0
    blocks = (total_elems + block_elems - 1) // block_elems
    return blocks * block_bytes


def parse_gguf_header(path: str | Path) -> GgufHeader:
    """Read metadata and tensor descriptors from a GGUF v2/v3 file header."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    with file_path.open("rb") as f:
        magic = _read_exact(f, 4)
        if magic != b"GGUF":
            raise RuntimeError(f"{file_path} is not a GGUF file")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
        if version not in (2, 3):
            raise RuntimeError(f"unsupported GGUF version {version} in {file_path}")

        metadata: dict[str, object] = {}
        for _ in range(kv_count):
            key = _read_gguf_str(f)
            vtype = struct.unpack("<I", _read_exact(f, 4))[0]
            # Skip large tokenizer vocab/merges arrays to keep parsing instant.
            skip_val = key.startswith("tokenizer.")
            val = _read_gguf_value(f, vtype, skip=skip_val)
            if not skip_val:
                metadata[key] = val

        raw_tensors: list[tuple[str, tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            name = _read_gguf_str(f)
            n_dims = struct.unpack("<I", _read_exact(f, 4))[0]
            dims = struct.unpack(f"<{n_dims}Q", _read_exact(f, 8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", _read_exact(f, 12))
            raw_tensors.append((name, dims, ggml_type, offset))

        alignment = int(metadata.get("general.alignment", 32) or 32)
        pos = f.tell()
        data_offset = ((pos + alignment - 1) // alignment) * alignment

    # Fallback spans from sorted offsets in case a file uses an unknown quant id.
    sorted_offsets = sorted({t[3] for t in raw_tensors})
    next_offset: dict[int, int] = {}
    data_size = max(0, file_size - data_offset)
    for i, off in enumerate(sorted_offsets):
        next_offset[off] = sorted_offsets[i + 1] if i + 1 < len(sorted_offsets) else data_size

    tensors: list[GgufTensorInfo] = []
    for name, dims, ggml_type, offset in raw_tensors:
        nbytes = _ggml_tensor_nbytes(dims, ggml_type)
        if nbytes is None:
            nbytes = max(0, next_offset.get(offset, data_size) - offset)
        tensors.append(GgufTensorInfo(name, dims, ggml_type, offset, nbytes))

    return GgufHeader(
        version=version,
        metadata=metadata,
        tensors=tuple(tensors),
        data_offset=data_offset,
        file_size=file_size,
    )


# --------------------------------------------------------------------------- #
# Artifact resolution (Hub cache & --model-dir)
# --------------------------------------------------------------------------- #
_MMPROJ_PREFERENCE = ("BF16", "F32", "F16", "Q8_0")
_SPLIT_GGUF_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _select_mmproj(candidates: list[Path]) -> Path | None:
    if not candidates:
        return None
    for token in _MMPROJ_PREFERENCE:
        for path in sorted(candidates):
            if token in path.name.upper():
                return path
    return sorted(candidates)[0]


def _find_hf_snapshot(repo_id: str, cache_dir=None) -> Path | None:
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir(cache_dir=cache_dir)
        for repo in info.repos:
            if repo.repo_id != repo_id:
                continue
            revs = sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True)
            for rev in revs:
                if rev.snapshot_path.is_dir():
                    return rev.snapshot_path
    except Exception:
        pass

    hub_root = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
    )
    repo_dir = hub_root / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if repo_dir.is_dir():
        snaps = sorted(
            (p for p in repo_dir.iterdir() if p.is_dir()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if snaps:
            return snaps[0]
    return None


@dataclass(frozen=True)
class SplashArtifacts:
    format: str  # "gguf" or "mlx"
    root: Path
    gguf_parts: tuple[Path, ...] = ()
    mmproj_path: Path | None = None


def _collect_gguf_parts_from_file(gguf_file: Path) -> tuple[Path, ...]:
    match = _SPLIT_GGUF_RE.match(gguf_file.name)
    if not match:
        return (gguf_file,)
    prefix, _, total_str = match.groups()
    total = int(total_str)
    parts = [
        gguf_file.parent / f"{prefix}-{idx:05d}-of-{total_str}.gguf"
        for idx in range(1, total + 1)
    ]
    found = tuple(p for p in parts if p.is_file())
    return found if found else (gguf_file,)


def _collect_gguf_from_dir(root: Path, variant: str | None = None) -> tuple[tuple[Path, ...], Path | None]:
    mmproj_candidates: list[Path] = []
    if variant:
        variant_dir = root / variant
        if variant_dir.is_dir():
            parts = sorted(
                p for p in variant_dir.glob("*.gguf") if not p.name.lower().startswith("mmproj")
            )
            mmproj_candidates.extend(
                p for p in variant_dir.glob("*.gguf") if p.name.lower().startswith("mmproj")
            )
            mmproj_candidates.extend(
                p for p in root.glob("*.gguf") if p.name.lower().startswith("mmproj")
            )
            if parts:
                return tuple(parts), _select_mmproj(mmproj_candidates)

        all_ggufs = sorted(root.rglob("*.gguf"))
        mmproj_candidates.extend(p for p in all_ggufs if p.name.lower().startswith("mmproj"))
        v_low = variant.lower()
        parts = [
            p
            for p in all_ggufs
            if not p.name.lower().startswith("mmproj") and v_low in p.name.lower()
        ]
        if parts:
            return tuple(parts), _select_mmproj(mmproj_candidates)

    top_ggufs = sorted(root.glob("*.gguf"))
    parts = [p for p in top_ggufs if not p.name.lower().startswith("mmproj")]
    mmproj_candidates.extend(p for p in top_ggufs if p.name.lower().startswith("mmproj"))
    return tuple(parts), _select_mmproj(mmproj_candidates)


def resolve_splash_artifacts(
    model_ref: str,
    *,
    model_dir: str | Path | None = None,
    mmproj: str | Path | None = None,
    cache_dir=None,
) -> SplashArtifacts:
    """Resolve Splash target model files from ``--model-dir`` or the local HF cache."""
    explicit_mmproj = Path(mmproj).expanduser().resolve() if mmproj else None
    _, variant = split_splash_model_id(model_ref)

    if model_dir is not None:
        local = Path(model_dir).expanduser()
        if local.is_file() and local.suffix.lower() == ".gguf":
            parts = _collect_gguf_parts_from_file(local)
            auto_mmproj = _select_mmproj(
                [p for p in local.parent.glob("*.gguf") if p.name.lower().startswith("mmproj")]
            )
            return SplashArtifacts(
                format="gguf",
                root=local.parent,
                gguf_parts=parts,
                mmproj_path=explicit_mmproj or auto_mmproj,
            )
        if local.is_dir():
            if (local / "config.json").is_file() and list(local.glob("*.safetensors")):
                return SplashArtifacts(format="mlx", root=local)
            parts, auto_mmproj = _collect_gguf_from_dir(local, variant=variant)
            if parts:
                return SplashArtifacts(
                    format="gguf",
                    root=local,
                    gguf_parts=parts,
                    mmproj_path=explicit_mmproj or auto_mmproj,
                )
        raise FileNotFoundError(f"Splash model directory or GGUF not found: {model_dir}")

    repo_id, variant = split_splash_model_id(model_ref)
    snapshot = _find_hf_snapshot(repo_id, cache_dir=cache_dir)
    if snapshot is None:
        raise FileNotFoundError(
            f"Splash model '{model_ref}' not found in local Hugging Face cache"
        )

    if variant is not None:
        parts, auto_mmproj = _collect_gguf_from_dir(snapshot, variant=variant)
        if not parts:
            raise FileNotFoundError(
                f"GGUF variant '{variant}' not found in cached snapshot {snapshot}"
            )
        return SplashArtifacts(
            format="gguf",
            root=snapshot,
            gguf_parts=parts,
            mmproj_path=explicit_mmproj or auto_mmproj,
        )

    if (snapshot / "config.json").is_file() and list(snapshot.glob("*.safetensors")):
        return SplashArtifacts(format="mlx", root=snapshot)

    parts, auto_mmproj = _collect_gguf_from_dir(snapshot)
    if parts:
        return SplashArtifacts(
            format="gguf",
            root=snapshot,
            gguf_parts=parts,
            mmproj_path=explicit_mmproj or auto_mmproj,
        )

    raise FileNotFoundError(f"no GGUF or MLX model files found in {snapshot}")


def _draft_4bit_bytes(
    draft_ref: str | None,
    family: SplashFamilySpec,
    *,
    cache_dir=None,
) -> int:
    """Estimate DFlash2 draft residency in Metal (quantized to 4-bit affine at load)."""
    ref = draft_ref or family.default_draft
    if not ref:
        return 0

    draft_dir: Path | None = None
    expanded = Path(ref).expanduser()
    if expanded.is_dir():
        draft_dir = expanded
    else:
        draft_dir = _find_hf_snapshot(ref, cache_dir=cache_dir)

    if draft_dir is None:
        return DEFAULT_DRAFT_4BIT_BYTES

    cfg_path = draft_dir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    try:
        raw_bytes, _ = weight_bytes_from_checkpoint(draft_dir, cfg, exclude_engram=False)
    except Exception:
        return DEFAULT_DRAFT_4BIT_BYTES

    # Already quantized MLX drafts stay near stored size; BF16/F16 drafts quantize to 4-bit (~1/3).
    if isinstance(cfg.get("quantization"), dict) or isinstance(cfg.get("quantization_config"), dict):
        return raw_bytes
    return int(round(raw_bytes / 3.0))


# --------------------------------------------------------------------------- #
# Architecture extraction & family identification
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _ModelDims:
    family: SplashFamilySpec
    decoder_layers: int
    full_attn_layers: int
    linear_layers: int
    hidden_size: int
    intermediate_size: int
    kv_heads: int
    head_dim: int
    lin_v_heads: int
    lin_k_head_dim: int
    lin_v_head_dim: int
    lin_k_dim: int
    lin_v_dim: int
    conv_kernel: int
    ple_row_bytes: int


def _identify_family(
    *,
    arch: str,
    model_name: str,
    model_ref: str,
    decoder_layers: int,
    hidden_size: int,
    expert_count: int,
    has_ple: bool,
    has_recurrent: bool,
    context_length: int,
) -> SplashFamilySpec:
    hint = f"{model_ref} {model_name}".lower()
    arch_low = arch.lower()

    if "qwen4" in hint or (arch_low.startswith("qwen4") and context_length >= 500_000):
        return SPLASH_FAMILIES["Qwen4-35B-A3B"]
    if "flash-next" in hint or "flash_next" in hint or (has_ple and context_length < 500_000):
        return SPLASH_FAMILIES["Qwen3.8-Flash-Next"]
    if "122b" in hint or (expert_count > 0 and hidden_size >= 3072 and has_recurrent):
        return SPLASH_FAMILIES["Qwen3.5-122B-A10B"]
    if "inkling" in hint or "gemma" in arch_low:
        return SPLASH_FAMILIES["Inkling-2-Mini"]
    if "flint" in hint or "glm" in arch_low:
        return SPLASH_FAMILIES["Flint"]
    if expert_count == 0 and has_recurrent:
        return SPLASH_FAMILIES["Qwen3.8-27B"]
    if expert_count > 0 and has_recurrent:
        return SPLASH_FAMILIES["Qwen3.6-35B-A3B"]

    # Generic fallback for unknown or synthetic models
    return SplashFamilySpec(
        name=model_name or arch or "custom",
        dense_ffn=(expert_count == 0),
        experts=(expert_count > 0),
        recurrent_state=has_recurrent,
        ple_table=has_ple,
        sparse_kv=has_ple,
        vision=True,
        native_ctx=context_length or 262144,
        max_ctx=context_length or 262144,
        default_draft=None,
    )


def _dims_from_gguf(
    headers: list[GgufHeader],
    model_ref: str,
) -> tuple[_ModelDims, int, int, int, int]:
    """Extract dims and weight categories from GGUF headers.

    Returns ``(dims, non_streamed_bytes, routed_expert_bytes, ple_table_bytes,
    q8_auto_savings_bytes)``.
    """
    meta: dict[str, object] = {}
    for h in headers:
        meta.update(h.metadata)

    arch = str(meta.get("general.architecture", ""))
    model_name = str(meta.get("general.name", ""))

    def mget(suffix: str, default: int = 0) -> int:
        val = meta.get(f"{arch}.{suffix}")
        if val is None:
            return default
        return int(val)

    raw_blocks = mget("block_count", 0)
    full_interval = mget("full_attention_interval", 4)
    # GGUF exports of Qwen4 / Qwen3.5 may include 1 extra MTP block in block_count.
    if full_interval > 1 and raw_blocks > 1 and raw_blocks % full_interval == 1:
        decoder_layers = raw_blocks - 1
    else:
        decoder_layers = raw_blocks

    hidden = mget("embedding_length", 2048)
    intermediate = mget("feed_forward_length", 0)
    attn_heads = mget("attention.head_count", 16)
    kv_heads = mget("attention.head_count_kv", attn_heads)
    key_len = mget("attention.key_length", 0)
    val_len = mget("attention.value_length", 0)
    head_dim = max(key_len, val_len) or (hidden // max(attn_heads, 1))
    expert_count = mget("expert_count", 0)
    context_length = mget("context_length", 262144)

    ssm_state = mget("ssm.state_size", 0)
    ssm_groups = mget("ssm.group_count", 0)
    ssm_v_heads = mget("ssm.time_step_rank", 0)
    ssm_inner = mget("ssm.inner_size", 0)
    conv_kernel = mget("ssm.conv_kernel", 4)
    has_recurrent = ssm_state > 0 and ssm_v_heads > 0

    if has_recurrent and full_interval > 1:
        full_attn_layers = decoder_layers // full_interval
        linear_layers = decoder_layers - full_attn_layers
    else:
        full_attn_layers = decoder_layers
        linear_layers = 0

    lin_k_head_dim = ssm_state
    lin_v_head_dim = (ssm_inner // ssm_v_heads) if ssm_v_heads else ssm_state
    lin_k_dim = ssm_groups * lin_k_head_dim
    lin_v_dim = ssm_inner

    ple_table_bytes = 0
    ple_rows = 0
    routed_expert_bytes = 0
    non_streamed_bytes = 0
    q8_auto_savings = 0

    for h in headers:
        for t in h.tensors:
            if t.name == "per_layer_token_embd.weight" or ".ngram_embedding." in t.name:
                ple_table_bytes += t.nbytes
                if len(t.dims) >= 2:
                    ple_rows = max(ple_rows, t.dims[1])
                continue
            if "_exps." in t.name:
                routed_expert_bytes += t.nbytes
                if t.ggml_type in _GGML_16BIT_TYPES and len(t.dims) >= 2:
                    q8_auto_savings += int(round(t.nbytes * (1.0 - 34.0 / 64.0)))
                continue
            non_streamed_bytes += t.nbytes
            if t.ggml_type in _GGML_16BIT_TYPES and len(t.dims) >= 2 and not t.name.endswith("_norm.weight"):
                q8_auto_savings += int(round(t.nbytes * (1.0 - 34.0 / 64.0)))

    has_ple = ple_table_bytes > 0 or mget("embedding_length_per_layer_input", 0) > 0
    ple_row_bytes = int(round(ple_table_bytes / ple_rows)) if ple_rows > 0 else 72

    family = _identify_family(
        arch=arch,
        model_name=model_name,
        model_ref=model_ref,
        decoder_layers=decoder_layers,
        hidden_size=hidden,
        expert_count=expert_count,
        has_ple=has_ple,
        has_recurrent=has_recurrent,
        context_length=context_length,
    )

    dims = _ModelDims(
        family=family,
        decoder_layers=decoder_layers,
        full_attn_layers=full_attn_layers,
        linear_layers=linear_layers,
        hidden_size=hidden,
        intermediate_size=intermediate,
        kv_heads=kv_heads,
        head_dim=head_dim,
        lin_v_heads=ssm_v_heads,
        lin_k_head_dim=lin_k_head_dim,
        lin_v_head_dim=lin_v_head_dim,
        lin_k_dim=lin_k_dim,
        lin_v_dim=lin_v_dim,
        conv_kernel=conv_kernel,
        ple_row_bytes=ple_row_bytes,
    )
    return dims, non_streamed_bytes, routed_expert_bytes, ple_table_bytes, q8_auto_savings


def _dims_from_mlx(
    root: Path,
    model_ref: str,
) -> tuple[_ModelDims, int, int, int, int]:
    """Extract dims and weight categories from an MLX checkpoint directory."""
    from providers.mlx_vram import _safetensors_header, _tensor_nbytes

    cfg = json.loads((root / "config.json").read_text())
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg

    arch = str(tc.get("model_type") or cfg.get("model_type") or "")
    decoder_layers = int(tc.get("num_hidden_layers") or tc.get("n_layers") or 0)
    hidden = int(tc.get("hidden_size") or tc.get("dim") or 2048)
    intermediate = int(tc.get("intermediate_size") or 0)
    attn_heads = int(tc.get("num_attention_heads") or tc.get("n_heads") or 16)
    kv_heads = int(tc.get("num_key_value_heads") or attn_heads)
    head_dim = int(tc.get("head_dim") or (hidden // max(attn_heads, 1)))
    expert_count = int(tc.get("num_experts") or tc.get("num_local_experts") or 0)
    context_length = int(tc.get("max_position_embeddings") or 262144)

    layer_types = tc.get("layer_types") or []
    if layer_types:
        linear_layers = sum(
            1 for lt in layer_types if str(lt).lower() in ("linear_attention", "gated_delta", "ssm")
        )
        full_attn_layers = decoder_layers - linear_layers
    else:
        full_interval = int(tc.get("full_attention_interval") or 0)
        if full_interval > 1 and tc.get("linear_num_value_heads"):
            full_attn_layers = decoder_layers // full_interval
            linear_layers = decoder_layers - full_attn_layers
        else:
            full_attn_layers = decoder_layers
            linear_layers = 0

    has_recurrent = linear_layers > 0
    lin_v_heads = int(tc.get("linear_num_value_heads") or 0)
    lin_k_heads = int(tc.get("linear_num_key_heads") or 0)
    lin_k_head_dim = int(tc.get("linear_key_head_dim") or 128)
    lin_v_head_dim = int(tc.get("linear_value_head_dim") or 128)
    lin_k_dim = lin_k_heads * lin_k_head_dim
    lin_v_dim = lin_v_heads * lin_v_head_dim
    conv_kernel = int(tc.get("linear_conv_kernel_dim") or 4)

    index_path = root / "model.safetensors.index.json"
    headers_cache: dict[Path, dict] = {}

    def get_header(p: Path) -> dict:
        rp = p.resolve()
        if rp not in headers_cache:
            headers_cache[rp] = _safetensors_header(rp)
        return headers_cache[rp]

    tensor_locs: dict[str, Path] = {}
    if index_path.is_file():
        wmap = json.loads(index_path.read_text()).get("weight_map") or {}
        for k, shard in wmap.items():
            tensor_locs[k] = root / shard
    else:
        for shard in sorted(root.glob("*.safetensors")):
            hdr = get_header(shard)
            for k in hdr:
                if k != "__metadata__":
                    tensor_locs[k] = shard

    ple_table_bytes = 0
    routed_expert_bytes = 0
    non_streamed_bytes = 0
    q8_auto_savings = 0

    for key, shard in tensor_locs.items():
        entry = get_header(shard)[key]
        nbytes = _tensor_nbytes(entry, shard, key)
        dtype = str(entry.get("dtype") or "").upper()
        shape = entry.get("shape") or []
        is_16bit_proj = dtype in ("BF16", "F16") and len(shape) >= 2 and "norm" not in key

        if ".ngram_embedding." in key:
            ple_table_bytes += nbytes
        elif ".switch_mlp." in key or ".experts." in key:
            routed_expert_bytes += nbytes
            if is_16bit_proj:
                q8_auto_savings += int(round(nbytes * (1.0 - 34.0 / 64.0)))
        else:
            non_streamed_bytes += nbytes
            if is_16bit_proj:
                q8_auto_savings += int(round(nbytes * (1.0 - 34.0 / 64.0)))

    has_ple = ple_table_bytes > 0 or bool(tc.get("per_layer_embedding_dim"))
    family = _identify_family(
        arch=arch,
        model_name=root.name,
        model_ref=model_ref,
        decoder_layers=decoder_layers,
        hidden_size=hidden,
        expert_count=expert_count,
        has_ple=has_ple,
        has_recurrent=has_recurrent,
        context_length=context_length,
    )
    dims = _ModelDims(
        family=family,
        decoder_layers=decoder_layers,
        full_attn_layers=full_attn_layers,
        linear_layers=linear_layers,
        hidden_size=hidden,
        intermediate_size=intermediate,
        kv_heads=kv_heads,
        head_dim=head_dim,
        lin_v_heads=lin_v_heads,
        lin_k_head_dim=lin_k_head_dim,
        lin_v_head_dim=lin_v_head_dim,
        lin_k_dim=lin_k_dim,
        lin_v_dim=lin_v_dim,
        conv_kernel=conv_kernel,
        ple_row_bytes=72,
    )
    return dims, non_streamed_bytes, routed_expert_bytes, ple_table_bytes, q8_auto_savings


# --------------------------------------------------------------------------- #
# ANE memory calculation (AneFfn::plannedBytes + aned service intermediates)
# --------------------------------------------------------------------------- #
def _align_up(size: int, alignment: int = PAGE_ALIGN_BYTES) -> int:
    return ((size + alignment - 1) // alignment) * alignment


def _ane_memory_bytes(dims: _ModelDims, *, disable_ane: bool) -> tuple[int, int]:
    """Return ``(ane_metal_bytes, ane_service_bytes)`` for Splash's ANE FFN split.

    Splash only enables the ANE prefill FFN split on dense FFN targets (e.g.
    ``Qwen3.8-27B``) when ``--disable-ane`` is False. MoE targets always return
    ``(0, 0)``.
    """
    if disable_ane or not dims.family.dense_ffn:
        return 0, 0
    if dims.intermediate_size < 2 * ANE_CHANNEL_UNIT or dims.hidden_size <= 0 or dims.decoder_layers <= 0:
        return 0, 0

    # Worst-case channel share Splash plans for: all 512-channel units except one.
    ane_units = (dims.intermediate_size // ANE_CHANNEL_UNIT) - 1
    ane_ch = ane_units * ANE_CHANNEL_UNIT
    hidden = dims.hidden_size

    # Part A: Metal buffers + IOSurfaces owned by Splash (AneFfn::plannedBytes).
    row_scale_single = dims.decoder_layers * (2 * ane_ch + hidden) * 2
    row_scale_bytes = 2 * _align_up(row_scale_single)

    buffers = (
        _align_up(ANE_CHANNEL_UNIT * 4)
        + _align_up(ANE_MAX_ROWS * hidden * 2)
        + _align_up(4)
    )
    activation_surfaces = (
        _align_up(hidden * ANE_MAX_ROWS * 1)
        + _align_up(ANE_MAX_ROWS * 2)
        + _align_up((hidden + 1) * ANE_MAX_ROWS * 2)
    )
    one_weight_set = (
        _align_up(2 * ane_ch * hidden * 1)
        + _align_up(hidden * ane_ch * 1)
        + _align_up(2 * ane_ch * 2)
        + _align_up(hidden * 2)
    )
    ane_metal_bytes = row_scale_bytes + buffers + activation_surfaces + 2 * one_weight_set

    # Part B: Compiled-program intermediate buffers held by macOS aned outside Metal.
    # Calibrated to Splash docs/internals.md (~0.69 GB at max share for Qwen3.8-27B).
    ane_service_bytes = ANE_MAX_ROWS * ane_ch * 20

    return ane_metal_bytes, ane_service_bytes


# --------------------------------------------------------------------------- #
# Full GPU + ANE memory residency breakdown
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SplashMemoryBreakdown:
    family: str
    target_weights_bytes: int
    streamed_table_bytes: int
    streamed_experts_bytes: int
    vision_weights_bytes: int
    draft_weights_bytes: int
    kv_cache_bytes: int
    sparse_kv_bytes: int
    lane_state_bytes: int
    state_staging_bytes: int
    runtime_overhead_bytes: int
    ane_metal_bytes: int
    ane_service_bytes: int
    gpu_unbounded_bytes: int
    effective_gpu_bytes: int
    total_bytes: int

    @property
    def ane_total_bytes(self) -> int:
        return self.ane_metal_bytes + self.ane_service_bytes

    @property
    def total_mib(self) -> float:
        return self.total_bytes / MiB


def estimate_splash_vram_breakdown(
    model_ref: str,
    ctx_length: int | None,
    *,
    model_dir: str | Path | None = None,
    mmproj: str | Path | None = None,
    draft_model: str | None = None,
    options: dict | None = None,
    cache_dir=None,
) -> SplashMemoryBreakdown:
    """Estimate Splash's unified memory residency (GPU Metal + ANE) in bytes."""
    opts = options or {}
    artifacts = resolve_splash_artifacts(
        model_ref,
        model_dir=model_dir or opts.get("model_dir"),
        mmproj=mmproj or opts.get("mmproj"),
        cache_dir=cache_dir,
    )

    if artifacts.format == "gguf":
        headers = [parse_gguf_header(p) for p in artifacts.gguf_parts]
        dims, non_streamed, routed_experts, ple_table, q8_savings = _dims_from_gguf(
            headers, model_ref
        )
    else:
        dims, non_streamed, routed_experts, ple_table, q8_savings = _dims_from_mlx(
            artifacts.root, model_ref
        )

    weights_mode = str(opts.get("weights", "original")).strip().lower()
    if weights_mode == "auto":
        non_streamed = max(0, non_streamed - q8_savings)

    # PLE table residency (--ple-memory: auto | off | SIZE)
    ple_setting = opts.get("ple_memory")
    streamed_table_bytes = 0
    resident_ple_bytes = ple_table
    if ple_table > 0 and dims.family.ple_table:
        ple_text = str(ple_setting).strip().lower() if ple_setting is not None else "auto"
        if ple_text == "off":
            resident_ple_bytes = ple_table
            streamed_table_bytes = 0
        elif ple_text == "auto":
            # Auto row cache: ~2M rows + hash index (~237 MiB for IQ4_NL at 72 B/row).
            auto_cache = int(dims.ple_row_bytes * 2_097_152) + 93 * MiB
            if auto_cache < ple_table:
                resident_ple_bytes = 0
                streamed_table_bytes = auto_cache
        else:
            parsed_ple = parse_splash_size(ple_setting)
            if parsed_ple is not None and parsed_ple < ple_table:
                resident_ple_bytes = 0
                streamed_table_bytes = parsed_ple

    # MoE routed expert residency (--expert-memory: auto | off | SIZE)
    expert_setting = opts.get("expert_memory")
    streamed_experts_bytes = 0
    resident_experts_bytes = routed_experts
    if routed_experts > 0 and dims.family.experts and expert_setting is not None:
        exp_text = str(expert_setting).strip().lower()
        if exp_text not in ("auto", "off"):
            parsed_exp = parse_splash_size(expert_setting)
            if parsed_exp is not None and parsed_exp < routed_experts:
                resident_experts_bytes = 0
                streamed_experts_bytes = parsed_exp

    target_weights_bytes = non_streamed + resident_experts_bytes + resident_ple_bytes

    # Vision projector residency
    language_only = bool(opts.get("language_only", False))
    if language_only or not dims.family.vision or artifacts.mmproj_path is None:
        vision_weights_bytes = 0
    else:
        vision_weights_bytes = artifacts.mmproj_path.stat().st_size

    # DFlash2 draft model residency
    draft_ref = draft_model or opts.get("draft_model")
    draft_weights_bytes = _draft_4bit_bytes(draft_ref, dims.family, cache_dir=cache_dir)

    # Effective context length
    effective_ctx = ctx_length if ctx_length is not None else dims.family.native_ctx
    effective_ctx = min(effective_ctx, dims.family.max_ctx)

    # KV cache + lookup index
    kv_format = str(opts.get("kv_format", "int8")).strip().lower()
    values_per_tok = dims.full_attn_layers * 2 * dims.kv_heads * dims.head_dim
    if kv_format == "bf16":
        kv_per_tok = values_per_tok * 2
    else:
        kv_per_tok = values_per_tok + values_per_tok // 64
    kv_cache_bytes = (kv_per_tok + LOOKUP_INDEX_TOKEN_BYTES) * (
        effective_ctx + SPECULATIVE_SCRATCH_TOKENS
    )

    sparse_kv_bytes = 0
    if dims.family.sparse_kv and opts.get("sparse_kv_memory") is not None:
        parsed_skv = parse_splash_size(opts.get("sparse_kv_memory"))
        if parsed_skv is not None:
            sparse_kv_bytes = parsed_skv

    # Recurrent GDN lane states + SSD staging buffer
    lanes = int(opts.get("max_concurrent_requests") or DEFAULT_CONCURRENT_REQUESTS)
    state_format = str(opts.get("state_format", "fp32")).strip().lower()
    state_el_bytes = 2 if state_format == "bf16" else 4
    if dims.family.recurrent_state and dims.linear_layers > 0:
        per_layer_state = (
            dims.lin_v_heads * dims.lin_k_head_dim * dims.lin_v_head_dim * state_el_bytes
        )
        per_layer_conv = max(0, dims.conv_kernel - 1) * (2 * dims.lin_k_dim + dims.lin_v_dim) * 2
        per_lane_bytes = dims.linear_layers * (per_layer_state + per_layer_conv)
        lane_state_bytes = per_lane_bytes * lanes
        max_cache_disk = parse_splash_size(opts.get("max_cache_disk"))
        ssd_enabled = max_cache_disk != 0
        state_staging_bytes = per_lane_bytes if ssd_enabled else 0
    else:
        lane_state_bytes = 0
        state_staging_bytes = 0

    # Fixed engine reserves + shared prefill/decode arenas
    shared_arenas = max(512 * MiB, dims.hidden_size * 2048 * 48 + lanes * 64 * MiB)
    runtime_overhead_bytes = (
        PIPELINE_RESERVE_BYTES + RUNTIME_OVERHEAD_RESERVE_BYTES + shared_arenas
    )

    # ANE FFN residency (Metal split + outside-Metal aned intermediates)
    disable_ane = bool(opts.get("disable_ane", False))
    ane_metal_bytes, ane_service_bytes = _ane_memory_bytes(dims, disable_ane=disable_ane)

    gpu_unbounded_bytes = (
        target_weights_bytes
        + streamed_table_bytes
        + streamed_experts_bytes
        + vision_weights_bytes
        + draft_weights_bytes
        + kv_cache_bytes
        + sparse_kv_bytes
        + lane_state_bytes
        + state_staging_bytes
        + runtime_overhead_bytes
        + ane_metal_bytes
    )

    max_memory_bytes = parse_splash_size(opts.get("max_memory"))
    if max_memory_bytes is not None:
        effective_gpu_bytes = min(gpu_unbounded_bytes, max_memory_bytes)
    else:
        effective_gpu_bytes = gpu_unbounded_bytes

    total_bytes = effective_gpu_bytes + ane_service_bytes

    return SplashMemoryBreakdown(
        family=dims.family.name,
        target_weights_bytes=target_weights_bytes,
        streamed_table_bytes=streamed_table_bytes,
        streamed_experts_bytes=streamed_experts_bytes,
        vision_weights_bytes=vision_weights_bytes,
        draft_weights_bytes=draft_weights_bytes,
        kv_cache_bytes=kv_cache_bytes,
        sparse_kv_bytes=sparse_kv_bytes,
        lane_state_bytes=lane_state_bytes,
        state_staging_bytes=state_staging_bytes,
        runtime_overhead_bytes=runtime_overhead_bytes,
        ane_metal_bytes=ane_metal_bytes,
        ane_service_bytes=ane_service_bytes,
        gpu_unbounded_bytes=gpu_unbounded_bytes,
        effective_gpu_bytes=effective_gpu_bytes,
        total_bytes=total_bytes,
    )


def estimate_splash_vram_mib(
    model_ref: str,
    ctx_length: int | None,
    *,
    model_dir: str | Path | None = None,
    mmproj: str | Path | None = None,
    draft_model: str | None = None,
    options: dict | None = None,
    cache_dir=None,
) -> float:
    """Return total GPU + ANE memory residency in MiB for a Splash model."""
    return estimate_splash_vram_breakdown(
        model_ref,
        ctx_length,
        model_dir=model_dir,
        mmproj=mmproj,
        draft_model=draft_model,
        options=options,
        cache_dir=cache_dir,
    ).total_mib
