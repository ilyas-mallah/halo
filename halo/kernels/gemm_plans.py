"""The tuned GEMM plan table: what a shape may run as, what the shipped table promises, and the row's shape
inventory. A table is accepted only on the device and library versions it was measured on, so a rerun on another
GPU or another torch runs the stock cuBLAS heuristic."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch

from halo.kernels import cublaslt_gemm

logger = logging.getLogger(__name__)

SCHEMA = 1
# The env var torch reads for the cuBLASLt workspace it allocates per handle; cached at its first read.
WORKSPACE_ENV = "CUBLASLT_WORKSPACE_SIZE"
# The kill switch: 0 restores the stock cuBLAS heuristic at the next start, with or without a shipped table.
ENABLE_ENV = "HALO_SFT_GEMM_PLANS"
# The same switch for the FP8 table alone, so the two tables can be measured against each other.
FP8_ENABLE_ENV = "HALO_SFT_FP8_GEMM_PLANS"
# The row's card has 7 to 8.5 GiB free at its 24,576-token points, so a plan's workspace is a rounding error there.
MAX_WORKSPACE_BYTES = 64 * 1024 * 1024
# bf16 accumulation noise between two reduction orders of the same GEMM, as a fraction of the reference's scale.
NUMERIC_TOLERANCE = 2e-3
DEFAULT_TABLE = Path(__file__).with_name("gemm_plans_qwen3_4b_h200.json")
# The FP8 table is a second file with its own fingerprint, since an E4M3 product is another cuBLASLt problem: the
# operand type is part of what a tuned algorithm depends on. Its tolerance is a bf16 output's rounding step, which two
# accumulation orders of one FP8 product can differ by on the largest element.
FP8_DTYPE = "float8_e4m3fn"
DEFAULT_FP8_TABLE = Path(__file__).with_name("gemm_plans_fp8_qwen3_4b_h200.json")
FP8_NUMERIC_TOLERANCE = 8e-3

# cuBLAS counts a GEMM by the memory order of each operand: N reads the plane as given, T reads it transposed.
Op = str


@dataclass(frozen=True)
class DeviceFingerprint:
    """Everything a tuned algorithm depends on: the library that dispatched it, the card that ran it, and the
    workspace it was given."""

    torch_version: str
    cuda_version: str | None
    cublaslt_version: int
    device_name: str
    capability: tuple[int, int]
    sm_count: int
    dtype: str
    workspace_bytes: int

    def mismatches(self, other: DeviceFingerprint) -> list[str]:
        """The fields that differ, as ``field`` or ``field=this card's value``, empty when the pairing holds."""
        names = ("torch_version", "cuda_version", "cublaslt_version", "device_name", "capability", "sm_count", "dtype")
        return [f"{name}={getattr(other, name)!r}" for name in names if getattr(self, name) != getattr(other, name)]

    def to_json(self) -> dict[str, Any]:
        """The table's header form."""
        return {
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "cublaslt_version": self.cublaslt_version,
            "device_name": self.device_name,
            "capability": list(self.capability),
            "sm_count": self.sm_count,
            "dtype": self.dtype,
            "workspace_bytes": self.workspace_bytes,
        }

    @classmethod
    def from_json(cls, raw: Mapping[str, Any]) -> DeviceFingerprint:
        """Read a header, refusing a shape a later writer could have produced by hand."""
        capability = raw.get("capability")
        if not (isinstance(capability, list | tuple) and len(capability) == 2):
            raise ValueError(f"fingerprint.capability must be a two-element list, got {capability!r}")
        try:
            return cls(
                torch_version=str(raw["torch_version"]),
                cuda_version=None if raw.get("cuda_version") is None else str(raw["cuda_version"]),
                cublaslt_version=int(raw["cublaslt_version"]),
                device_name=str(raw["device_name"]),
                capability=(int(capability[0]), int(capability[1])),
                sm_count=int(raw["sm_count"]),
                dtype=str(raw["dtype"]),
                workspace_bytes=int(raw["workspace_bytes"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"fingerprint is not a tuned-table header: {exc}") from exc


@dataclass(frozen=True)
class PlanEntry:
    """One shape's chosen algorithm, with the measurement that justifies it."""

    key: str
    algo: tuple[int, ...]
    us: float
    stock_us: float
    max_rel_err: float
    calls_per_step: int = 0
    waves: float = 0.0

    @property
    def saving_us_per_step(self) -> float:
        return self.calls_per_step * (self.stock_us - self.us)

    def to_json(self) -> dict[str, Any]:
        """The table's entry form."""
        return {
            "algo": [f"0x{word:016x}" for word in self.algo],
            "us": self.us,
            "stock_us": self.stock_us,
            "max_rel_err": self.max_rel_err,
            "waves": self.waves,
        }

    @classmethod
    def from_json(cls, key: str, raw: Mapping[str, Any]) -> PlanEntry:
        """Read one entry, refusing anything the run path could not execute safely."""
        algo = raw.get("algo")
        if not (isinstance(algo, list) and len(algo) == cublaslt_gemm.ALGO_WORDS):
            raise ValueError(f"{key}: algo must hold {cublaslt_gemm.ALGO_WORDS} words, got {algo!r}")
        words = tuple(int(word, 16) if isinstance(word, str) else int(word) for word in algo)
        if all(word == 0 for word in words):
            raise ValueError(f"{key}: an all-zero algo is cuBLAS's own choice, never a table entry")
        if any(not 0 <= word < 2**64 for word in words):
            raise ValueError(f"{key}: an algo word is outside uint64")
        try:
            us, stock_us = float(raw["us"]), float(raw["stock_us"])
            max_rel_err = float(raw["max_rel_err"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        if us <= 0 or stock_us <= 0:
            raise ValueError(f"{key}: us and stock_us are measured times, both above zero")
        return PlanEntry(
            key=key,
            algo=words,
            us=us,
            stock_us=stock_us,
            max_rel_err=max_rel_err,
            waves=float(raw.get("waves", 0.0)),
        )


@dataclass
class PlanTable:
    """A table and the verdict on it: ``usable`` is the only thing the run path asks before routing a shape."""

    entries: dict[str, PlanEntry] = field(default_factory=dict)
    fingerprint: DeviceFingerprint | None = None
    usable: bool = False
    reason: str = "no table loaded"
    dropped: dict[str, str] = field(default_factory=dict)

    def select(self, key: str) -> PlanEntry | None:
        """The plan for ``key``, or None so the caller keeps the stock path."""
        return self.entries.get(key) if self.usable else None

    def saving_us_per_step(self) -> float:
        """What the shipped entries claim per step, summing the shapes' own call counts."""
        return sum(entry.saving_us_per_step for entry in self.entries.values())

    def summary(self) -> str:
        """One line for the log: the verdict, the entry count and the claimed saving."""
        if not self.usable:
            return f"GEMM plans off: {self.reason}"
        return (
            f"GEMM plans on: {len(self.entries)} shapes, {self.saving_us_per_step() / 1000.0:.2f} ms per step claimed"
            f" at the inventoried call counts, dropped {len(self.dropped)}"
        )


def plan_key(op_a: Op, op_b: Op, m: int, n: int, k: int) -> str:
    """The table's lookup key: both memory orders and the three extents, nothing else."""
    if op_a not in ("N", "T") or op_b not in ("N", "T"):
        raise ValueError(f"a GEMM operand is N or T, got {op_a!r} and {op_b!r}")
    if min(m, n, k) <= 0:
        raise ValueError(f"a GEMM needs three positive extents, got ({m}, {n}, {k})")
    return f"{op_a}{op_b}|{m}|{n}|{k}"


def operand_leading_dimensions(op_a: Op, op_b: Op, m: int, n: int, k: int) -> tuple[int, int, int]:
    """A, B and D are row major: A is ``[m, k]`` under N and ``[k, m]`` under T, B ``[k, n]`` under N and
    ``[n, k]`` under T, D always ``[m, n]``. Returns the three leading dimensions."""
    return (k if op_a == "N" else m, n if op_b == "N" else k, n)


def plans_enabled(environ: Mapping[str, str] | None = None, switch: str = ENABLE_ENV, default: bool = True) -> bool:
    """Whether the switch lets a table in: ``default`` when it is absent or blank, else off for ``0``, ``false``, ``no``
    and ``off`` and on for anything else."""
    raw = (os.environ if environ is None else environ).get(switch)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def workspace_env_value(workspace_bytes: int) -> str:
    """The cuBLASLt workspace string torch parses. ``parseCUDABlasLtWorkspaceSize`` reads
    ``CUBLASLT_WORKSPACE_SIZE`` with ``strtol`` and shifts the count left by ten, so the variable is KiB and its
    default is a 1 MiB workspace, not a 32 MiB one."""
    return str(max(0, int(workspace_bytes)) // 1024)


def workspace_env_bytes(raw: str | None) -> int | None:
    """The bytes a ``CUBLASLT_WORKSPACE_SIZE`` value asks for, or None when it is blank or not a count. A value
    that is not a number is worse than a wrong one: torch's parser throws at its first cuBLASLt handle, so the
    loader refuses such a setting instead of passing it through."""
    if raw is None or not raw.strip():
        return None
    digits = raw.strip()
    return int(digits) * 1024 if digits.isdigit() else None


def observed_fingerprint(workspace_bytes: int, dtype: str = "bfloat16") -> DeviceFingerprint | None:
    """The live device's fingerprint, or None when there is no CUDA device to read one from."""
    if not torch.cuda.is_available():
        return None
    capability = torch.cuda.get_device_capability(0)
    return DeviceFingerprint(
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cublaslt_version=cublaslt_gemm.version() or 0,
        device_name=torch.cuda.get_device_name(0),
        capability=(int(capability[0]), int(capability[1])),
        sm_count=torch.cuda.get_device_properties(0).multi_processor_count,
        dtype=dtype,
        workspace_bytes=workspace_bytes,
    )


def read_table_file(path: str | Path | None = None) -> dict[str, Any]:
    """The table's JSON body, before any judgement about this process's device."""
    resolved = DEFAULT_TABLE if path is None else Path(path)
    try:
        return json.loads(resolved.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring the GEMM plan table at %s: %s", resolved, exc)
        return {}


def _table_workspace(raw: Mapping[str, Any]) -> int:
    """The workspace a table was tuned with, or 0 when the header is unusable or asks for more than the row's
    memory headroom allows."""
    try:
        workspace = int(DeviceFingerprint.from_json(raw.get("fingerprint", {})).workspace_bytes)
    except ValueError:
        return 0
    return workspace if 0 < workspace <= MAX_WORKSPACE_BYTES else 0


def apply_workspace_env(
    path: str | Path | None = None,
    environ: dict[str, str] | None = None,
    observed: DeviceFingerprint | None = None,
) -> int:
    """Set the cuBLASLt workspace a matching table was tuned with, before the process's first GEMM, as the KiB count
    torch's parser expects. Returns the workspace in bytes, or 0 when nothing changed: an unmatched fingerprint, a
    table without one, the kill switch, or a launcher that asked for a different workspace all leave the run alone."""
    target = os.environ if environ is None else environ
    if not plans_enabled(target):
        return 0
    raw = read_table_file(path)
    if int(raw.get("schema", 0)) != SCHEMA:
        return 0
    workspace = _table_workspace(raw)
    if workspace == 0:
        return 0
    tuned = DeviceFingerprint.from_json(raw["fingerprint"])
    live = observed if observed is not None else observed_fingerprint(workspace, dtype=tuned.dtype)
    if live is None or tuned.mismatches(live):
        return 0
    applied = workspace_env_bytes(target.get(WORKSPACE_ENV))
    if applied is not None and applied != workspace:
        logger.warning(
            "%s=%s asks for %d bytes, not the %d bytes this table was tuned with, so its plans are refused.",
            WORKSPACE_ENV,
            target[WORKSPACE_ENV],
            applied,
            workspace,
        )
        return 0
    target[WORKSPACE_ENV] = workspace_env_value(workspace)
    return workspace


def load_plan_table(
    path: str | Path | None = None,
    *,
    observed: DeviceFingerprint | None = None,
    environ: Mapping[str, str] | None = None,
    calls: Mapping[str, int] | None = None,
    tolerance: float = NUMERIC_TOLERANCE,
    switch: str = ENABLE_ENV,
    bound_to_env: bool = True,
    default_on: bool = True,
) -> PlanTable:
    """Read a table and decide whether this process may run from it. Never raises: every refusal is a reason on an
    unusable table, which the run path treats as the stock cuBLAS heuristic. ``calls`` is the model's call count per
    shape in one step, the bf16 inventory unless the table is another one's. ``bound_to_env`` refuses a table whose
    workspace is not the one ``CUBLASLT_WORKSPACE_SIZE`` asks for, which a router that hands its plans a workspace of its
    own does not need. ``default_on`` is what an unset ``switch`` means."""
    if not plans_enabled(environ, switch, default_on):
        return PlanTable(reason=f"{switch} is off")
    raw = read_table_file(path)
    if not raw:
        return PlanTable(reason="no plan table")
    if int(raw.get("schema", 0)) != SCHEMA:
        return PlanTable(reason=f"table schema {raw.get('schema')!r} is not {SCHEMA}")
    if raw.get("tuned") is False:
        return PlanTable(reason="the shipped table is a placeholder, so no shape has a plan")
    try:
        tuned = DeviceFingerprint.from_json(raw.get("fingerprint", {}))
    except ValueError as exc:
        return PlanTable(reason=str(exc))
    live = observed if observed is not None else observed_fingerprint(tuned.workspace_bytes, dtype=tuned.dtype)
    if live is None:
        return PlanTable(reason="no CUDA device to match the table's fingerprint")
    if not 0 < tuned.workspace_bytes <= MAX_WORKSPACE_BYTES:
        return PlanTable(reason=f"a {tuned.workspace_bytes} byte workspace is outside the row's headroom")
    declared = workspace_env_bytes((os.environ if environ is None else environ).get(WORKSPACE_ENV))
    if bound_to_env and declared is not None and declared != tuned.workspace_bytes:
        return PlanTable(reason=f"{WORKSPACE_ENV} asks for {declared} bytes, not the tuned {tuned.workspace_bytes}")
    mismatched = tuned.mismatches(live)
    if mismatched:
        return PlanTable(reason="tuned on another device or library: " + ", ".join(mismatched), fingerprint=tuned)
    if not cublaslt_gemm.available():
        return PlanTable(reason="libcublasLt is not loadable in this process", fingerprint=tuned)

    table = PlanTable(fingerprint=tuned, usable=True, reason="")
    for key, body in sorted(dict(raw.get("entries", {})).items()):
        try:
            entry = PlanEntry.from_json(key, body)
        except (TypeError, ValueError) as exc:
            table.dropped[key] = str(exc)
            continue
        if entry.max_rel_err > tolerance:
            table.dropped[key] = f"max_rel_err {entry.max_rel_err:.2e} is over the {tolerance:.0e} tolerance"
            continue
        table.entries[key] = entry
    # The call counts live with the row's inventory, not in the table: a shape's count per step is a property of the
    # model, so a table stays readable when a projection is added and the log's saving is the run's, not the sweep's.
    counts = inventory() if calls is None else calls
    table.entries = {key: replace(entry, calls_per_step=counts.get(key, 0)) for key, entry in table.entries.items()}
    if table.dropped:
        logger.warning("Dropped %d GEMM plan entries: %s", len(table.dropped), table.dropped)
    return table


@dataclass(frozen=True)
class Projection:
    """One decoder projection's GEMM geometry: ``[tokens, in] x [out, in]^T``."""

    name: str
    out_features: int
    in_features: int
    per_layer: bool = True


QWEN3_4B_PROJECTIONS: tuple[Projection, ...] = (
    Projection("q_proj", 4096, 2560),
    Projection("k_proj", 1024, 2560),
    Projection("v_proj", 1024, 2560),
    Projection("o_proj", 2560, 4096),
    Projection("gate_proj", 9728, 2560),
    Projection("up_proj", 9728, 2560),
    Projection("down_proj", 2560, 9728),
)
# The head's own GEMMs run inside the fused chunked cross entropy, which calls cuBLAS itself, so the sweep prices
# them and the router never claims them.
QWEN3_4B_HEAD = Projection("lm_head", 151936, 2560, per_layer=False)
QWEN3_4B_LAYERS = 36
# The first and the last block stay in bf16 under the FP8 linears.
QWEN3_4B_FP8_LAYERS = QWEN3_4B_LAYERS - 2
# The scored points as the kit's batch search fits them, by tokens per step: the sweep's own row points, see
# /ideas-sft/batch-fit.md for the fit behind each max batch.
QWEN3_4B_TOKENS_PER_STEP: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 24576)


def inventory(
    tokens_per_step: Sequence[int] = QWEN3_4B_TOKENS_PER_STEP,
    *,
    layers: int = QWEN3_4B_LAYERS,
    projections: Sequence[Projection] = QWEN3_4B_PROJECTIONS,
    keys: Callable[[Projection, int], tuple[str, str, str]] | None = None,
) -> dict[str, int]:
    """Every distinct GEMM the router issues per step, keyed as the table keys it, with its call count in one
    step: the forward product, the input gradient and the weight gradient of each decoder projection."""
    keys_of = _projection_keys if keys is None else keys
    counts: dict[str, int] = {}
    for tokens in tokens_per_step:
        for projection in projections:
            calls = layers if projection.per_layer else 1
            for key in keys_of(projection, tokens):
                counts[key] = counts.get(key, 0) + calls
    return counts


def fp8_inventory(
    tokens_per_step: Sequence[int] = QWEN3_4B_TOKENS_PER_STEP,
    *,
    layers: int = QWEN3_4B_FP8_LAYERS,
    projections: Sequence[Projection] = QWEN3_4B_PROJECTIONS,
) -> dict[str, int]:
    """The same inventory for the FP8 products of the decoder's middle blocks, which all take one memory order."""
    return inventory(tokens_per_step, layers=layers, projections=projections, keys=_fp8_projection_keys)


def priced_only(
    tokens_per_step: Sequence[int] = QWEN3_4B_TOKENS_PER_STEP,
    *,
    projections: Sequence[Projection] = (QWEN3_4B_HEAD,),
) -> dict[str, int]:
    """Shapes the sweep times but the router cannot claim, so a reader sees the head's numbers without them
    entering the row's estimate."""
    keys: dict[str, int] = {}
    for tokens in tokens_per_step:
        for projection in projections:
            keys.update(dict.fromkeys(_projection_keys(projection, tokens), 0))
    return keys


def tokens_per_shape(
    tokens_per_step: Sequence[int] = QWEN3_4B_TOKENS_PER_STEP,
    *,
    projections: Sequence[Projection] = (*QWEN3_4B_PROJECTIONS, QWEN3_4B_HEAD),
    keys: Callable[[Projection, int], tuple[str, str, str]] | None = None,
) -> dict[str, int]:
    """The token count per step each inventoried shape belongs to. A weight gradient's M is the projection's output
    width, so the key alone does not say which point a saving there belongs to."""
    keys_of = _projection_keys if keys is None else keys
    found: dict[str, int] = {}
    for tokens in tokens_per_step:
        for projection in projections:
            for key in keys_of(projection, tokens):
                found.setdefault(key, tokens)
    return found


def fp8_tokens_per_shape(
    tokens_per_step: Sequence[int] = QWEN3_4B_TOKENS_PER_STEP,
    *,
    projections: Sequence[Projection] = QWEN3_4B_PROJECTIONS,
) -> dict[str, int]:
    """:func:`tokens_per_shape` for the FP8 inventory."""
    return tokens_per_shape(tokens_per_step, projections=projections, keys=_fp8_projection_keys)


def _projection_keys(projection: Projection, tokens: int) -> tuple[str, str, str]:
    """The forward, input-gradient and weight-gradient keys of one projection at ``tokens`` in one row."""
    out_features, in_features = projection.out_features, projection.in_features
    return (
        plan_key("N", "T", tokens, out_features, in_features),
        plan_key("N", "N", tokens, in_features, out_features),
        plan_key("T", "N", out_features, in_features, tokens),
    )


def _fp8_projection_keys(projection: Projection, tokens: int) -> tuple[str, str, str]:
    """The forward, input-gradient and weight-gradient keys of one projection's FP8 products. cuBLASLt takes a row major
    first operand and a column major second one, so every FP8 product is ``N T`` and the three differ in extents."""
    out_features, in_features = projection.out_features, projection.in_features
    return (
        plan_key("N", "T", tokens, out_features, in_features),
        plan_key("N", "T", tokens, in_features, out_features),
        plan_key("N", "T", out_features, in_features, tokens),
    )
