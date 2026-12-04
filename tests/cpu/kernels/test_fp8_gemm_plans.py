#!/usr/bin/env python
"""The FP8 half of the GEMM plan table: the descriptor an E4M3 product needs, which scale goes to which cuBLASLt slot,
the algorithm configuration the binding may override, the FP8 inventory, and the router that hands the table's
algorithm to ``fp8_linear``'s scaled matmul and takes the stock path everywhere else."""

import ctypes
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from halo.kernels import cublaslt_gemm, gemm_plans
from halo.kernels.lowp import fp8_gemm_plans, fp8_linear
from tests.common.repo import load_script_module

sweep = load_script_module("scripts/benchmarks/gemm_plans/sweep.py", "halo_test_fp8_gemm_plan_sweep", register=True)
probe = load_script_module(
    "scripts/benchmarks/gemm_plans/fp8_probe.py", "halo_test_fp8_gemm_plan_probe", register=True
)

_INCLUDE = (
    Path(sys.prefix)
    / "lib"
    / f"python{sys.version_info.major}.{sys.version_info.minor}"
    / "site-packages"
    / "nvidia"
    / "cu13"
    / "include"
)
_KEY = "NT|16384|4096|2560"


def _header(name: str) -> str:
    path = _INCLUDE / name
    if not path.is_file():
        pytest.skip(f"{path} is not on this host, so the header text cannot pin the constants")
    return path.read_text(encoding="utf-8", errors="replace")


def _call(**overrides) -> cublaslt_gemm.GemmCall:
    fields = {
        "op_a": "N",
        "op_b": "T",
        "m": 64,
        "n": 32,
        "k": 16,
        "a": 1,
        "b": 2,
        "d": 3,
        "stream": 0,
        "dtype": "float8_e4m3fn",
        "out_dtype": "bfloat16",
        "scale_a": 11,
        "scale_b": 22,
    }
    fields.update(overrides)
    return cublaslt_gemm.GemmCall(**fields)


def _fingerprint(**overrides) -> gemm_plans.DeviceFingerprint:
    base = gemm_plans.DeviceFingerprint(
        torch_version="2.11.0+cu130",
        cuda_version="13.0",
        cublaslt_version=130000,
        device_name="NVIDIA H200",
        capability=(9, 0),
        sm_count=132,
        dtype=gemm_plans.FP8_DTYPE,
        workspace_bytes=33554432,
    )
    return replace(base, **overrides)


def _entry(**overrides) -> dict:
    body = {"algo": [f"0x{i:016x}" for i in range(1, 9)], "us": 100.0, "stock_us": 120.0, "max_rel_err": 1e-4}
    body.update(overrides)
    return body


def _write_table(tmp_path, entries, fingerprint=None) -> Path:
    path = tmp_path / "fp8-table.json"
    body = {
        "schema": gemm_plans.SCHEMA,
        "tuned": True,
        "fingerprint": (fingerprint or _fingerprint()).to_json(),
        "entries": entries,
    }
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _load(path, **kwargs) -> gemm_plans.PlanTable:
    return gemm_plans.load_plan_table(
        path,
        observed=kwargs.pop("observed", _fingerprint()),
        environ=kwargs.pop("environ", {}),
        calls=gemm_plans.fp8_inventory(),
        tolerance=gemm_plans.FP8_NUMERIC_TOLERANCE,
        switch=gemm_plans.FP8_ENABLE_ENV,
        default_on=True,
        **kwargs,
    )


@pytest.fixture(autouse=True)
def _library_present(monkeypatch):
    monkeypatch.setattr(cublaslt_gemm, "available", lambda: True)
    yield
    fp8_gemm_plans.configure(None)


def test_every_fp8_enum_the_binding_passes_is_the_number_the_headers_spell():
    binding = _header("cublasLt.h")
    types = _header("library_types.h")
    assert re.search(rf"\bCUDA_R_8F_E4M3\s*=\s*{cublaslt_gemm._DATATYPE['float8_e4m3fn']}\b", types)
    for name, value in (
        ("CUBLASLT_MATMUL_DESC_A_SCALE_POINTER", cublaslt_gemm._DESC_A_SCALE_POINTER),
        ("CUBLASLT_MATMUL_DESC_B_SCALE_POINTER", cublaslt_gemm._DESC_B_SCALE_POINTER),
        ("CUBLASLT_MATMUL_DESC_FAST_ACCUM", cublaslt_gemm._DESC_FAST_ACCUM),
        ("CUBLASLT_MATMUL_DESC_A_SCALE_MODE", cublaslt_gemm._DESC_A_SCALE_MODE),
        ("CUBLASLT_MATMUL_DESC_B_SCALE_MODE", cublaslt_gemm._DESC_B_SCALE_MODE),
        ("CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F", cublaslt_gemm._SCALE_MODE_SCALAR_32F),
        ("CUBLASLT_ALGO_CAP_SPLITK_SUPPORT", cublaslt_gemm._CAP_SPLITK_SUPPORT),
        ("CUBLASLT_ALGO_CAP_TILE_IDS", cublaslt_gemm._CAP_TILE_IDS),
        ("CUBLASLT_ALGO_CAP_STAGES_IDS", cublaslt_gemm._CAP_STAGES_IDS),
    ):
        assert re.search(rf"\b{name}\s*=\s*{value}\b", binding), f"{name} is not {value} in cublasLt.h"


def test_every_algorithm_setting_has_the_number_and_the_width_the_header_documents():
    """The header documents each attribute's C type in the comment above it, and a wrong width is refused by the
    library as an invalid size, which the run path would read as an unusable plan."""
    binding = _header("cublasLt.h")
    widths = {ctypes.c_int32: "int32_t", ctypes.c_uint32: "uint32_t", ctypes.c_uint16: "uint16_t"}
    header_names = {
        "id": "ID",
        "tile": "TILE_ID",
        "splitk": "SPLITK_NUM",
        "reduction": "REDUCTION_SCHEME",
        "swizzle": "CTA_SWIZZLING",
        "custom": "CUSTOM_OPTION",
        "stages": "STAGES_ID",
        "inner_shape": "INNER_SHAPE_ID",
        "cluster": "CLUSTER_SHAPE_ID",
    }
    assert set(header_names) == set(cublaslt_gemm._ALGO_CONFIG), "every setting the binding knows is pinned here"
    for name, (attr, ctype) in cublaslt_gemm._ALGO_CONFIG.items():
        header_name = header_names[name]
        match = re.search(rf"\bCUBLASLT_ALGO_CONFIG_{header_name}\s*=\s*{attr}\b", binding)
        assert match, f"CUBLASLT_ALGO_CONFIG_{header_name} is not {attr}"
        documented = re.findall(r"\b(u?int(?:16|32)_t)\b", binding[max(0, match.start() - 500) : match.start()])
        assert documented[-1] == widths[ctype], f"{name} is documented as {documented[-1]}"


def test_each_scale_goes_to_the_slot_that_holds_its_own_operand():
    """cuBLASLt's A slot carries our B buffer, so its A scale pointer takes the scale of our B operand. The two tensor
    scales multiply, so only the pinned order keeps a per row scale mode right."""
    (first_attr, first_address), (second_attr, second_address) = cublaslt_gemm.scale_pairs(_call())
    assert (first_attr, first_address) == (cublaslt_gemm._DESC_A_SCALE_POINTER, 22)
    assert (second_attr, second_address) == (cublaslt_gemm._DESC_B_SCALE_POINTER, 11)


def test_an_fp8_call_writes_bf16_and_a_bf16_call_writes_what_it_reads():
    assert _call().result_dtype == "bfloat16" and _call().scaled
    plain = cublaslt_gemm.GemmCall("N", "T", 8, 8, 8, 1, 2, 3, 0)
    assert plain.result_dtype == "bfloat16" and not plain.scaled


class _RecordingLibrary:
    """Stands in for libcublasLt: records every descriptor attribute and layout the binding builds, and hands out
    handles by counting."""

    def __init__(self):
        self.handles = 0
        self.attributes: list[tuple[int, int, bytes]] = []
        self.layouts: list[tuple[int, int, int, int]] = []
        self.matmuls: list[tuple] = []
        self.matmul_status = 0

    def _new(self, holder) -> int:
        self.handles += 1
        holder._obj.value = self.handles
        return 0

    def cublasLtMatmulDescCreate(self, holder, compute, scale):
        self.created = (compute, scale)
        return self._new(holder)

    def cublasLtMatmulDescSetAttribute(self, desc, attr, value, size):
        self.attributes.append((desc, attr, bytes(ctypes.string_at(ctypes.addressof(value._obj), size))))
        return 0

    def cublasLtCreate(self, holder):
        return self._new(holder)

    def cublasLtMatmul(self, *arguments):
        self.matmuls.append(arguments)
        return self.matmul_status

    def cublasLtMatrixLayoutCreate(self, holder, dtype, rows, cols, ld):
        self.layouts.append((dtype, rows.value, cols.value, ld.value))
        return self._new(holder)


def test_an_fp8_descriptor_carries_scalar_scales_fast_accumulation_and_a_bf16_output(monkeypatch):
    library = _RecordingLibrary()
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    shape = cublaslt_gemm._shape(_call())
    assert library.created == (cublaslt_gemm._COMPUTE_32F, cublaslt_gemm._SCALE_32F)
    by_attr = {attr: raw for _, attr, raw in library.attributes}
    assert by_attr[cublaslt_gemm._DESC_FAST_ACCUM] == b"\x01", "fast accumulation is one int8"
    for attr in (cublaslt_gemm._DESC_A_SCALE_MODE, cublaslt_gemm._DESC_B_SCALE_MODE):
        assert int.from_bytes(by_attr[attr], sys.byteorder) == cublaslt_gemm._SCALE_MODE_SCALAR_32F
    types = [dtype for dtype, *_ in library.layouts]
    assert types == [28, 28, 14], "both operands E4M3 and D bf16"
    assert shape.a != shape.b
    cublaslt_gemm.reset()


def test_a_bf16_descriptor_sets_no_scale_attribute(monkeypatch):
    library = _RecordingLibrary()
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    cublaslt_gemm._shape(_call(dtype="bfloat16", out_dtype=None, scale_a=0, scale_b=0))
    attrs = {attr for _, attr, _ in library.attributes}
    assert attrs == {cublaslt_gemm._DESC_TRANSA, cublaslt_gemm._DESC_TRANSB}
    assert [dtype for dtype, *_ in library.layouts] == [14, 14, 14]
    cublaslt_gemm.reset()


def test_the_scale_addresses_are_set_before_every_launch_in_the_slot_order(monkeypatch):
    library = _RecordingLibrary()
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    shape = cublaslt_gemm._shape(_call())
    library.attributes.clear()
    cublaslt_gemm._bind_scales(library, shape, _call(scale_a=5, scale_b=6))  # type: ignore[arg-type]
    assert [(attr, int.from_bytes(raw, sys.byteorder)) for _, attr, raw in library.attributes] == [
        (cublaslt_gemm._DESC_A_SCALE_POINTER, 6),
        (cublaslt_gemm._DESC_B_SCALE_POINTER, 5),
    ]
    cublaslt_gemm.reset()


def test_an_fp8_call_without_both_scales_is_refused_before_any_launch():
    with pytest.raises(cublaslt_gemm.CublasLtError, match="both tensor scales"):
        cublaslt_gemm._bind_scales(None, None, _call(scale_b=0))  # type: ignore[arg-type]


def test_an_unknown_algorithm_setting_is_named_and_the_id_is_read_only():
    for name in ("tilee", "id"):
        with pytest.raises(ValueError, match=name):
            cublaslt_gemm.with_settings(tuple(range(1, 9)), **{name: 1})


def test_the_fp8_inventory_is_one_memory_order_and_the_middle_blocks():
    counts = gemm_plans.fp8_inventory((16384,))
    assert {key.split("|")[0] for key in counts} == {"NT"}
    assert sum(counts.values()) == 7 * 3 * gemm_plans.QWEN3_4B_FP8_LAYERS
    assert len(counts) == 11, "q's forward is o's input gradient and so on: eleven distinct products"
    assert counts["NT|16384|4096|2560"] == 2 * gemm_plans.QWEN3_4B_FP8_LAYERS
    assert counts["NT|16384|2560|1024"] == 2 * gemm_plans.QWEN3_4B_FP8_LAYERS, "k and v input gradients"


def test_a_weight_gradient_belongs_to_the_token_count_that_made_it():
    belongs = gemm_plans.fp8_tokens_per_shape((4096, 16384))
    assert belongs["NT|4096|4096|2560"] == 4096
    assert belongs["NT|9728|2560|16384"] == 16384


def test_an_fp8_table_is_accepted_under_the_fp8_tolerance_and_refused_under_the_bf16_one(tmp_path):
    path = _write_table(tmp_path, {_KEY: _entry(max_rel_err=5e-3)})
    fp8 = _load(path)
    assert fp8.usable and _KEY in fp8.entries
    assert fp8.entries[_KEY].calls_per_step == gemm_plans.fp8_inventory()[_KEY]
    bf16 = gemm_plans.load_plan_table(path, observed=_fingerprint(), environ={})
    assert _KEY in bf16.dropped, "the bf16 tolerance is 2e-3"


def test_the_fp8_kill_switch_leaves_the_bf16_table_alone(tmp_path):
    path = _write_table(tmp_path, {_KEY: _entry()})
    off = _load(path, environ={gemm_plans.FP8_ENABLE_ENV: "0"})
    assert not off.usable and gemm_plans.FP8_ENABLE_ENV in off.reason
    assert gemm_plans.plans_enabled({gemm_plans.FP8_ENABLE_ENV: "0"}), "HALO_SFT_GEMM_PLANS is its own switch"


def test_an_fp8_table_measured_on_another_card_is_refused_whole(tmp_path):
    path = _write_table(tmp_path, {_KEY: _entry()})
    table = _load(path, observed=_fingerprint(device_name="NVIDIA B200", capability=(10, 0), sm_count=148))
    assert not table.usable and not table.entries
    assert "device_name" in table.reason


def test_an_fp8_table_cannot_be_read_as_the_bf16_one(tmp_path):
    """The fingerprint's dtype is part of the pairing: a bf16 process asks for its own and gets the refusal."""
    path = _write_table(tmp_path, {_KEY: _entry()})
    table = gemm_plans.load_plan_table(path, observed=_fingerprint(dtype="bfloat16"), environ={})
    assert not table.usable and "dtype" in table.reason


class _Stream:
    cuda_stream = 77


class _FakeLaunch:
    """Stands in for ``cublaslt_gemm.Prepared``: records the arguments of each launch."""

    def __init__(self, shape, algo, runs, fail=None):
        self.shape, self.algo, self.runs, self.fail = shape, algo, runs, fail

    def launch(self, a, b, d, stream, workspace, workspace_bytes, scale_a=0, scale_b=0):
        if self.fail is not None:
            raise self.fail
        self.runs.append((self.shape, self.algo, a, b, d, stream, workspace_bytes, scale_a, scale_b))


class _Recorded(list):
    """The launches a fake made, with the ``prepare`` calls beside them."""

    def __init__(self):
        super().__init__()
        self.prepared: list[tuple] = []


def _router(monkeypatch, entries=None, workspace=1024, fail=None):
    """A table with one entry, a CPU workspace and a recorded launch: the routing logic needs no device."""
    table = gemm_plans.PlanTable(
        entries={
            key: gemm_plans.PlanEntry.from_json(key, _entry()) for key in ({_KEY} if entries is None else entries)
        },
        fingerprint=_fingerprint(workspace_bytes=workspace),
        usable=True,
        reason="",
    )
    runs = _Recorded()
    prepared = runs.prepared

    def prepare(call, algo):
        prepared.append((call.m, call.n, call.k, call.dtype, call.result_dtype, call.op_a, call.op_b))
        return _FakeLaunch((call.m, call.n, call.k), algo, runs, fail)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: _Stream())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(cublaslt_gemm, "prepare", prepare)
    fp8_gemm_plans.configure(table)
    fp8_gemm_plans._workspace = torch.empty(workspace, dtype=torch.uint8)
    return runs


def _operands(m=16384, n=4096, k=2560):
    a = torch.zeros((m, k), dtype=torch.float8_e4m3fn)
    b = torch.zeros((n, k), dtype=torch.float8_e4m3fn).t()
    return a, b, torch.tensor(0.25), torch.tensor(0.5)


def test_a_named_shape_runs_the_tables_algorithm_with_each_scale_on_its_own_operand(monkeypatch):
    runs = _router(monkeypatch)
    a, b, scale_a, scale_b = _operands()
    out = fp8_gemm_plans.planned_scaled_mm(a, b, scale_a, scale_b)
    assert out is not None and out.shape == (16384, 4096) and out.dtype == torch.bfloat16
    ((shape, algo, a_ptr, b_ptr, d_ptr, stream, workspace_bytes, sa, sb),) = runs
    assert shape == (16384, 4096, 2560)
    assert (a_ptr, b_ptr, d_ptr) == (a.data_ptr(), b.data_ptr(), out.data_ptr())
    assert (sa, sb) == (scale_a.data_ptr(), scale_b.data_ptr())
    assert (stream, workspace_bytes) == (77, 1024)
    assert algo == tuple(range(1, 9))
    assert runs.prepared == [(16384, 4096, 2560, "float8_e4m3fn", "bfloat16", "N", "T")]


def test_a_shape_is_prepared_once_and_launched_every_time(monkeypatch):
    runs = _router(monkeypatch)
    for _ in range(3):
        assert fp8_gemm_plans.planned_scaled_mm(*_operands()) is not None
    assert len(runs) == 3 and len(runs.prepared) == 1


def test_a_shape_the_table_does_not_name_stays_on_torch(monkeypatch):
    runs = _router(monkeypatch)
    assert fp8_gemm_plans.planned_scaled_mm(*_operands(m=8192)) is None
    assert runs == []


def test_an_operand_the_algorithm_was_not_swept_on_stays_on_torch(monkeypatch):
    runs = _router(monkeypatch)
    a, b, scale_a, scale_b = _operands()
    assert fp8_gemm_plans.planned_scaled_mm(a, b.contiguous(), scale_a, scale_b) is None, (
        "B must be the transposed view"
    )
    assert fp8_gemm_plans.planned_scaled_mm(a, b, scale_a.double(), scale_b) is None, "scales are fp32"
    assert fp8_gemm_plans.planned_scaled_mm(a.to(torch.bfloat16), b, scale_a, scale_b) is None
    assert runs == []


def test_a_failed_launch_retires_that_shape_for_the_process_and_falls_back(monkeypatch):
    runs = _router(monkeypatch, fail=cublaslt_gemm.CublasLtError("cublasLtMatmul returned status 15"))
    assert fp8_gemm_plans.planned_scaled_mm(*_operands()) is None
    assert fp8_gemm_plans.planned_scaled_mm(*_operands()) is None
    assert len(runs.prepared) == 1, "a retired shape is not prepared or launched again"


def test_a_shape_the_library_cannot_prepare_is_retired_at_its_first_call(monkeypatch):
    _router(monkeypatch)

    def refuse(call, algo):
        raise cublaslt_gemm.CublasLtError("cublasLtMatmulDescCreate returned status 7")

    monkeypatch.setattr(cublaslt_gemm, "prepare", refuse)
    assert fp8_gemm_plans.planned_scaled_mm(*_operands()) is None


def test_no_table_means_every_product_is_torchs(monkeypatch):
    runs = _router(monkeypatch)
    fp8_gemm_plans.configure(None)
    assert fp8_gemm_plans.planned_scaled_mm(*_operands()) is None
    assert runs == []


def test_an_unusable_table_is_never_routed_from(monkeypatch):
    _router(monkeypatch)
    fp8_gemm_plans.configure(gemm_plans.PlanTable(reason="tuned on another device or library: device_name='B200'"))
    assert fp8_gemm_plans.planned_scaled_mm(*_operands()) is None


def test_the_scaled_matmul_asks_the_table_first_and_torch_second(monkeypatch):
    a, b, scale_a, scale_b = _operands()
    sentinel, fallback = torch.zeros(1), torch.ones(1)
    monkeypatch.setattr(fp8_linear, "planned_scaled_mm", lambda *args: sentinel)
    monkeypatch.setattr(torch, "_scaled_mm", lambda *args, **kwargs: pytest.fail("the table's answer stands"))
    assert fp8_linear._scaled(a, b, scale_a, scale_b) is sentinel
    monkeypatch.setattr(fp8_linear, "planned_scaled_mm", lambda *args: None)
    monkeypatch.setattr(torch, "_scaled_mm", lambda *args, **kwargs: fallback)
    assert fp8_linear._scaled(a, b, scale_a, scale_b) is fallback


def test_the_installer_logs_the_verdict_and_routes_from_a_usable_table(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    table = _load(_write_table(tmp_path, {_KEY: _entry()}))
    assert fp8_gemm_plans.install_fp8_gemm_plans(table) is table
    assert fp8_gemm_plans._table is table


def test_the_shipped_fp8_table_runs_on_the_card_it_was_tuned_on_and_nowhere_else():
    raw = gemm_plans.read_table_file(gemm_plans.DEFAULT_FP8_TABLE)
    if not raw or not raw.get("tuned"):
        pytest.skip("the shipped FP8 table is not filled yet")
    tuned = gemm_plans.DeviceFingerprint.from_json(raw["fingerprint"])
    assert tuned.dtype == gemm_plans.FP8_DTYPE
    mine = gemm_plans.load_plan_table(
        gemm_plans.DEFAULT_FP8_TABLE,
        observed=tuned,
        environ={},
        calls=gemm_plans.fp8_inventory(),
        tolerance=gemm_plans.FP8_NUMERIC_TOLERANCE,
        switch=gemm_plans.FP8_ENABLE_ENV,
    )
    assert mine.usable and len(mine.entries) == len(raw["entries"]) and not mine.dropped
    assert set(mine.entries) <= set(gemm_plans.fp8_inventory(gemm_plans.QWEN3_4B_TOKENS_PER_STEP))
    elsewhere = replace(tuned, device_name="NVIDIA B200", capability=(10, 0), sm_count=148)
    refused = gemm_plans.load_plan_table(
        gemm_plans.DEFAULT_FP8_TABLE, observed=elsewhere, environ={}, tolerance=gemm_plans.FP8_NUMERIC_TOLERANCE
    )
    assert not refused.usable and not refused.entries


def test_a_candidate_is_judged_against_torch_and_against_the_exact_product():
    tolerance = gemm_plans.FP8_NUMERIC_TOLERANCE
    assert sweep.accepted(1e-3, 2.0e-3, 2.0e-3, tolerance)
    assert not sweep.accepted(2 * tolerance, 2.0e-3, 2.0e-3, tolerance), "far from torch's own result"
    assert not sweep.accepted(1e-3, 5.0e-3, 2.0e-3, tolerance), "close to torch, but worse accumulation"
    assert sweep.accepted(1e-3, None, None, tolerance), "bf16 candidates have no exact reference"


def test_the_fp8_sweep_inventories_are_the_fp8_ones_and_price_no_head():
    args = sweep.argparse.Namespace(dtype=gemm_plans.FP8_DTYPE, tokens=[4096, 16384])
    counts, priced, tokens_of = sweep.inventories(args)
    assert priced == {} and set(counts) == set(tokens_of)
    assert all(key.startswith("NT|") for key in counts)
    assert sweep.step_ms(gemm_plans.FP8_DTYPE)[16384] == 1044.6
    for key in counts:
        assert sweep.parse_shape(key).key == key


def test_an_fp8_operand_pair_carries_different_scales_so_a_reused_scale_is_visibly_wrong():
    """The sweep builds E4M3 operands on a device, so the quantizer is read on the host: the second operand is 0.37 of
    the first's magnitude and the two scales differ by about that factor."""
    first, scale_first = sweep._quantized(torch.randn(256, 64, dtype=torch.bfloat16))
    second, scale_second = sweep._quantized(0.37 * torch.randn(256, 64, dtype=torch.bfloat16))
    assert first.dtype == second.dtype == torch.float8_e4m3fn
    assert scale_first.shape == scale_second.shape == ()
    assert scale_first != scale_second
    assert float(first.float().abs().max()) <= 448.0


def test_the_bringup_shapes_are_fp8_products_a_scaled_matmul_accepts():
    for key in probe.BRINGUP_SHAPES:
        shape = sweep.parse_shape(key)
        assert (shape.op_a, shape.op_b) == ("N", "T")
        assert shape.n % 16 == 0 and shape.k % 16 == 0, "torch._scaled_mm's operand alignment"


def test_the_probes_refuse_a_host_with_no_card_instead_of_reporting_nothing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert probe.main(["--mode", "bringup"]) == 2
    assert probe.main(["--mode", "layers"]) == 2
    assert probe.main(["--mode", "host"]) == 2
    assert probe.main(["--mode", "confirm", "--shapes", "missing.json"]) == 2


def test_the_difference_the_probe_reports_is_scale_free():
    reference = torch.arange(1.0, 9.0)
    assert probe.relative_difference(reference, reference) == 0.0
    assert probe.relative_difference(1.01 * reference, reference) == pytest.approx(0.01, rel=1e-4)
    assert probe.relative_difference(10.1 * reference, 10 * reference) == pytest.approx(0.01, rel=1e-4)


def test_a_probe_block_chains_seven_projections_and_trains_every_weight():
    block = probe._Block()
    assert [tuple(p.weight.shape) for p in block.projections()] == [
        (4096, 2560),
        (1024, 2560),
        (1024, 2560),
        (2560, 4096),
        (9728, 2560),
        (9728, 2560),
        (2560, 9728),
    ]
    x = torch.randn(8, probe.HIDDEN, requires_grad=True)
    block(x).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.weight.grad is not None and p.weight.grad.abs().sum() > 0 for p in block.projections())


def test_the_selftest_reads_the_fp8_table_beside_the_bf16_one(capsys):
    assert sweep.main(["--mode", "selftest"]) == 0
    payload = json.loads(capsys.readouterr().out.strip()[len("S6_SELFTEST ") :])
    assert payload["fp8_shipped_usable"] is False, "this host has no H200 to match a shipped table's fingerprint"
    assert payload["fp8_shipped_entries"] == 0
    assert payload["fp8_shipped_summary"].startswith("GEMM plans off")


def test_an_fp8_table_does_not_care_what_workspace_the_environment_asks_for(tmp_path):
    """The router passes its plans a workspace of its own, so another lever's CUBLASLT_WORKSPACE_SIZE is no reason to
    drop them, unlike the bf16 path's table."""
    path = _write_table(tmp_path, {_KEY: _entry()})
    environ = {gemm_plans.WORKSPACE_ENV: "1024"}
    assert not _load(path, environ=environ).usable, "the bound loader refuses, as the bf16 table does"
    free = gemm_plans.load_plan_table(
        path,
        observed=_fingerprint(),
        environ=environ,
        calls=gemm_plans.fp8_inventory(),
        tolerance=gemm_plans.FP8_NUMERIC_TOLERANCE,
        switch=gemm_plans.FP8_ENABLE_ENV,
        bound_to_env=False,
    )
    assert free.usable and _KEY in free.entries


def test_a_shape_with_no_entry_is_named_once_so_the_log_shows_what_the_table_missed(monkeypatch, caplog):
    _router(monkeypatch)
    with caplog.at_level("INFO", logger=fp8_gemm_plans.logger.name):
        for _ in range(3):
            assert fp8_gemm_plans.planned_scaled_mm(*_operands(m=8192)) is None
    assert [record.getMessage() for record in caplog.records].count(
        "FP8 GEMM plans: no entry for NT|8192|4096|2560, so torch picks its algorithm."
    ) == 1


def test_a_prepared_launch_puts_our_b_buffer_first_and_sets_the_scales_in_slot_order(monkeypatch):
    library = _RecordingLibrary()
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    algo = tuple(range(1, 9))
    launch = cublaslt_gemm.prepare(_call(), algo)
    library.attributes.clear()
    launch.launch(a=1000, b=2000, d=3000, stream=7, workspace=4000, workspace_bytes=64, scale_a=5, scale_b=6)
    assert [(attr, int.from_bytes(raw, sys.byteorder)) for _, attr, raw in library.attributes] == [
        (cublaslt_gemm._DESC_A_SCALE_POINTER, 6),
        (cublaslt_gemm._DESC_B_SCALE_POINTER, 5),
    ]
    (
        (
            handle,
            desc,
            alpha,
            first,
            first_layout,
            second,
            second_layout,
            beta,
            c,
            c_layout,
            d,
            d_layout,
            chosen,
            *rest,
        ),
    ) = library.matmuls
    assert (first, second, c, d) == (2000, 1000, 3000, 3000), "slot A holds our B buffer, and C aliases D"
    assert (desc.value, first_layout.value, second_layout.value, c_layout.value, d_layout.value) == (1, 2, 3, 4, 4)
    assert handle.value == 5
    assert rest == [4000, 64, 7], "workspace, its size and the stream follow the algorithm"
    assert list(chosen._obj.data) == list(algo)
    assert alpha._obj.value == 1.0 and beta._obj.value == 0.0
    cublaslt_gemm.reset()


def test_a_prepared_launch_is_built_once_per_shape_and_algorithm(monkeypatch):
    library = _RecordingLibrary()
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    algo = tuple(range(1, 9))
    assert cublaslt_gemm.prepare(_call(), algo) is cublaslt_gemm.prepare(_call(a=9, b=8, d=7), algo)
    assert cublaslt_gemm.prepare(_call(), algo) is not cublaslt_gemm.prepare(_call(), tuple(range(2, 10)))
    cublaslt_gemm.reset()


def test_a_failed_matmul_status_reaches_the_caller_as_a_typed_refusal(monkeypatch):
    library = _RecordingLibrary()
    library.matmul_status = 15
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    with pytest.raises(cublaslt_gemm.CublasLtError, match="status 15"):
        cublaslt_gemm.prepare(_call(), tuple(range(1, 9))).launch(1, 2, 3, 0, 0, 0, scale_a=5, scale_b=6)
    cublaslt_gemm.reset()


def test_a_prepared_fp8_launch_without_both_scales_is_refused_before_the_matmul(monkeypatch):
    library = _RecordingLibrary()
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    with pytest.raises(cublaslt_gemm.CublasLtError, match="both tensor scales"):
        cublaslt_gemm.prepare(_call(), tuple(range(1, 9))).launch(1, 2, 3, 0, 0, 0, scale_a=5)
    assert library.matmuls == []
    cublaslt_gemm.reset()


def test_the_scale_addresses_are_set_only_when_they_change(monkeypatch):
    library = _RecordingLibrary()
    monkeypatch.setattr(cublaslt_gemm, "_load", lambda: library)
    cublaslt_gemm.reset()
    launch = cublaslt_gemm.prepare(_call(), tuple(range(1, 9)))
    library.attributes.clear()
    for scales in ((5, 6), (5, 6), (7, 6), (7, 6)):
        launch.launch(1, 2, 3, 0, 0, 0, scale_a=scales[0], scale_b=scales[1])
    assert len(library.attributes) == 4, "two sets for the first call and two when a scale moved"
    other = cublaslt_gemm.prepare(_call(), tuple(range(2, 10)))
    other.launch(1, 2, 3, 0, 0, 0, scale_a=7, scale_b=6)
    assert len(library.attributes) == 4, "a second algorithm on the same descriptor sees the addresses it holds"
    cublaslt_gemm.reset()


def test_every_shipped_fp8_plan_saves_more_than_it_costs_the_host():
    raw = gemm_plans.read_table_file(gemm_plans.DEFAULT_FP8_TABLE)
    if not raw or not raw.get("tuned"):
        pytest.skip("the shipped FP8 table is not filled yet")
    for key, body in raw["entries"].items():
        saving = body["stock_us"] - body["us"]
        assert saving >= probe.CONFIRM_MIN_SAVING_US, f"{key} saves {saving:.1f} us a call"
        assert body["max_rel_err"] == 0.0, f"{key} differs from torch's own result"


def test_the_fp8_table_is_off_until_the_switch_is_set(tmp_path, monkeypatch):
    """The table measured no gain in a chain of FP8 blocks and a loss where the host bounds the step, so an unset switch
    leaves ``torch._scaled_mm`` in charge and ``1`` opts in."""
    path = _write_table(tmp_path, {_KEY: _entry()})

    def load(environ):
        return gemm_plans.load_plan_table(
            path,
            observed=_fingerprint(),
            environ=environ,
            calls=gemm_plans.fp8_inventory(),
            tolerance=gemm_plans.FP8_NUMERIC_TOLERANCE,
            switch=gemm_plans.FP8_ENABLE_ENV,
            bound_to_env=False,
            default_on=False,
        )

    assert not load({}).usable and gemm_plans.FP8_ENABLE_ENV in load({}).reason
    assert load({gemm_plans.FP8_ENABLE_ENV: "1"}).usable
    assert not load({gemm_plans.FP8_ENABLE_ENV: "0"}).usable


def test_the_installer_leaves_torch_in_charge_when_the_switch_is_unset(monkeypatch):
    monkeypatch.delenv(gemm_plans.FP8_ENABLE_ENV, raising=False)
    table = fp8_gemm_plans.install_fp8_gemm_plans()
    assert not table.usable and fp8_gemm_plans._table is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
