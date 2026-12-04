#!/usr/bin/env python
"""The sweep's output and the loader that reads it: a table the sweep writes on the card is one the run accepts, the
shapes that did not beat torch stay out of it, and the report prices each point from the step the probe traced."""

import json

import pytest

from halo.kernels import cublaslt_gemm, gemm_plans
from halo.kernels.gemm_plan_linear import configure
from tests.common.repo import load_script_module

sweep = load_script_module("scripts/benchmarks/gemm_plans/sweep.py", "halo_test_gemm_plan_sweep", register=True)


@pytest.fixture(autouse=True)
def _library_present(monkeypatch):
    """These checks are about the table the sweep writes; whether this host can load libcublasLt is its own test."""
    monkeypatch.setattr(cublaslt_gemm, "available", lambda: True)


def _fingerprint(workspace_bytes: int = 33554432) -> gemm_plans.DeviceFingerprint:
    return gemm_plans.DeviceFingerprint(
        torch_version="2.11.0+cu130",
        cuda_version="13.0",
        cublaslt_version=130000,
        device_name="NVIDIA H200",
        capability=(9, 0),
        sm_count=132,
        dtype="bfloat16",
        workspace_bytes=workspace_bytes,
    )


def _result(key: str = "NT|16384|4096|2560", *, kept: bool = True) -> dict:
    """One shape as ``sweep.sweep_shape`` reports it, with the fields the table and the report read."""
    return {
        "key": key,
        "stock_us": 120.0,
        "best_us": 100.0,
        "best_candidate": 2,
        "algo": list(range(1, cublaslt_gemm.ALGO_WORDS + 1)),
        "max_rel_err": 1.4e-4,
        "gain": 1.0 / 6.0,
        "kept": kept,
        "candidates": [],
    }


def test_the_table_the_sweep_writes_is_the_table_the_loader_accepts(tmp_path):
    fingerprint = _fingerprint()
    table = sweep.build_table(fingerprint, [_result()])
    path = tmp_path / "table.json"
    path.write_text(json.dumps(table), encoding="utf-8")

    loaded = gemm_plans.load_plan_table(path, observed=fingerprint, environ={})

    assert loaded.usable, loaded.reason
    entry = loaded.select("NT|16384|4096|2560")
    assert entry is not None
    assert entry.algo == tuple(range(1, cublaslt_gemm.ALGO_WORDS + 1))
    assert entry.us == pytest.approx(100.0) and entry.stock_us == pytest.approx(120.0)
    assert entry.calls_per_step == 36, "the count comes from the model's inventory, which the loader attaches"


def test_a_shape_that_did_not_beat_torch_is_not_written(tmp_path):
    table = sweep.build_table(_fingerprint(), [_result(kept=False)])

    assert table["tuned"] is True
    assert table["entries"] == {}


def test_the_report_charges_each_point_by_its_call_count():
    results = [_result("NT|16384|4096|2560"), _result("NT|1024|4096|2560")]
    counts = {"NT|16384|4096|2560": 36, "NT|1024|4096|2560": 36}

    report = sweep._report(results, counts, gemm_plans.tokens_per_shape((1024, 16384)), 33554432)

    assert report["kept"] == 2
    assert report["saved_us_per_step"] == pytest.approx(2 * 36 * 20.0)
    assert any(line.strip().startswith("16384") for line in report["per_point"])
    assert any("1184.6 ms step" in line for line in report["per_point"])


def test_a_weight_gradient_is_charged_to_its_own_point_not_to_its_output_width():
    # TN|9728|2560|16384 is gate and up's weight gradient at 16,384 tokens a step: its M is 9,728, a width.
    results = [_result("TN|9728|2560|16384")]
    counts = {"TN|9728|2560|16384": 72}

    report = sweep._report(results, counts, gemm_plans.tokens_per_shape((1024, 16384)), 33554432)

    assert list(report["saved_us_by_point"]) == ["16384"], "no saving may land on a 9,728 token point"
    assert report["saved_us_by_point"]["16384"] == pytest.approx(72 * 20.0)


def test_a_shape_that_did_not_beat_torch_saves_nothing():
    tokens_of = gemm_plans.tokens_per_shape((1024, 16384))
    report = sweep._report([_result(kept=False)], {"NT|16384|4096|2560": 36}, tokens_of, 33554432)

    assert report["saved_us_per_step"] == 0.0
    assert report["kept"] == 0


def test_every_inventory_key_parses_back_to_its_extents():
    for key in gemm_plans.inventory():
        shape = sweep.parse_shape(key)

        assert shape.key == key
        assert gemm_plans.plan_key(shape.op_a, shape.op_b, shape.m, shape.n, shape.k) == key


def test_the_head_is_priced_only_where_the_sweep_can_afford_it():
    counts = gemm_plans.inventory((1024, 16384))
    head = gemm_plans.priced_only((1024, 16384))

    assert not set(counts) & set(head), "a priced-only shape would double the row's claimed saving"
    assert len(head) == 6
    assert all(entry == 0 for entry in head.values())


def test_the_workspace_list_the_job_loops_over_comes_from_the_module(capsys):
    assert sweep.main(["--mode", "workspaces"]) == 0

    printed = capsys.readouterr().out.split()
    assert printed == [str(kib) for kib in sweep.WORKSPACE_KIBS]
    assert printed[0] == "1024", "torch's own default is the baseline the other values are priced against"


def test_the_workspace_matrix_names_the_fastest_value(tmp_path, capsys):
    counts = gemm_plans.inventory((1024, 16384))
    for kib, factor in ((1024, 1.0), (32768, 0.97)):
        directory = tmp_path / f"stock-w{kib}k"
        directory.mkdir()
        (directory / "stock.json").write_text(json.dumps({key: 100.0 * factor for key in counts}), encoding="utf-8")

    assert sweep.main(["--mode", "matrix", "--out", str(tmp_path)]) == 0

    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1] == "WORKSPACE_KIB 32768", "the job's shell reads the winner from that line"
    matrix = json.loads((tmp_path / "matrix.json").read_text(encoding="utf-8"))
    assert matrix["winner"]["workspace_bytes"] == 32768 * 1024
    assert matrix["rows"][1]["us_per_step"] == pytest.approx(0.97 * matrix["rows"][0]["us_per_step"])


def test_a_matrix_with_no_stock_pass_refuses(tmp_path, capsys):
    assert sweep.main(["--mode", "matrix", "--out", str(tmp_path)]) == 2
    assert "stock-w" in capsys.readouterr().err


def test_the_summary_line_the_job_ledger_reads(tmp_path, capsys):
    report = {
        "shapes": 3,
        "kept": 2,
        "saved_us_per_step": 2500.0,
        "saved_us_by_point": {"1024": 0.0, "16384": 2500.0},
        "workspace_bytes": 33554432,
    }
    table = {
        "tuned": True,
        "fingerprint": {"device_name": "NVIDIA H200", "sm_count": 132, "cublaslt_version": 130000},
        "entries": {"NT|16384|4096|2560": {}},
    }
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    (tmp_path / "table.json").write_text(json.dumps(table), encoding="utf-8")

    assert sweep.main(["--mode", "summary", "--out", str(tmp_path)]) == 0

    line = capsys.readouterr().out.strip()
    assert line.startswith("S6_GEMM_PLANS "), "the job ledger reads the line by this prefix"
    payload = json.loads(line[len("S6_GEMM_PLANS ") :])
    assert payload["tuned"] is True and payload["entries"] == 1 and payload["kept"] == 2
    assert payload["saved_ms_per_step"] == pytest.approx(2.5)
    assert payload["saved_ms_by_point"] == {"1024": 0.0, "16384": 2.5}
    assert payload["device"] == "NVIDIA H200" and payload["workspace_bytes"] == 33554432


def test_every_line_the_job_reads_carries_its_prefix_and_one_json_object(capsys):
    sweep.report_line("S6_SHAPE ", {"shape": "NT|8|8|8", "kept": True})

    printed = capsys.readouterr().out
    assert printed.count("\n") == 1, "one measurement, one line, so a cut job still returns it"
    assert printed.startswith("S6_SHAPE ")
    payload = json.loads(printed[len("S6_SHAPE ") :])
    assert payload == {"kept": True, "shape": "NT|8|8|8"}
    assert printed.strip().index('"kept"') < printed.strip().index('"shape"'), "the body is sorted, so a diff is one"


def test_the_process_clock_starts_before_the_first_shape_and_only_counts_up():
    first = sweep.elapsed_s()
    second = sweep.elapsed_s()

    assert 0.0 <= first <= second, "the pre flight reads this as the seconds before the arm's first measurement"


def test_an_arm_records_its_card_and_the_seconds_before_its_first_measurement(tmp_path, capsys):
    started = sweep.start_arm("stock-w1024k", tmp_path, 1024 * 1024)

    printed = capsys.readouterr().out.strip()
    assert printed.startswith("S6_STARTUP ")
    payload = json.loads(printed[len("S6_STARTUP ") :])
    assert payload["arm"] == "stock-w1024k"
    assert payload["workspace_bytes"] == 1024 * 1024
    assert set(payload["gpu"]) == {"name", "uuid", "driver", "source"}, "the SKU, UUID and driver an arm ran on"
    assert started <= sweep.elapsed_s()
    written = json.loads((tmp_path / "arm.json").read_text(encoding="utf-8"))
    assert written == payload, "the arm's identity and start survive the job's log"


def test_an_arm_takes_the_workspace_the_shell_set_because_torch_reads_it_once(monkeypatch):
    args = type("Args", (), {"workspace_bytes": 33554432})()
    monkeypatch.delenv(gemm_plans.WORKSPACE_ENV, raising=False)
    assert sweep.arm_workspace_bytes(args) == 33554432, "no environment value means the flag decides"

    monkeypatch.setenv(gemm_plans.WORKSPACE_ENV, gemm_plans.workspace_env_value(16384 * 1024))
    assert sweep.arm_workspace_bytes(args) == 16384 * 1024, "the handle was built with the shell's value"


def test_the_selftest_prints_the_line_the_job_waits_for_before_it_spends_a_minute(capsys):
    assert sweep.main(["--mode", "selftest"]) == 0

    printed = capsys.readouterr().out.strip()
    configure(None)

    assert printed.startswith("S6_SELFTEST ")
    payload = json.loads(printed[len("S6_SELFTEST ") :])
    assert payload["converted"] == payload["expected_converted"] == 7, "the installer walks seven projections a layer"
    shipped = json.loads(gemm_plans.DEFAULT_TABLE.read_text(encoding="utf-8"))
    assert shipped["tuned"] is True and shipped["entries"], "the sweep's table ships with the code, not a placeholder"
    assert payload["shipped_usable"] is False, "this host has no H200 to match the shipped table's fingerprint"
    assert "no CUDA device" in payload["shipped_reason"], payload["shipped_reason"]
    assert payload["shipped_entries"] == 0, "a table this host cannot vouch for hands out no entry"
    assert payload["load_ms"] >= 0.0 and payload["install_ms"] >= 0.0 and payload["elapsed_s"] >= 0.0
    assert set(payload["gpu"]) == {"name", "uuid", "driver", "source"}


def test_a_shape_the_library_will_not_plan_keeps_its_stock_time_and_no_entry():
    """What a refused heuristic costs: that shape's plan, not the pass. This is the failure a paid run hit at
    cublasLtMatmulAlgoGetHeuristic status 7, and the whole candidate pass died with it."""
    shape = sweep.parse_shape("NT|16384|4096|2560")
    result = sweep.refused_result(shape, "cuBLASLt cublasLtMatmulAlgoGetHeuristic returned status 7", 120.0)

    assert result["key"] == "NT|16384|4096|2560"
    assert result["stock_us"] == 120.0 and result["kept"] is False and result["gain"] == 0.0
    assert "status 7" in result["refused"]
    assert sweep.build_table(_fingerprint(), [result])["entries"] == {}

    report = sweep._report([result], {"NT|16384|4096|2560": 36}, {"NT|16384|4096|2560": 16384}, 33554432)
    assert report["kept"] == 0 and report["saved_us_per_step"] == 0.0
    assert report["saved_us_by_point"] == {"16384": 0.0}


def test_the_descriptor_line_never_costs_the_pass_it_is_there_to_explain(monkeypatch):
    """The descriptor read is a diagnostic, and a diagnostic that fails must not be the thing that ends a paid run."""
    shape = sweep.parse_shape("NT|16384|4096|2560")
    monkeypatch.setattr(cublaslt_gemm, "descriptor_report", lambda call: {"scale_type": 0})
    assert sweep._descriptor(shape) == {"scale_type": 0}

    def refuse(call):
        raise cublaslt_gemm.CublasLtError("cuBLASLt matmul descriptor get attribute 1 returned status 7")

    monkeypatch.setattr(cublaslt_gemm, "descriptor_report", refuse)
    assert "status 7" in sweep._descriptor(shape)["error"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
