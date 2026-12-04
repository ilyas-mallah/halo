#!/usr/bin/env python
"""The plan table's verdicts: which fingerprint may run which entry, what the row's inventory names, and what the
loader leaves alone when it cannot vouch for a table."""

import json
from dataclasses import replace

import pytest

from halo.kernels import cublaslt_gemm, gemm_plans

_KEY = "NT|16384|4096|2560"


@pytest.fixture(autouse=True)
def _library_present(monkeypatch):
    """These verdicts are about the table; whether this host can load libcublasLt has its own test below."""
    monkeypatch.setattr(cublaslt_gemm, "available", lambda: True)


def _fingerprint(**overrides) -> gemm_plans.DeviceFingerprint:
    base = gemm_plans.DeviceFingerprint(
        torch_version="2.11.0+cu130",
        cuda_version="13.0",
        cublaslt_version=130000,
        device_name="NVIDIA H200",
        capability=(9, 0),
        sm_count=132,
        dtype="bfloat16",
        workspace_bytes=33554432,
    )
    return replace(base, **overrides)


def _entry_body(**overrides) -> dict:
    body = {"algo": [f"0x{i:016x}" for i in range(1, 9)], "us": 100.0, "stock_us": 120.0, "max_rel_err": 1e-4}
    body.update(overrides)
    return body


def _table(tmp_path, *, fingerprint=None, entries=None, tuned=True, schema=1):
    body = {
        "schema": schema,
        "tuned": tuned,
        "fingerprint": _fingerprint().to_json() if fingerprint is None else fingerprint.to_json(),
        "entries": {_KEY: _entry_body()} if entries is None else entries,
    }
    path = tmp_path / "table.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def _load(path, *, observed=None, environ=None) -> gemm_plans.PlanTable:
    return gemm_plans.load_plan_table(
        path, observed=_fingerprint() if observed is None else observed, environ=environ or {}
    )


def test_a_matching_table_hands_out_its_entry(tmp_path):
    table = _load(_table(tmp_path))
    assert table.usable, table.reason
    entry = table.select(_KEY)
    assert entry is not None
    assert entry.algo == tuple(range(1, 9))
    assert entry.calls_per_step == 36, "the loader attaches the shape's count per step from the row's inventory"
    assert entry.saving_us_per_step == pytest.approx(36 * (120.0 - 100.0))


def test_a_table_tuned_for_another_card_is_refused_whole(tmp_path):
    table = _load(_table(tmp_path), observed=_fingerprint(device_name="NVIDIA B200", capability=(10, 0), sm_count=148))
    assert not table.usable
    assert "B200" in table.reason and "capability" in table.reason
    assert table.select(_KEY) is None, "a mismatched table must leave every shape on the stock path"


def test_another_torch_or_cublas_version_refuses_the_table(tmp_path):
    for overrides in ({"torch_version": "2.12.0+cu130"}, {"cublaslt_version": 130100}, {"dtype": "float16"}):
        table = _load(_table(tmp_path), observed=_fingerprint(**overrides))
        assert not table.usable, overrides
        assert "tuned on another device or library" in table.reason


def test_an_all_zero_algo_is_dropped_because_it_is_cublas_own_choice(tmp_path):
    body = _entry_body(algo=[f"0x{0:016x}"] * 8)
    table = _load(_table(tmp_path, entries={_KEY: body}))
    assert table.usable
    assert table.select(_KEY) is None
    assert _KEY in table.dropped


def test_an_entry_over_the_numeric_tolerance_is_dropped(tmp_path):
    body = _entry_body(max_rel_err=gemm_plans.NUMERIC_TOLERANCE * 10)
    table = _load(_table(tmp_path, entries={_KEY: body}))
    assert table.select(_KEY) is None
    assert "tolerance" in table.dropped[_KEY]


def test_an_unknown_shape_selects_nothing_on_a_usable_table(tmp_path):
    table = _load(_table(tmp_path))
    assert table.usable
    assert table.select("NT|24576|9728|2560") is None


def test_a_workspace_over_the_row_headroom_is_refused(tmp_path):
    oversized = _fingerprint(workspace_bytes=gemm_plans.MAX_WORKSPACE_BYTES * 2)
    table = _load(_table(tmp_path, fingerprint=oversized), observed=oversized)
    assert not table.usable
    assert "workspace" in table.reason


def test_a_launcher_workspace_that_is_not_the_tuned_one_refuses_the_table(tmp_path):
    table = _load(_table(tmp_path), environ={gemm_plans.WORKSPACE_ENV: "1024"})
    assert not table.usable
    assert gemm_plans.WORKSPACE_ENV in table.reason


def test_a_placeholder_table_and_a_stale_schema_are_both_inert(tmp_path):
    placeholder = _load(_table(tmp_path, tuned=False))
    assert not placeholder.usable and "placeholder" in placeholder.reason
    stale = _load(_table(tmp_path, schema=gemm_plans.SCHEMA + 1))
    assert not stale.usable and "schema" in stale.reason


def test_the_kill_switch_turns_every_verdict_off(tmp_path):
    path = _table(tmp_path)
    off = {gemm_plans.ENABLE_ENV: "0"}
    assert not _load(path, environ=off).usable
    assert gemm_plans.apply_workspace_env(path, environ=dict(off), observed=_fingerprint()) == 0
    assert gemm_plans.plans_enabled(off) is False
    assert gemm_plans.plans_enabled({}) is True


def test_a_missing_or_unparsable_table_reads_as_no_table(tmp_path):
    assert _load(tmp_path / "absent.json").reason == "no plan table"
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert _load(broken).reason == "no plan table"


def test_the_shipped_table_runs_on_the_card_it_was_tuned_on_and_nowhere_else():
    tuned = json.loads(gemm_plans.DEFAULT_TABLE.read_text(encoding="utf-8"))
    assert tuned["tuned"] is True and tuned["entries"], "the sweep's table ships with the code, not a placeholder"

    against = gemm_plans.DeviceFingerprint.from_json(tuned["fingerprint"])
    home = _load(gemm_plans.DEFAULT_TABLE, observed=against, environ={})
    assert home.usable and set(home.entries) == set(tuned["entries"])
    assert all(entry.max_rel_err <= gemm_plans.NUMERIC_TOLERANCE for entry in home.entries.values())

    b200 = replace(against, device_name="NVIDIA B200", capability=(10, 0), sm_count=148)
    away = _load(gemm_plans.DEFAULT_TABLE, observed=b200, environ={})
    assert not away.usable and "NVIDIA B200" in away.reason
    assert away.entries == {}, "another card runs the stock path, so a rerun there cannot fail"


def test_the_workspace_variable_is_the_kib_count_torch_shifts_left_by_ten():
    assert gemm_plans.workspace_env_value(33554432) == "32768"
    assert gemm_plans.workspace_env_bytes("32768") == 33554432
    assert gemm_plans.workspace_env_bytes(" 1024 ") == 1024 * 1024
    assert gemm_plans.workspace_env_bytes("") is None and gemm_plans.workspace_env_bytes(None) is None
    assert gemm_plans.workspace_env_bytes("32 MiB") is None, "torch's parser throws on a value it cannot read"


def test_apply_workspace_env_refuses_a_value_torch_could_not_parse(tmp_path):
    environ = {gemm_plans.WORKSPACE_ENV: "32MiB"}

    assert gemm_plans.apply_workspace_env(_table(tmp_path), environ=environ, observed=_fingerprint()) == 33554432
    assert environ[gemm_plans.WORKSPACE_ENV] == "32768", "an unparseable launcher value is replaced, not passed on"


def test_apply_workspace_env_does_nothing_without_a_matching_device(tmp_path):
    path = _table(tmp_path)
    environ: dict[str, str] = {}
    assert gemm_plans.apply_workspace_env(path, environ=environ, observed=_fingerprint(device_name="NVIDIA B200")) == 0
    assert environ == {}
    assert gemm_plans.apply_workspace_env(path, environ={}, observed=None) == 0, "no CUDA device, no workspace"


def test_apply_workspace_env_sets_the_tuned_workspace_once(tmp_path):
    path = _table(tmp_path)
    environ: dict[str, str] = {}
    assert gemm_plans.apply_workspace_env(path, environ=environ, observed=_fingerprint()) == 33554432
    assert environ[gemm_plans.WORKSPACE_ENV] == "32768", "torch reads the variable in KiB"
    second = dict(environ)
    assert gemm_plans.apply_workspace_env(path, environ=second, observed=_fingerprint()) == 33554432
    assert second == environ, "a rerun must not rewrite what the launcher already pinned"


def test_apply_workspace_env_leaves_a_foreign_workspace_alone(tmp_path):
    environ = {gemm_plans.WORKSPACE_ENV: "1024"}
    assert gemm_plans.apply_workspace_env(_table(tmp_path), environ=environ, observed=_fingerprint()) == 0
    assert environ[gemm_plans.WORKSPACE_ENV] == "1024", "a 1 MiB workspace is not the tuned 32 MiB one"


def test_the_inventory_names_three_products_per_projection_at_each_point():
    layers = gemm_plans.QWEN3_4B_LAYERS
    counts = gemm_plans.inventory((16384,))
    assert counts["NT|16384|4096|2560"] == layers
    assert counts["NN|16384|2560|4096"] == layers
    assert counts["TN|4096|2560|16384"] == layers
    # k_proj and v_proj are one geometry, as are gate_proj and up_proj, so their calls are summed under one key.
    assert counts["NT|16384|1024|2560"] == 2 * layers
    assert counts["NT|16384|9728|2560"] == 2 * layers
    per_point = 3 * len(gemm_plans.QWEN3_4B_PROJECTIONS) - 6
    assert len(counts) == per_point
    assert len(gemm_plans.inventory()) == per_point * len(gemm_plans.QWEN3_4B_TOKENS_PER_STEP)


def test_the_head_is_priced_but_never_claimed():
    head = gemm_plans.priced_only((16384,))
    assert head == {"NT|16384|151936|2560": 0, "NN|16384|2560|151936": 0, "TN|151936|2560|16384": 0}
    assert not set(head) & set(gemm_plans.inventory((16384,)))


def test_plan_keys_and_leading_dimensions_agree_with_the_memory_orders():
    assert gemm_plans.plan_key("N", "T", 16384, 4096, 2560) == _KEY
    assert gemm_plans.operand_leading_dimensions("N", "T", 16384, 4096, 2560) == (2560, 2560, 4096)
    # The weight gradient reads the activation gradient as [tokens, out] under T, so A's ld is ``m`` = out.
    assert gemm_plans.operand_leading_dimensions("T", "N", 4096, 2560, 16384) == (4096, 2560, 2560)
    assert gemm_plans.operand_leading_dimensions("N", "N", 16384, 2560, 151936) == (151936, 2560, 2560)
    with pytest.raises(ValueError, match="N or T"):
        gemm_plans.plan_key("C", "T", 1, 1, 1)
    with pytest.raises(ValueError, match="positive"):
        gemm_plans.plan_key("N", "T", 0, 1, 1)


def test_the_summary_says_why_it_is_off(tmp_path):
    assert gemm_plans.PlanTable(reason="no plan table").summary() == "GEMM plans off: no plan table"
    table = _load(_table(tmp_path))
    assert table.summary().startswith("GEMM plans on: 1 shapes")


def test_cublaslt_is_the_gate_the_loader_consults(tmp_path, monkeypatch):
    monkeypatch.setattr(cublaslt_gemm, "available", lambda: False)
    table = _load(_table(tmp_path))
    assert not table.usable
    assert "libcublasLt" in table.reason


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
