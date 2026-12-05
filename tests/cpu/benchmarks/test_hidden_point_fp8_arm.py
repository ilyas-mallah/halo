"""The hidden point arm's lines parse where the pod side check reads them: its selftest, run on a tiny model on CPU, ends
on ``HIDDEN_POINT_ARM SELFTEST `` and one JSON object, after one ``CASE`` line of the same shape per arm and row count."""

import json
import os
import subprocess
import sys

import pytest

from scripts.benchmarks.hidden_point_fp8_arm import ARMS, MARK, ROWS
from tests.common.repo import REPO_ROOT


def test_the_selftest_prints_one_case_per_arm_and_row_and_a_json_selftest_line():
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.benchmarks.hidden_point_fp8_arm", "selftest"],
        capture_output=True, text=True, cwd=REPO_ROOT, check=False, env={**os.environ, "TRITON_INTERPRET": "1"},
    )  # fmt: skip
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    lines = [line for line in proc.stdout.splitlines() if line.startswith(MARK)]
    cases = [json.loads(line[len(MARK + "CASE ") :]) for line in lines if line.startswith(MARK + "CASE ")]
    model_cases = [case for case in cases if case["arm"] in ARMS]
    assert [(case["arm"], case["rows"]) for case in model_cases] == [(arm, rows) for arm in ARMS for rows in ROWS]
    # the loss fork's own cases: no label, one label and every label at each row count, at each window count
    assert {case["rows"] for case in cases if case["arm"] == "h1"} == set(ROWS)
    assert {case["labels"] for case in cases if case["arm"] == "h1"} == {"none", "one", "all"}
    assert all(case["finite"] and case["error"] is None for case in cases)
    selftest = [line for line in lines if line.startswith(MARK + "SELFTEST ")]
    assert len(selftest) == 1
    assert json.loads(selftest[0][len(MARK + "SELFTEST ") :]) == {"ok": True, "cases": len(cases)}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
