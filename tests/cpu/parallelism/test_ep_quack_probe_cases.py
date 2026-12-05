#!/usr/bin/env python
"""The case list of ``bench/probe_quack_production_layer.py`` (rows 1, E, 2M and 129 a group at the production width,
E 4, hidden and width 2,880) run through the probe's own ``run_case`` with the quack launches replaced by torch stand ins
that apply quack 0.6.4's operand kind rule. The device run of the two big cases (8192x2, 4096x5) is the probe's; the
judged points at a narrow width are ``test_ep_quack_default.py``."""

import importlib.util
import sys

import pytest
import torch

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_layer
from halo.kernels import quack_expert as qe
from tests.common.repo import REPO_ROOT
from tests.cpu.parallelism.test_ep_quack_epilogue_bias import FakeFrontend

PROBE = REPO_ROOT / "bench" / "probe_quack_production_layer.py"


@pytest.fixture
def probe(monkeypatch):
    stand_in = FakeFrontend()
    monkeypatch.setenv("HALO_EP_QUACK_GEMM", "auto")  # the probe's own setdefault then leaves the environment alone
    monkeypatch.setattr(qe, "QUACK_IMPORT_ERROR", None)
    monkeypatch.setattr(qe, "swiglu_oai_limit_bias_mod", stand_in.mod)
    monkeypatch.setattr(qe, "varlen_m_gemm", stand_in.varlen_m)
    monkeypatch.setattr(qe, "varlen_k_gemm", stand_in.varlen_k)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(gpt_oss_layer, "_logged_quack_outcomes", set())
    spec = importlib.util.spec_from_file_location("probe_quack_production_layer", PROBE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(qe, "swiglu_oai_limit_bias_mod", module._count_mod)
    monkeypatch.setattr(qe, "varlen_m_gemm", module._count_m)
    monkeypatch.setattr(qe, "varlen_k_gemm", module._count_k)
    return module


@pytest.mark.parametrize("recompute", (False, True))
@pytest.mark.parametrize(
    ("name", "sizes"),
    (
        ("rows=1", [1, 0, 0, 0]),
        ("rows=E", [1] * 4),
        ("rows=2M=5760", [1440] * 4),
        ("129 a group", [129] * 4),
    ),
)
def test_the_probes_case_list_passes_on_the_stand_in_on_its_expected_path(probe, name, sizes, recompute):
    result = probe.run_case(name, sizes, recompute, torch.device("cpu"))
    assert "error" not in result, result
    assert result["path_ok"] and result["numbers_ok"], result
    took = probe.expected_path(result["rows"])
    assert result["path"][took] == 1 and result["path"]["varlen_k"] == 2


def test_the_probes_production_width_warm_up_passes_with_recompute_off_and_on(probe):
    warm = probe.warm_production_width(torch.device("cpu"))
    assert set(warm) == {"recompute=False", "recompute=True"}
    assert all(entry["ok"] for entry in warm.values()), warm
    assert all(entry["path"]["plain_bias"] == 1 and entry["path"]["epilogue"] == 2 for entry in warm.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
