#!/usr/bin/env python
"""The shape gate. FFPA takes a 512-wide causal global call from a floor of query tokens (batch times row length), the
chunked global kernel only past the matmul attention's budget, and the windowed flash entry only past its window.
Under them the call reaches the code the base reaches, with none of the three consulted for it, so no mask analysis,
kernel entry or host sync runs for it."""

import logging

import pytest
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention import sdpa_flex_sliding as attention
from tests.common.attention_stubs import causal_attention, install_ffpa_stub
from tests.common.fake_cuda import CudaLike

GLOBAL_DIM = 512
SLIDING_DIM = 256
HEADS, KV_HEADS = 16, 2  # Gemma 4 26B-A4B's global layers
WINDOW = 1024
TOKEN_COUNTS = (127, 128, 1023, 1024, 2048, 4096, 8192)
BATCHES = (1, 3)

# Shipped default, pinned so a change to it is a change of this file too.
SHIPPED_FFPA_MIN_TOKENS = 2048
BUDGET = 2 * 2**30


class Paths:
    """Every kernel entry ``flex_sliding_attention`` can reach, replaced by a recorder of the order it was consulted in."""

    def __init__(self, monkeypatch):
        self.order: list[str] = []
        self.ffpa_result: torch.Tensor | None = torch.empty(0)
        out = torch.empty(0)

        def recorder(name, result):
            def record(*args, **kwargs):
                self.order.append(name)
                return result

            return record

        monkeypatch.setattr(attention, "_ffpa_global_attention", lambda *args: recorder("ffpa", self.ffpa_result)())
        monkeypatch.setattr(attention, "_windowed_flash_serves", recorder("sliding_flash_serves", torch.zeros(2)))
        monkeypatch.setattr(attention, "_windowed_flash_attention", recorder("sliding_flash", out))
        serves = recorder("chunked_serves", True)
        # The real predicate refuses a windowed call; everything else about the call is what the recorder stands in for.
        monkeypatch.setattr(
            attention,
            "_chunked_global_serves",
            lambda query, key, value, mask, window, is_causal, module: serves() and window is None,
        )
        monkeypatch.setattr(attention._ChunkedGlobalAttention, "apply", staticmethod(recorder("chunked", out)))
        monkeypatch.setattr(attention, "_matmul_global_attention", recorder("matmul", out))
        monkeypatch.setattr(attention, "_flex_serves", recorder("flex_serves", False))
        monkeypatch.setattr(attention, "_varlen_serves", recorder("varlen_serves", False))
        # The global mapping: a write through the interface lands in its local one, which would shadow later patches.
        monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS._global_mapping, "sdpa", recorder("sdpa", (out, None)))


@pytest.fixture
def gate_on(monkeypatch):
    """The shipped gate: the suite's switch off and the floor at its default."""
    monkeypatch.delenv("HALO_SHAPE_GATE", raising=False)
    monkeypatch.delenv("HALO_FFPA_MIN_TOKENS", raising=False)


@pytest.fixture
def paths(monkeypatch, gate_on):
    return Paths(monkeypatch)


def _call(batch: int, seq: int, *, sliding: bool, mask: torch.Tensor | None = None) -> None:
    dim = SLIDING_DIM if sliding else GLOBAL_DIM
    window = WINDOW if sliding else None
    module = causal_attention(HEADS, KV_HEADS, dim, scaling=1.0, sliding_window=window)

    def tensor(heads: int) -> torch.Tensor:
        # Never written: the pages stay virtual, so the 8,192 token calls cost no memory.
        return torch.empty(batch, heads, seq, dim, dtype=torch.bfloat16).as_subclass(CudaLike)

    attention.flex_sliding_attention(
        module, tensor(HEADS), tensor(KV_HEADS), tensor(KV_HEADS), mask, scaling=1.0, sliding_window=window
    )


def _scores_fit(batch: int, seq: int) -> bool:
    """The base's own memory plan: six bytes a score, 16 heads, a 2 GiB budget."""
    return batch * HEADS * seq * seq * 6 <= BUDGET


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("seq", TOKEN_COUNTS)
def test_a_global_call_takes_ffpa_from_its_floor_and_the_base_path_under_it(paths, batch, seq):
    _call(batch, seq, sliding=False)
    if batch * seq >= SHIPPED_FFPA_MIN_TOKENS:
        assert paths.order == ["ffpa"], "at or over the floor FFPA is the first and only entry"
    else:
        assert paths.order == ["matmul"], "under the floor the call must reach the matmul attention the base runs"


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("seq", TOKEN_COUNTS)
def test_when_ffpa_declines_the_chunked_kernel_serves_only_past_the_matmul_budget(paths, batch, seq):
    paths.ffpa_result = None  # no install, a padded mask, a dtype it does not take
    _call(batch, seq, sliding=False)
    expected = ["ffpa"] if batch * seq >= SHIPPED_FFPA_MIN_TOKENS else []
    expected += ["matmul"] if _scores_fit(batch, seq) else ["chunked_serves", "chunked"]
    assert paths.order == expected


def test_the_budget_boundary_falls_inside_the_sweep_shapes():
    """The shapes above reach both sides of the budget, so the chunked test is not one-sided."""
    sides = {_scores_fit(batch, seq) for batch in BATCHES for seq in TOKEN_COUNTS}
    assert sides == {True, False}
    assert _scores_fit(1, 4096) and not _scores_fit(1, 8192)  # the 4096x1 and 8192x1 points of the row


@pytest.mark.parametrize("batch", BATCHES)
@pytest.mark.parametrize("seq", TOKEN_COUNTS)
def test_a_sliding_call_reaches_the_flash_entry_whatever_its_size(paths, batch, seq):
    """The windowed entry has no floor of its own: its own row rule (a row past the window) is what keeps a short row
    on FlexAttention or SDPA, and ``_windowed_flash_serves`` decides it."""
    _call(batch, seq, sliding=True)
    assert paths.order == ["sliding_flash_serves", "sliding_flash"]


@pytest.mark.parametrize("seq, served", [(1023, False), (1024, False), (1025, True), (2048, True)])
def test_a_row_at_or_under_the_window_never_takes_the_flash_entry(monkeypatch, gate_on, seq, served):
    mask = torch.ones(1, 1, seq, seq, dtype=torch.bool).tril()
    query = torch.empty(1, HEADS, seq, SLIDING_DIM, dtype=torch.bfloat16)
    key = torch.empty(1, KV_HEADS, seq, SLIDING_DIM, dtype=torch.bfloat16)
    monkeypatch.setattr(attention, "_window_flash_kernel", lambda: object())
    monkeypatch.setattr(attention, "window_documents", lambda *args: torch.zeros(2))
    assert (attention._windowed_flash_serves(query, key, key, mask, WINDOW) is not None) is served


def test_the_default_is_the_documented_one(gate_on):
    assert attention._FFPA_MIN_TOKENS == SHIPPED_FFPA_MIN_TOKENS
    assert attention.ffpa_min_tokens() == SHIPPED_FFPA_MIN_TOKENS


def test_an_override_moves_the_floor(monkeypatch, paths):
    monkeypatch.setenv("HALO_FFPA_MIN_TOKENS", "1024")
    _call(1, 1023, sliding=False)
    assert paths.order == ["matmul"]
    paths.order.clear()
    _call(1, 1024, sliding=False)
    assert paths.order == ["ffpa"]


def test_the_gate_switch_lifts_the_floor_and_the_budget_rule(monkeypatch, paths):
    monkeypatch.setenv("HALO_SHAPE_GATE", "0")
    assert attention.ffpa_min_tokens() == 0
    _call(1, 128, sliding=False)
    assert paths.order == ["ffpa"]
    paths.order.clear()
    paths.ffpa_result = None
    _call(1, 1024, sliding=False)  # within the budget, and the chunked kernel takes it as it did before the gate
    assert paths.order == ["ffpa", "chunked_serves", "chunked"]


def test_a_floor_of_zero_is_no_floor_and_a_malformed_one_is_the_default(monkeypatch, gate_on):
    monkeypatch.setenv("HALO_FFPA_MIN_TOKENS", "-5")
    assert attention.ffpa_min_tokens() == 0
    monkeypatch.setenv("HALO_FFPA_MIN_TOKENS", "abc")
    assert attention.ffpa_min_tokens() == SHIPPED_FFPA_MIN_TOKENS


def test_a_call_under_the_floor_runs_no_mask_analysis(monkeypatch, paths):
    """The point of the gate on a packed row: the dense mask is not read for its documents (a host sync and over a
    hundred launches per mask) when the call is under the floor."""
    mask = torch.ones(1, 1, 1024, 1024, dtype=torch.bool).tril().as_subclass(CudaLike)
    monkeypatch.setattr(attention, "causal_documents", lambda *args: paths.order.append("causal_documents"))
    _call(1, 1024, sliding=False, mask=mask)
    assert paths.order == ["matmul"]


def test_a_call_kept_below_says_so_once_per_shape(monkeypatch, paths, caplog):
    monkeypatch.setattr(attention, "is_global_main_process", lambda: True)
    monkeypatch.setattr(attention, "ffpa_attention_enabled", lambda: True)
    monkeypatch.setattr(attention, "is_hopper_gpu", lambda: True)
    attention._warned_gate.clear()
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        _call(1, 1024, sliding=False)
        _call(1, 1024, sliding=False)
        _call(1, 1023, sliding=False)
    messages = [r.getMessage() for r in caplog.records if "FFPA keeps the base path" in r.getMessage()]
    assert len(messages) == 2 and "1024 tokens" in messages[0] and "1023 tokens" in messages[1]
    assert "HALO_SHAPE_GATE=0" in messages[0]


def test_a_rank_that_is_not_main_and_a_gpu_that_is_not_hopper_say_nothing(monkeypatch, paths, caplog):
    attention._warned_gate.clear()
    monkeypatch.setattr(attention, "ffpa_attention_enabled", lambda: True)
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        monkeypatch.setattr(attention, "is_hopper_gpu", lambda: True)
        monkeypatch.setattr(attention, "is_global_main_process", lambda: False)
        _call(1, 1024, sliding=False)
        monkeypatch.setattr(attention, "is_hopper_gpu", lambda: False)
        monkeypatch.setattr(attention, "is_global_main_process", lambda: True)
        _call(1, 1023, sliding=False)
    assert not [r for r in caplog.records if "FFPA keeps" in r.getMessage()]


def test_a_call_over_the_floor_says_nothing(monkeypatch, paths, caplog):
    attention._warned_gate.clear()
    monkeypatch.setattr(attention, "is_global_main_process", lambda: True)
    monkeypatch.setattr(attention, "is_hopper_gpu", lambda: True)
    with caplog.at_level(logging.WARNING, logger=attention.logger.name):
        _call(1, 4096, sliding=False)
    assert not [r for r in caplog.records if "FFPA keeps" in r.getMessage()]


@pytest.mark.parametrize("batch", BATCHES)
def test_the_row_floor_stays_under_the_token_floor(monkeypatch, gate_on, batch):
    """With the token floor at its smallest, the row floor of 128 still sends a shorter row below FFPA."""
    monkeypatch.delenv("HALO_FFPA_TARGET", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    monkeypatch.setenv("HALO_FFPA_MIN_TOKENS", "0")
    monkeypatch.setattr(attention, "_chunked_global_serves", lambda *args: False)
    monkeypatch.setattr(attention, "_matmul_global_attention", lambda *args: torch.empty(0))  # the path below FFPA
    ffpa = install_ffpa_stub(monkeypatch)
    module = causal_attention(2, 1, GLOBAL_DIM, scaling=1.0)
    for seq, kernel_calls in ((127, 0), (128, 1)):
        ffpa.calls.clear()

        def tensor(heads: int) -> torch.Tensor:
            return torch.randn(batch, heads, seq, GLOBAL_DIM, dtype=torch.bfloat16).as_subclass(CudaLike)

        attention.flex_sliding_attention(module, tensor(2), tensor(1), tensor(1), None, scaling=1.0)
        assert len(ffpa.calls) == kernel_calls, f"{batch} row(s) of {seq} tokens"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
