"""The fused loss asks Liger for chunks of about ``HEAD_CHUNK_ROWS`` rows where Liger's own rule would cut smaller ones,
and leaves Liger's rule alone from the batch size where it already reaches that many."""

from types import SimpleNamespace

import pytest
import torch

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import HEAD_CHUNK_ROWS

VOCAB, HIDDEN = 131072, 2688


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _liger_chunks(rows: int, chunk_mem_const: int) -> tuple[int, int]:
    """``(chunk rows, chunk count)`` as ``fused_linear_cross_entropy_forward`` of liger-kernel 0.8.4 derives them."""
    inc_factor = _ceil_div(VOCAB, chunk_mem_const * HIDDEN)
    chunk = min(1 << (_ceil_div(rows, inc_factor) - 1).bit_length(), rows)
    return chunk, _ceil_div(rows, chunk)


def _asked_constant(monkeypatch, rows: int) -> int:
    seen = {}

    def fused_loss(hidden_states, lm_head_weight, labels, hidden_size, shift_labels=None, **kwargs):
        seen.update(kwargs, hidden_size=hidden_size)
        return torch.zeros(())

    monkeypatch.setattr(cross_entropy, "LigerForCausalLMLoss", fused_loss)
    model = SimpleNamespace(lm_head=SimpleNamespace(weight=torch.empty(VOCAB, HIDDEN, device="meta"), bias=None))
    transform = SimpleNamespace(scale_hidden=lambda hidden: hidden, logit_scale=None)
    hidden_states = torch.empty(1, rows, HIDDEN, device="meta")
    cross_entropy._fused_causal_lm_loss(model, transform, hidden_states, None, None, {})
    assert seen["hidden_size"] == HIDDEN
    return seen["chunk_mem_const"]


@pytest.mark.parametrize(
    ("rows", "chunks", "liger_chunks"),
    [(100, 1, 25), (1024, 2, 32), (2048, 2, 32), (3000, 3, 47), (4096, 4, 32), (8192, 8, 32), (16384, 16, 32)],
)
def test_short_rows_get_chunks_of_about_the_floor(monkeypatch, rows, chunks, liger_chunks):
    constant = _asked_constant(monkeypatch, rows)
    chunk, count = _liger_chunks(rows, constant)
    assert count == chunks and chunk <= HEAD_CHUNK_ROWS
    assert _liger_chunks(rows, 1)[1] == liger_chunks


@pytest.mark.parametrize("rows", [32768, 45056, 49152, 65536])
def test_long_rows_keep_ligers_own_chunk(monkeypatch, rows):
    assert _asked_constant(monkeypatch, rows) == 1
    assert _liger_chunks(rows, 1)[0] >= HEAD_CHUNK_ROWS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
