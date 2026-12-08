#!/usr/bin/env python
"""A packed GRPO micro-batch on a flash backend hands attention the varlen set built once on the host: the set equals
what transformers derives in every layer, the layers derive nothing, and the scores and gradients stay bit equal."""

import pytest
import torch

from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.common.length_deal import ragged_round, scoring_host, single_process_accelerator, stacked, tiny_llama
from tests.common.packed_flash_varlen import VARLEN_KEYS, assert_transformers_derivation, install_reference_flash

_VOCAB = 64
_FLASH = ("flash_attention_2", "flash_attention_3", "flash_attention_4")


def _host(attn_implementation: str):
    host = scoring_host(tiny_llama(_VOCAB, 0), None, chunks=4, accelerator=single_process_accelerator())
    host.model.config._attn_implementation = attn_implementation
    host._packs_microbatches = True
    host.pad_token_id = 0
    return host


def _run(attn_implementation: str):
    """Logps, entropies and gradients of one packed scoring call, with the kernel arguments and derivation counts."""
    host = _host(attn_implementation)
    kernels, counts = install_reference_flash(attn_implementation=attn_implementation)
    ids, mask, keep = stacked(ragged_round([3, 1, 5, 2, 4, 1, 3], [4, 2, 1, 5, 3, 1, 6], vocab=_VOCAB, seed=3))
    logps, entropies, _ = host._get_per_token_logps_and_entropies(host.model, ids, mask, keep, compute_entropy=True)
    (logps * mask[:, -keep:]).sum().backward()
    grads = [p.grad.clone() for p in host.model.parameters() if p.grad is not None]
    calls = [(call[1], call[2], int(call[3]), int(call[4]), call[5:]) for call in kernels.calls]
    return (logps, entropies, grads), calls, dict(counts)


@pytest.mark.parametrize(
    ("attn_implementation", "switch", "expected"),
    [(impl, None, True) for impl in _FLASH]
    + [
        ("sdpa", None, False),
        ("eager", None, False),
        ("flash_attention_3", "0", False),
        ("flash_attention_3", "off", False),
    ],
)
def test_the_marker_is_on_under_flash_and_the_switch(monkeypatch, attn_implementation, switch, expected):
    if switch is not None:
        monkeypatch.setenv("HALO_PACKED_VARLEN_SET", switch)
    host = _host(attn_implementation)
    assert host._packed_markers(host.model.config) == SegmentMarkers(cu_seq_lens=expected)


@pytest.mark.parametrize("seed", range(3))
def test_the_built_set_is_what_transformers_derives(seed):
    gen = torch.Generator().manual_seed(seed)
    lengths = torch.randint(1, 601, (8,), generator=gen).tolist()
    ids = torch.randint(1, _VOCAB, (8, max(lengths)), generator=gen)
    spans = [(0, length) for length in lengths]
    rows = build_packed_rows(ids, spans, [1] * 8, SegmentMarkers(cu_seq_lens=True))
    assert set(rows.kwargs) == set(VARLEN_KEYS)
    assert_transformers_derivation(rows.kwargs, rows.position_ids)
    one = build_packed_rows(ids, spans[:1], [1], SegmentMarkers(cu_seq_lens=True))
    assert one.kwargs == {}


@pytest.mark.parametrize("attn_implementation", _FLASH)
def test_the_set_changes_no_bit_and_no_kernel_argument(monkeypatch, attn_implementation):
    monkeypatch.setenv("HALO_PACKED_VARLEN_SET", "0")
    (off_logps, off_entropies, off_grads), off_calls, off_counts = _run(attn_implementation)
    monkeypatch.delenv("HALO_PACKED_VARLEN_SET")
    (on_logps, on_entropies, on_grads), on_calls, on_counts = _run(attn_implementation)
    assert off_counts["_is_packed_sequence"] > 0 and off_counts["_prepare_from_posids"] > 0
    assert on_counts["_is_packed_sequence"] == 0 and on_counts["_prepare_from_posids"] == 0
    assert on_calls == off_calls and on_calls
    assert torch.equal(on_logps, off_logps) and torch.equal(on_entropies, off_entropies)
    assert len(on_grads) == len(off_grads)
    assert all(torch.equal(on, off) for on, off in zip(on_grads, off_grads, strict=True))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
