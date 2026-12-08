"""The unpadded offline GRPO step hands the model its varlen set once, built from the spans the host holds, in place of
every attention layer deriving it from ``position_ids`` (about 3 host syncs a layer): same values, bitwise same step."""

import logging

import pytest
import torch
from transformers.integrations import flash_attention as flash_integration

from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo import logprob_scoring, packed_forward
from halo.trainers.grpo.offline.unpadded_rows import MIN_SHARE_ENV, UNPADDED_ENV
from halo.trainers.grpo.packed_forward import VARLEN_ONCE_ENV, build_packed_rows, varlen_once_markers
from tests.common.packed_flash_varlen import assert_transformers_derivation, install_reference_flash
from tests.cpu.grpo.test_offline_grpo_unpadded import _batch, _model, _trainer

FLASH = "flash_attention_2"
ATTENTION_CALL = flash_integration._flash_attention_forward


def _packed(lengths):
    ids = torch.arange(1, 1 + max(lengths) * len(lengths)).view(len(lengths), -1)
    spans = [(0, n) for n in lengths]
    return build_packed_rows(ids, spans, [1] * len(lengths), SegmentMarkers(cu_seq_lens=True))


@pytest.mark.parametrize("lengths", [[7], [3, 5], [4, 1, 9, 2, 6, 8, 3, 5], [2] * 8])
def test_the_set_equals_what_transformers_derives_from_position_ids(lengths):
    rows = _packed(lengths)
    assert_transformers_derivation(rows.kwargs, rows.position_ids)
    if len(lengths) > 1:
        assert rows.kwargs["cu_seq_lens_q"].tolist() == [0, *torch.tensor(lengths).cumsum(0).tolist()]
        assert rows.kwargs["max_length_q"] == max(lengths) and type(rows.kwargs["max_length_q"]) is int


def test_random_packed_rows_agree_with_the_derivation():
    generator = torch.Generator().manual_seed(3)
    for _ in range(20):
        lengths = torch.randint(2, 40, (int(torch.randint(2, 9, (1,), generator=generator)),), generator=generator)
        rows = _packed(lengths.tolist())
        assert_transformers_derivation(rows.kwargs, rows.position_ids)


def _run(monkeypatch, once: str, attn: str = FLASH):
    monkeypatch.setenv(UNPADDED_ENV, "1")
    monkeypatch.setenv(MIN_SHARE_ENV, "0.1")
    monkeypatch.setenv(VARLEN_ONCE_ENV, once)
    model = _model(torch.float64)
    model.config._attn_implementation = attn
    trainer = _trainer(model, "dapo")
    kernels, derivations = install_reference_flash(attn_implementation=attn)
    handed = []

    def spy(*args, **kwargs):
        handed.append({key: kwargs.get(key) for key in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q")})
        return ATTENTION_CALL(*args, **kwargs)

    monkeypatch.setattr(flash_integration, "_flash_attention_forward", spy)
    loss = trainer._compute_loss_inner(model, _batch(), normalizer=None)
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in model.parameters()], kernels.calls, dict(derivations), handed


def test_the_step_is_bitwise_the_same_with_the_flag_on_and_off(monkeypatch):
    off = _run(monkeypatch, "0")
    on = _run(monkeypatch, "1")
    assert torch.equal(on[0], off[0])
    assert all(torch.equal(a, b) for a, b in zip(on[1], off[1], strict=True))
    assert on[2] == off[2] and on[2], "the kernels see the same cu_seqlens and max length"
    assert off[3]["_is_packed_sequence"] > 0 and off[3]["_prepare_from_posids"] > 0
    assert on[3]["_is_packed_sequence"] == 0 and on[3]["_prepare_from_posids"] == 0


def test_every_layer_gets_the_set_from_kwargs_only_with_the_flag_on(monkeypatch):
    on, off = _run(monkeypatch, "1")[4], _run(monkeypatch, "0")[4]
    assert on and all(h["cu_seq_lens_q"] is not None and type(h["max_length_q"]) is int for h in on)
    assert all(h["cu_seq_lens_q"] is None for h in off)
    assert len({tuple(h["cu_seq_lens_q"].tolist()) for h in on}) == 1, "one tensor set for the whole forward"


def test_default_on_at_the_unpadded_path_and_off_elsewhere(monkeypatch, caplog):
    monkeypatch.delenv(VARLEN_ONCE_ENV, raising=False)
    config = _model(torch.float32).config
    config._attn_implementation = FLASH
    assert varlen_once_markers(SegmentMarkers(), config).cu_seq_lens
    monkeypatch.setenv(VARLEN_ONCE_ENV, "0")
    assert not varlen_once_markers(SegmentMarkers(), config).cu_seq_lens
    # Only the unpadded step asks: a packed micro-batch (``_packs_microbatches``) keeps the family's own markers.
    monkeypatch.delenv(VARLEN_ONCE_ENV)
    for unpadded in (False, True):
        model = _model(torch.float64)
        model.config._attn_implementation = FLASH
        trainer = _trainer(model, "dapo")
        trainer._scores_unpadded, trainer._packs_microbatches = unpadded, not unpadded
        built = []
        original = logprob_scoring.build_packed_rows
        monkeypatch.setattr(
            logprob_scoring, "build_packed_rows", lambda *args, _o=original: built.append(args[3]) or _o(*args)
        )
        install_reference_flash(attn_implementation=FLASH)
        monkeypatch.setenv(UNPADDED_ENV, "1" if unpadded else "0")
        trainer._compute_loss_inner(model, _batch(), normalizer=None)
        assert [markers.cu_seq_lens for markers in built] == [unpadded]
        monkeypatch.setattr(logprob_scoring, "build_packed_rows", original)


def test_a_backend_that_reads_no_kwargs_is_refused_once_and_keeps_its_markers(monkeypatch, caplog):
    monkeypatch.delenv(VARLEN_ONCE_ENV, raising=False)
    config = _model(torch.float32).config
    config._attn_implementation = "sdpa"
    packed_forward._not_taken.clear()
    with caplog.at_level(logging.WARNING, logger=packed_forward.logger.name):
        assert varlen_once_markers(SegmentMarkers(), config) == SegmentMarkers()
        assert varlen_once_markers(SegmentMarkers(), config) == SegmentMarkers()
    taken = f"{VARLEN_ONCE_ENV} is not taken: attn_implementation='sdpa' reads no varlen kwargs."
    assert [r.getMessage() for r in caplog.records].count(taken) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
