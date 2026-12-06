#!/usr/bin/env python
"""SMPO's padding-free forward scores a tiny Nemotron-H over the supervised positions alone (``logits_to_keep``) and
reports what the all-position forward does: the per-sequence log-probs, the token counts, the side statistics and the
gradient at the input embeddings, on the upstream head and on the Liger fused-loss forward the family's spec binds.

The Mamba conv and scan, attention and MoE run the CPU stand-ins the parity test of the flattened forward names
(``test_smpo_padding_free_nemotron_h_parity.py``), which this file does not repeat: both runs here take the same ones.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch

from halo.data.collators.smpo import DataCollatorForSMPO
from halo.model_loading.liger.cross_entropy import build_lce_forward
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference import smpo
from halo.trainers.preference.preference_rules import PROMPT_SKIP_ENV
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

PAD = 0
TOLERANCE = 1e-5
LAYERS = ["mamba", "moe", "attention", "mamba", "moe", "attention"]
CLIPPED = {"lower_clip_percentile": 0.1, "upper_clip_percentile": 0.9, "min_log_prob": -2.0}


@pytest.fixture(scope="module", autouse=True)
def _patched():
    apply_nemotron_h_patches()


def _model(fused_head: bool):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"], overrides={"layers_block_type": LAYERS}).eval()
    if fused_head:
        model.forward = MethodType(build_lce_forward(False, True), model)
    return model


def _batch(vocab: int, count: int = 4) -> dict[str, torch.Tensor]:
    """Pairs of unequal prompt, chosen and rejected lengths, through the SMPO collator."""
    generator = torch.Generator().manual_seed(3)

    def ids(low, high):
        length = int(torch.randint(low, high, (1,), generator=generator))
        return torch.randint(3, vocab, (length,), generator=generator)

    rows = [
        {
            "prompt_input_ids": ids(4, 10).tolist(),
            "chosen_input_ids": ids(2, 7).tolist(),
            "rejected_input_ids": ids(2, 7).tolist(),
        }
        for _ in range(count)
    ]
    return DataCollatorForSMPO(pad_token_id=PAD).torch_call(rows)


def _run(monkeypatch, model, batch, *, skip: bool, real_pairs=None, **clip):
    """``concatenated_forward``'s statistics, the logit rows the head built, the logps and counts the sequence means
    took, and the gradient at the embeddings of a loss over the chosen and rejected log-probs and both NLL terms."""
    monkeypatch.setenv(PROMPT_SKIP_ENV, "1" if skip else "0")
    seen, rows, embedded = [], [], []

    def keep_embeddings(_module, _inputs, out):
        out.retain_grad()
        embedded.append(out)

    mean = smpo.cp_global_mean
    monkeypatch.setattr(smpo, "cp_global_mean", lambda s, c, cp: (seen.append((s, c)), mean(s, c, cp))[1])
    handles = [
        model.register_forward_hook(lambda _m, _i, out: rows.append(out.logits.shape[1])),
        model.model.embeddings.register_forward_hook(keep_embeddings),
    ]
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, **clip)
    trainer._segment_markers = segment_markers_for(model.config)
    try:
        stats = trainer.concatenated_forward(model, dict(batch), real_pairs)
    finally:
        for handle in handles:
            handle.remove()
        monkeypatch.undo()
    loss = (
        stats["chosen_logps"].sum()
        - stats["rejected_logps"].sum()
        + stats["chosen_sft_loss"]
        + stats["rejected_sft_loss"]
    )
    loss.backward()
    return SimpleNamespace(stats=stats, logits_rows=rows[0], logps=seen[0], grad=embedded[0].grad)


@pytest.mark.parametrize("fused_head", [False, True], ids=["upstream head", "liger forward"])
@pytest.mark.parametrize("clip", [{}, CLIPPED], ids=["no clip", "clipped"])
def test_the_scored_positions_alone_give_the_all_position_numbers(monkeypatch, fused_head, clip):
    model = _model(fused_head)
    batch = _batch(model.config.vocab_size)
    full = _run(monkeypatch, model, batch, skip=False, **clip)
    kept = _run(monkeypatch, model, batch, skip=True, **clip)

    counts = full.logps[1]
    # Anti-vacuity: the prompt is most of the flat row, and the kept rows are the counted tokens exactly.
    assert kept.logits_rows == int(counts.sum()) < full.logits_rows * 0.7
    assert torch.equal(kept.logps[1], counts) and counts.min() > 0
    torch.testing.assert_close(kept.logps[0], full.logps[0], atol=TOLERANCE, rtol=TOLERANCE)
    assert kept.stats.keys() == full.stats.keys()
    for key in full.stats:
        torch.testing.assert_close(kept.stats[key], full.stats[key], atol=TOLERANCE, rtol=TOLERANCE, msg=key)
    torch.testing.assert_close(kept.grad, full.grad, atol=TOLERANCE, rtol=TOLERANCE)
    assert full.grad.abs().max() > 1e-4


def test_a_document_without_a_supervised_token_scores_as_before(monkeypatch):
    """``real_pairs=2`` masks the labels of the last two pairs: their four documents hold no supervised token."""
    model = _model(False)
    batch = _batch(model.config.vocab_size)
    full = _run(monkeypatch, model, batch, skip=False, real_pairs=2, **CLIPPED)
    kept = _run(monkeypatch, model, batch, skip=True, real_pairs=2, **CLIPPED)

    counts = full.logps[1]
    assert counts.tolist()[2:4] == [0, 0] and counts.tolist()[6:] == [0, 0] and counts.min() == 0
    assert kept.logits_rows == int(counts.sum())
    torch.testing.assert_close(kept.logps[0], full.logps[0], atol=TOLERANCE, rtol=TOLERANCE)
    for key in full.stats:
        torch.testing.assert_close(kept.stats[key], full.stats[key], atol=TOLERANCE, rtol=TOLERANCE, msg=key)
    torch.testing.assert_close(kept.grad, full.grad, atol=TOLERANCE, rtol=TOLERANCE)


def test_a_batch_with_no_supervised_token_at_all_scores_zero(monkeypatch):
    model = _model(False)
    batch = _batch(model.config.vocab_size)
    full = _run(monkeypatch, model, batch, skip=False, real_pairs=0)
    kept = _run(monkeypatch, model, batch, skip=True, real_pairs=0)

    assert kept.logits_rows == 0 < full.logits_rows
    for key in full.stats:
        torch.testing.assert_close(kept.stats[key], full.stats[key], atol=TOLERANCE, rtol=TOLERANCE, msg=key)
    assert not kept.grad.any() and not full.grad.any()


def test_a_forward_without_logits_to_keep_runs_every_position(monkeypatch):
    """The family's head decides: a model whose forward declares no ``logits_to_keep`` is called as before."""

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.embed, self.head = torch.nn.Embedding(40, 8), torch.nn.Linear(8, 40)

        def forward(self, input_ids, position_ids=None, use_cache=None, **_):
            return SimpleNamespace(logits=self.head(self.embed(input_ids)))

    batch = _batch(40)
    monkeypatch.setenv(PROMPT_SKIP_ENV, "1")
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True)
    trainer._segment_markers = smpo.SegmentMarkers()
    on = trainer.concatenated_forward(Policy(), batch)
    monkeypatch.setenv(PROMPT_SKIP_ENV, "0")
    off = trainer.concatenated_forward(Policy(), batch)
    for key in on:
        assert torch.equal(on[key], off[key]), key


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
