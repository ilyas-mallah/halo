#!/usr/bin/env python
"""``HALO_SMPO_PROMPT_SKIP`` on a tiny Gemma 4 (the conditional-generation class the row loads, softcapped head, MoE
layers, fp32): SMPO's padding-free forward with the lm_head over the scored positions only gives the per-sequence
log-probs, token counts, logged statistics and the gradient at the embeddings of the all-position forward, and builds
logit rows only for the counted tokens."""

from types import SimpleNamespace

import pytest
import torch

from halo.data.collators.smpo import DataCollatorForSMPO
from halo.models.segment_markers import segment_markers_for
from halo.trainers.preference import smpo
from halo.trainers.preference.preference_rules import PROMPT_SKIP_ENV
from tests.common.smpo_trainer import smpo_trainer
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

PAD = 0
TOLERANCE = 1e-5
CLIPPED = {"lower_clip_percentile": 0.1, "upper_clip_percentile": 0.9, "min_log_prob": -2.0}


def _gemma4():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"initializer_range": 0.2}).eval()
    model.set_experts_implementation("eager")
    model.config._attn_implementation = "sdpa"  # CPU: the flex kernels are CUDA; the document mask is the same
    model.config.get_text_config()._attn_implementation = "sdpa"
    assert model.config.get_text_config().final_logit_softcapping is not None
    return model


def _batch(vocab: int) -> dict[str, torch.Tensor]:
    """Four pairs whose prompts are longer than their replies, through the SMPO collator."""
    generator = torch.Generator().manual_seed(3)

    def ids(low, high):
        return torch.randint(
            3, vocab, (int(torch.randint(low, high, (1,), generator=generator)),), generator=generator
        )

    rows = [
        {
            "prompt_input_ids": ids(6, 12).tolist(),
            "chosen_input_ids": ids(2, 7).tolist(),
            "rejected_input_ids": ids(2, 7).tolist(),
        }
        for _ in range(4)
    ]
    return DataCollatorForSMPO(pad_token_id=PAD).torch_call(rows)


def _run(monkeypatch, model, batch, *, skip: bool, real_pairs=None, **clip):
    monkeypatch.setenv(PROMPT_SKIP_ENV, "1" if skip else "0")
    model.zero_grad(set_to_none=True)
    seen, rows, embedded = [], [], []

    def keep_embeddings(_module, _inputs, out):
        out.retain_grad()
        embedded.append(out)

    mean = smpo.cp_global_mean
    monkeypatch.setattr(smpo, "cp_global_mean", lambda s, c, cp: (seen.append((s, c)), mean(s, c, cp))[1])
    handles = [
        model.register_forward_hook(lambda _m, _i, out: rows.append(out.logits.shape[1])),
        model.get_input_embeddings().register_forward_hook(keep_embeddings),
    ]
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True, **clip)
    trainer._segment_markers = segment_markers_for(model.config)
    try:
        stats = trainer.concatenated_forward(model, dict(batch), real_pairs)
    finally:
        for handle in handles:
            handle.remove()
        monkeypatch.undo()
    loss = stats["chosen_logps"].sum() - stats["rejected_logps"].sum() + stats["chosen_sft_loss"]
    (loss + stats["rejected_sft_loss"]).backward()
    head = model.get_output_embeddings().weight.grad.clone()
    return SimpleNamespace(stats=stats, rows=rows[0], logps=seen[0], grad=embedded[0].grad, head=head)


@pytest.mark.parametrize("clip", [{}, CLIPPED], ids=["no clip", "clipped"])
def test_the_scored_positions_alone_give_the_all_position_numbers(monkeypatch, clip):
    model = _gemma4()
    batch = _batch(model.config.get_text_config().vocab_size)
    full = _run(monkeypatch, model, batch, skip=False, **clip)
    kept = _run(monkeypatch, model, batch, skip=True, **clip)

    counts = full.logps[1]
    # Anti-vacuity: the head built rows for the counted tokens only, and the prompt is most of the flat row.
    assert kept.rows == int(counts.sum()) < full.rows * 0.6 and counts.min() > 0
    assert torch.equal(kept.logps[1], counts)
    torch.testing.assert_close(kept.logps[0], full.logps[0], atol=TOLERANCE, rtol=TOLERANCE)
    assert kept.stats.keys() == full.stats.keys()
    for key in full.stats:
        torch.testing.assert_close(kept.stats[key], full.stats[key], atol=TOLERANCE, rtol=TOLERANCE, msg=key)
    torch.testing.assert_close(kept.grad, full.grad, atol=TOLERANCE, rtol=TOLERANCE)
    torch.testing.assert_close(kept.head, full.head, atol=TOLERANCE, rtol=TOLERANCE)
    assert full.grad.abs().max() > 1e-4


def test_pairs_without_a_supervised_token_score_as_before(monkeypatch):
    """``real_pairs=2``: the last two pairs' four documents hold no supervised token."""
    model = _gemma4()
    batch = _batch(model.config.get_text_config().vocab_size)
    full = _run(monkeypatch, model, batch, skip=False, real_pairs=2, **CLIPPED)
    kept = _run(monkeypatch, model, batch, skip=True, real_pairs=2, **CLIPPED)

    assert full.logps[1].tolist()[2:4] == [0, 0] and kept.rows == int(full.logps[1].sum())
    for key in full.stats:
        torch.testing.assert_close(kept.stats[key], full.stats[key], atol=TOLERANCE, rtol=TOLERANCE, msg=key)
    torch.testing.assert_close(kept.grad, full.grad, atol=TOLERANCE, rtol=TOLERANCE)


def test_unset_scores_every_position(monkeypatch):
    """Off by default: an unset switch builds the logit row of every flat position."""
    model = _gemma4()
    batch = _batch(model.config.get_text_config().vocab_size)
    monkeypatch.delenv(PROMPT_SKIP_ENV, raising=False)
    rows = []
    handle = model.register_forward_hook(lambda _m, _i, out: rows.append(out.logits.shape[1]))
    trainer = smpo_trainer(pad_token_id=PAD, padding_free=True)
    trainer._segment_markers = segment_markers_for(model.config)
    with torch.no_grad():
        trainer.concatenated_forward(model, dict(batch))
    handle.remove()
    assert rows == [int(batch["chosen_attention_mask"].sum() + batch["rejected_attention_mask"].sum())]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
