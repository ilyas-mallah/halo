#!/usr/bin/env python
"""``HALO_OFFLINE_GRPO_PACK_COLUMN_POSITIONS``: a packed offline-GRPO row keeps the column positions of its padded row, so
the bf16 RoPE tables of the packed and the padded forward are the same values and their step-1 losses agree closer."""

import pytest
import torch

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.kernels import head_logprobs
from halo.kernels.head_logprobs import chunked_head_logprobs, logits_rounded_to_bf16
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.models.segment_markers import SegmentMarkers
from halo.trainers.grpo.offline.offline_rules import (
    PACK_BF16_LOGITS_ENV,
    PACK_COLUMN_POSITIONS_ENV,
    packs_column_positions,
)
from halo.trainers.grpo.packed_forward import build_packed_rows
from tests.common.offline_grpo import ROW_POSITION_FAMILIES
from tests.common.tiny_models import tiny_family_model
from tests.cpu.grpo.test_offline_grpo_fa4_pack import ROWS, _batch, _run, _trainer, fa4_calls  # noqa: F401


def test_the_switch_is_off_unless_the_environment_sets_it(tmp_path, monkeypatch):
    monkeypatch.delenv(PACK_COLUMN_POSITIONS_ENV, raising=False)
    trainer, model, _ = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    assert trainer._pack_fa4_rows and not trainer._packs_column_positions
    monkeypatch.setenv(PACK_COLUMN_POSITIONS_ENV, "1")
    trainer, _, _ = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    assert trainer._packs_column_positions


def test_a_family_that_reads_the_row_index_refuses_the_switch(monkeypatch):
    family, overrides, _, _ = ROW_POSITION_FAMILIES["mistral4"]
    model = tiny_family_model(family, overrides=overrides)
    monkeypatch.setenv(PACK_COLUMN_POSITIONS_ENV, "1")
    with pytest.raises(ValueError, match="row index"):
        packs_column_positions(model)


def test_column_positions_replace_the_restarted_ones_and_leave_the_document_markers():
    ids = torch.arange(24).reshape(3, 8)
    spans, widths = [(2, 8), (0, 5), (3, 8)], [2, 1, 2]
    markers = SegmentMarkers(cu_seq_lens=True)
    restarted = build_packed_rows(ids, spans, widths, markers)
    columns = build_packed_rows(ids, spans, widths, markers, column_positions=True)
    assert restarted.position_ids.tolist() == [[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]
    assert columns.position_ids.tolist() == [[2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 3, 4, 5, 6, 7]]
    assert torch.equal(columns.input_ids, restarted.input_ids) and torch.equal(
        columns.hidden_index, restarted.hidden_index
    )
    assert columns.kwargs.keys() == restarted.kwargs.keys()
    assert all(
        torch.as_tensor(columns.kwargs[key]).equal(torch.as_tensor(restarted.kwargs[key])) for key in restarted.kwargs
    )
    assert restarted.kwargs, "the markers came out empty, so the comparison above proves nothing"


def _rope_positions(model, run):
    seen = []
    handle = model.model.rotary_emb.register_forward_pre_hook(lambda _module, args: seen.append(args[1].clone()))
    try:
        run()
    finally:
        handle.remove()
    return seen[0]


def test_the_packed_forward_reads_the_positions_the_padded_forward_reads(tmp_path, fa4_calls, monkeypatch):  # noqa: F811
    monkeypatch.setenv(PACK_COLUMN_POSITIONS_ENV, "1")
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    model.train()
    batch = _batch(tokenizer)
    mask = torch.cat([batch["prompt_attention_mask"], batch["completion_attention_mask"]], dim=1).bool()
    padded = _rope_positions(model, lambda: _run(trainer, model, batch, pack=False))
    packed = _rope_positions(model, lambda: _run(trainer, model, batch, pack=True))
    assert torch.equal(packed[0], torch.cat([padded[0][row_mask] for row_mask in mask]))
    assert int(packed.max()) == mask.size(1) - 1
    assert fa4_calls[-1][0] == "varlen" and fa4_calls[-1][1] == tuple(
        prompt + completion for prompt, completion in ROWS
    )


def _scored_batch(model, tokenizer, seed):
    """Rows whose completions are partly the model's own samples, so their probabilities spread from 1/V to near 1 as an
    off-policy rollout set's do, in groups of two with opposite advantages."""
    generator = torch.Generator().manual_seed(seed)
    features = []
    for row, (prompt, completion) in enumerate(ROWS):
        tokens = torch.randint(3, len(tokenizer), (prompt + completion,), generator=generator)
        with torch.no_grad():
            logits = model(input_ids=tokens[None]).logits[0].float()
        own = torch.multinomial(torch.softmax(logits[prompt - 1 : -1] / 0.7, -1), 1, generator=generator)[:, 0]
        keep = torch.rand(completion, generator=generator) < 0.4
        tokens[prompt:] = torch.where(keep, own, tokens[prompt:])
        features.append(
            {
                "prompt_input_ids": tokens[:prompt].tolist(),
                "completion_input_ids": tokens[prompt:].tolist(),
                "group_id": row // 2,
                "group_size": 2,
                "advantage": (1.0 if row % 2 == 0 else -1.0) * (0.5 + 0.1 * (row // 2)),
            }
        )
    return OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)(features)


def test_column_positions_cut_the_bf16_step_one_loss_shift(tmp_path, fa4_calls, monkeypatch):  # noqa: F811
    """The padded base scores bf16 logits in fp32 (TRL's fused kernel on CUDA, a hook here). In bf16 the shift between
    it and the packed forward is the rounding of RoPE tables read at other positions: the restarted rows shift the loss
    several times what the column positions do."""
    monkeypatch.setenv(PACK_COLUMN_POSITIONS_ENV, "1")
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    rotary = [(module, module.inv_freq.clone()) for module in model.modules() if hasattr(module, "inv_freq")]
    model.to(torch.bfloat16)
    for module, inv_freq in rotary:  # the rotary tables are computed from fp32 frequencies
        module.inv_freq = inv_freq.float()
    with torch.no_grad():
        model.lm_head.weight.mul_(12)
    trainer.min_log_prob = model.min_log_prob = -0.5
    trainer.args.policy_gradient_formulation = "prob_weighted"
    model.train()
    shifts = {"restarted": [], "columns": []}
    for seed in range(4):
        batch = _scored_batch(model, tokenizer, seed)
        hook = model.lm_head.register_forward_hook(lambda _module, _inputs, output: output.float())
        try:
            with torch.no_grad():
                trainer._pack_fa4_rows = False
                base = float(trainer.compute_loss(model, batch))
        finally:
            hook.remove()
        for name, columns in (("restarted", False), ("columns", True)):
            trainer._packs_column_positions = columns
            with torch.no_grad():
                trainer._pack_fa4_rows = True
                shifts[name].append(float(trainer.compute_loss(model, batch)) - base)
    rms = {name: (sum(s * s for s in values) / len(values)) ** 0.5 for name, values in shifts.items()}
    assert rms["restarted"] > 1e-4, rms
    assert rms["columns"] < rms["restarted"] / 3, rms


def test_the_bf16_logits_switch_is_off_unless_set_and_rounds_the_head_logits(tmp_path, monkeypatch):
    monkeypatch.delenv(PACK_BF16_LOGITS_ENV, raising=False)
    trainer, _, _ = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    assert not trainer._packs_bf16_logits
    monkeypatch.setenv(PACK_BF16_LOGITS_ENV, "1")
    trainer, _, _ = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    assert trainer._packs_bf16_logits
    hidden, weight, targets = torch.randn(5, 16), torch.randn(40, 16), torch.randint(0, 40, (5,))
    plain, _ = chunked_head_logprobs(hidden, weight, targets, None, 1.0)
    with logits_rounded_to_bf16(True):
        rounded, _ = chunked_head_logprobs(hidden, weight, targets, None, 1.0)
    expected = torch.log_softmax((hidden @ weight.t()).to(torch.bfloat16).float(), -1).gather(1, targets[:, None])[
        :, 0
    ]
    torch.testing.assert_close(rounded, expected, rtol=0, atol=1e-6)
    assert (plain - rounded).abs().max() > 1e-4
    assert not head_logprobs._round_logits_to_bf16


def test_packed_column_positions_and_bf16_logits_score_what_the_padded_forward_scores(tmp_path, fa4_calls):  # noqa: F811
    """On the bf16 tiny model the padded base (bf16 logits read in fp32, as TRL's kernel does) and the packed head agree
    to the bf16 tolerance of the logits once positions and logit rounding match; each switch alone leaves them apart."""
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    rotary = [(module, module.inv_freq.clone()) for module in model.modules() if hasattr(module, "inv_freq")]
    model.to(torch.bfloat16)
    for module, inv_freq in rotary:
        module.inv_freq = inv_freq.float()
    with torch.no_grad():
        model.lm_head.weight.mul_(12)
    model.train()
    batch = _scored_batch(model, tokenizer, 3)
    ids, mask, keep = trainer._joined_rows(batch)
    scored = batch["completion_attention_mask"].bool()
    hook = model.lm_head.register_forward_hook(lambda _module, _inputs, output: output.float())
    try:
        with torch.no_grad():
            padded = trainer._get_per_token_logps(model, ids, mask, keep).float()
    finally:
        hook.remove()
    gaps = {}
    for name, (columns, rounded) in {"none": (False, False), "positions": (True, False), "both": (True, True)}.items():
        trainer._packs_column_positions, trainer._packs_bf16_logits = columns, rounded
        with torch.no_grad():
            packed, _ = trainer._chunked_completion_logps(model, ids, mask, keep, pack_fa4_rows=True)
        gaps[name] = float((packed.float() - padded)[scored].abs().max())
    assert gaps["both"] < 1e-4, gaps
    assert gaps["positions"] > 10 * gaps["both"] and gaps["none"] > 10 * gaps["both"], gaps


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
