#!/usr/bin/env python
"""Offline GRPO packs a micro-batch's rows into one FA4 varlen call: the gate admits gpt-oss and every family
``reject_unpackable_model`` admits, refuses each cause by name, and the packed forward trains as the padded
full-logits forward of the ``gpt-oss-20b-offline-grpo-ep8`` row does (the row config leaves the chunked head off)."""

import math
from types import SimpleNamespace

import pytest
import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.attention.gpt_oss_sinks import SINKS_POLICY_ATTR, SinksPolicy
from halo.trainers.grpo import logprob_scoring
from halo.trainers.grpo.offline import offline_rules
from halo.trainers.grpo.offline.offline_rules import PACK_ROWS_ENV, fa4_pack_refusal, packs_fa4_rows
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import (
    ROW_POSITION_FAMILIES,
    make_offline_tokenizer,
    mixed_length_groups,
    offline_grpo_config,
)
from tests.common.tiny_models import TINY_DENSE_ATTENTION_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

FA4 = "flash_attention_4"
# Two rows reach past the tiny model's 64-token window; the batch holds eight rows of unequal prompt and completion.
ROWS = ((70, 10), (6, 4), (40, 30), (12, 4), (37, 5), (11, 3), (25, 4), (9, 2))
LAYERS = 4


# The log-prob head and the loss run in fp32 whatever the model's dtype, so an fp64 model still agrees only to about
# 1e-6 of a gradient's own scale between two orders of summation.
_LOSS_ATOL = 1e-5
_GRAD_SCALE_TOL = 1e-5


def _assert_grad_close(got, want, name):
    torch.testing.assert_close(got, want, rtol=0, atol=_GRAD_SCALE_TOL * float(want.abs().max()) + 1e-12, msg=name)


def _stamp(model, policy):
    setattr(model, SINKS_POLICY_ATTR, policy)
    return model


def _gpt_oss(attn=FA4, policy=SinksPolicy.NEUTRALIZED, **overrides):
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"], overrides=overrides or None)
    model.config._attn_implementation = attn
    return _stamp(model, policy)


def _args(**overrides):
    return SimpleNamespace(**({"per_device_train_batch_size": 8, "disable_dropout": True} | overrides))


def _parallelism(**overrides):
    return SimpleNamespace(**({"is_cp_mode": False, "is_pp_mode": False, "requires_rdma": False} | overrides))


def test_the_row_config_of_the_kit_is_admitted_for_gpt_oss():
    """EP8 on one node, batch 8, dropout off, FA4, sinks reset: the gpt-oss-20b-offline-grpo-ep8 row."""
    assert fa4_pack_refusal(_args(), _parallelism(), _gpt_oss()) is None
    assert packs_fa4_rows(_args(), _parallelism(), _gpt_oss())


def test_live_and_trainable_sinks_are_admitted_on_fa4():
    for policy in (SinksPolicy.LIVE, SinksPolicy.TRAINABLE):
        assert fa4_pack_refusal(_args(), _parallelism(), _gpt_oss(policy=policy)) is None


_CAUSES = {
    "batch one": ({"args": {"per_device_train_batch_size": 1}}, "holds no rows to merge"),
    "dropout": ({"args": {"disable_dropout": False}}, "dropout masks"),
    "cp": ({"parallelism": {"is_cp_mode": True}}, "context and pipeline parallelism"),
    "pp": ({"parallelism": {"is_pp_mode": True}}, "context and pipeline parallelism"),
    "rdma": ({"parallelism": {"requires_rdma": True}}, "spans NVLink domains"),
    "sdpa": ({"attn": "sdpa"}, "only flash_attention_4"),
    "fa3": ({"attn": "flash_attention_3"}, "only flash_attention_4"),
    "dynamic rope": ({"rope": {"rope_type": "dynamic", "factor": 2.0}}, "chosen by sequence length"),
    "longrope": ({"rope": {"rope_type": "longrope"}}, "chosen by sequence length"),
}


@pytest.mark.parametrize("case", _CAUSES, ids=list(_CAUSES))
def test_each_cause_is_refused_by_name(case):
    change, why = _CAUSES[case]
    model = _gpt_oss(attn=change.get("attn", FA4))
    if "rope" in change:
        model.config.rope_parameters = change["rope"]
    refusal = fa4_pack_refusal(_args(**change.get("args", {})), _parallelism(**change.get("parallelism", {})), model)
    assert refusal is not None and why in refusal
    assert not packs_fa4_rows(_args(**change.get("args", {})), _parallelism(**change.get("parallelism", {})), model)


def test_a_family_whose_rows_would_cross_documents_or_misread_positions_is_refused():
    for name, why in (("deepseek_v4", "row index"), ("glm5_next", "receive no document boundary")):
        model = tiny_family_model(TINY_MOE_FAMILIES[name])
        model.config.get_text_config()._attn_implementation = FA4
        refusal = fa4_pack_refusal(_args(), _parallelism(), model)
        assert refusal is not None and why in refusal, (name, refusal)


def test_the_families_the_packed_rules_admit_pass_the_gate_on_fa4():
    for family in (TINY_DENSE_ATTENTION_FAMILIES["llama"], TINY_MOE_FAMILIES["qwen3_moe"]):
        model = tiny_family_model(family)
        model.config.get_text_config()._attn_implementation = FA4
        assert fa4_pack_refusal(_args(), _parallelism(), model) is None


def test_mistral4_keeps_the_gate_the_pack_rows_lever_gave_it():
    family, overrides, _, _ = ROW_POSITION_FAMILIES["mistral4"]
    model = tiny_family_model(family, overrides=overrides)
    model.config.get_text_config()._attn_implementation = FA4
    assert fa4_pack_refusal(_args(), _parallelism(), model) is None
    model.config.get_text_config().rope_parameters = {"rope_type": "dynamic"}
    assert "chosen by sequence length" in fa4_pack_refusal(_args(), _parallelism(), model)


def test_the_environment_switch_turns_packing_off_or_demands_it(monkeypatch):
    model = _gpt_oss()
    monkeypatch.setenv(PACK_ROWS_ENV, "0")
    assert not packs_fa4_rows(_args(), _parallelism(), model)
    monkeypatch.setenv(PACK_ROWS_ENV, "1")
    assert packs_fa4_rows(_args(), _parallelism(), model)
    with pytest.raises(ValueError, match="asks for packed rows, and this run cannot take them: .*holds no rows"):
        packs_fa4_rows(_args(per_device_train_batch_size=1), _parallelism(), model)
    monkeypatch.setenv(PACK_ROWS_ENV, "yes please")
    with pytest.raises(ValueError, match="is not one of"):
        packs_fa4_rows(_args(), _parallelism(), model)


def _sink_attention(q, k, v, *, causal, softmax_scale, window_size=(-1, -1), learnable_sink=None):
    """One document's attention as the FA4 kernel defines it: GQA, causal, a left window, and a sink logit joining
    every softmax row (a dtype-min sink adds no mass)."""
    heads, kv_heads = q.size(1), k.size(1)
    k, v = k.repeat_interleave(heads // kv_heads, 1), v.repeat_interleave(heads // kv_heads, 1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * softmax_scale
    length = q.size(0)
    rows, cols = torch.arange(length)[:, None], torch.arange(length)[None, :]
    allowed = cols <= rows if causal else torch.ones(length, length, dtype=torch.bool)
    left = window_size[0]
    if left >= 0:
        allowed = allowed & (cols >= rows - left)
    scores = scores.masked_fill(~allowed, -math.inf)
    if learnable_sink is not None:
        scores = torch.cat([scores, learnable_sink.to(scores.dtype).view(-1, 1, 1).expand(heads, length, 1)], dim=-1)
    probs = torch.softmax(scores, dim=-1)
    if learnable_sink is not None:
        probs = probs[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, v)


@pytest.fixture
def fa4_calls(monkeypatch):
    """transformers' own dense, unpadding and varlen dispatch, with only the CUDA entry points replaced by a
    reference of FA4's signature, so the real window and sink arguments flow through ``_process_flash_attention_kwargs``."""
    calls = []

    def dense(q, k, v, *, causal, softmax_scale, window_size=(-1, -1), learnable_sink=None):
        calls.append(("dense", (q.size(1),) * q.size(0)))
        return torch.stack(
            [
                _sink_attention(
                    a,
                    b,
                    c,
                    causal=causal,
                    softmax_scale=softmax_scale,
                    window_size=window_size,
                    learnable_sink=learnable_sink,
                )
                for a, b, c in zip(q, k, v, strict=True)
            ]
        )

    def varlen(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        *,
        causal,
        softmax_scale,
        window_size=(-1, -1),
        learnable_sink=None,
    ):
        assert cu_seqlens_q.dtype == torch.int32 and torch.equal(cu_seqlens_q, cu_seqlens_k)
        lengths = cu_seqlens_q.diff().tolist()
        assert int(max_seqlen_q) == int(max_seqlen_k) == max(lengths)
        calls.append(("varlen", tuple(lengths)))
        parts = zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True)
        return torch.cat(
            [
                _sink_attention(
                    a,
                    b,
                    c,
                    causal=causal,
                    softmax_scale=softmax_scale,
                    window_size=window_size,
                    learnable_sink=learnable_sink,
                )
                for a, b, c in parts
            ]
        )

    def import_flash(implementation, *args, **kwargs):
        assert implementation == FA4
        process = flash_utils._lazy_define_process_function(varlen)
        return (dense, varlen, None, flash_utils._pad_input, flash_utils._unpad_input), (process, None)

    monkeypatch.setattr(flash_utils, "lazy_import_flash_attention", import_flash)
    return calls


def _batch(tokenizer, rows=ROWS):
    generator = torch.Generator().manual_seed(7)
    features = []
    for row, (prompt, completion) in enumerate(rows):
        tokens = torch.randint(3, len(tokenizer), (prompt + completion,), generator=generator).tolist()
        features.append(
            {
                "prompt_input_ids": tokens[:prompt],
                "completion_input_ids": tokens[prompt:],
                "group_id": row // 2,
                "group_size": 2,
                "advantage": 1.0 if row % 2 == 0 else -1.0,
            }
        )
    return OfflineGRPODataCollatorWithPadding(pad_token_id=tokenizer.pad_token_id)(features)


def _trainer(tmp_path, policy, rows=ROWS):
    """The kit row's trainer: DAPO, no KL, per-device batch 8, ``use_chunked_grpo_logprobs`` off, FA4 on a gpt-oss."""
    torch.manual_seed(0)
    tokenizer = make_offline_tokenizer()
    model = tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"], tokenizer, overrides={"num_hidden_layers": LAYERS})
    model = model.to(torch.float64)
    model.set_experts_implementation("eager")
    model.config._attn_implementation = FA4
    _stamp(model, policy)
    with torch.no_grad():
        for module in model.modules():
            sinks = getattr(module, "sinks", None)
            if isinstance(sinks, torch.Tensor):
                sinks.copy_(
                    torch.full_like(sinks, torch.finfo(sinks.dtype).min)
                ) if policy is SinksPolicy.NEUTRALIZED else sinks.copy_(torch.randn_like(sinks))
    args = offline_grpo_config(
        str(tmp_path),
        steps=1,
        save_steps=1,
        seed=0,
        kl_beta=0,
        evaluate=False,
        save=False,
        use_cpu=True,
        bf16=False,
        per_device_train_batch_size=len(rows),
        loss_type="dapo",
        use_chunked_grpo_logprobs=False,
        gradient_checkpointing=False,
        sequence_length=128,
    )
    trainer = OfflineGRPOTrainer(
        model=model,
        args=args,
        train_dataset=mixed_length_groups(8),
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(use_grouped_gemm=False),
        moe_balancing="none",
        resume_checkpoint=None,
    )
    return trainer, model, tokenizer


def _run(trainer, model, batch, pack):
    trainer._pack_fa4_rows = pack
    model.zero_grad(set_to_none=True)
    loss = trainer.compute_loss(model, batch)
    loss.backward()
    return loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("policy", [SinksPolicy.NEUTRALIZED, SinksPolicy.LIVE], ids=["reset sinks", "live sinks"])
def test_the_packed_forward_trains_as_the_padded_full_logits_forward_of_the_row_does(
    tmp_path, fa4_calls, record_property, policy
):
    trainer, model, tokenizer = _trainer(tmp_path, policy)
    assert trainer._pack_fa4_rows, "the kit row's options must take the packed forward at construction"
    assert not trainer._use_chunked_grpo_logprobs and trainer._scores_full_logits
    model.train()
    batch = _batch(tokenizer)
    lengths = tuple(prompt + completion for prompt, completion in ROWS)

    fa4_calls.clear()
    base_loss, base_grads = _run(trainer, model, batch, pack=False)
    # The base unpads the padded batch: one varlen call a layer over the rows' real tokens, in the row order.
    forward = [("varlen", lengths)] * LAYERS
    assert fa4_calls[:LAYERS] == forward and all(kind == "varlen" for kind, _ in fa4_calls)

    fa4_calls.clear()
    packed_loss, packed_grads = _run(trainer, model, batch, pack=True)
    # Packed: the same one call a layer, no pad token anywhere in the forward.
    assert fa4_calls[:LAYERS] == forward

    assert math.isfinite(float(base_loss)) and abs(float(base_loss)) > 0
    torch.testing.assert_close(packed_loss, base_loss, rtol=0, atol=_LOSS_ATOL)
    assert packed_grads.keys() == base_grads.keys() and any("experts" in name for name in packed_grads)
    for name, grad in base_grads.items():
        _assert_grad_close(packed_grads[name], grad, name)
    record_property("base_loss", float(base_loss))
    record_property("packed_loss", float(packed_loss))
    record_property("loss_delta", float((base_loss - packed_loss).abs()))
    record_property("max_grad_delta", max(float((g - packed_grads[n]).abs().max()) for n, g in base_grads.items()))


def test_the_packed_forward_matches_the_per_row_dense_forward_of_the_chunked_head(tmp_path, fa4_calls):
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    model.train()
    batch = _batch(tokenizer)
    trainer._use_chunked_grpo_logprobs = True  # the Mistral row's config: eight dense forwards a micro-batch
    fa4_calls.clear()
    dense_loss, dense_grads = _run(trainer, model, batch, pack=False)
    assert [kind for kind, _ in fa4_calls[: len(ROWS) * LAYERS]] == ["dense"] * len(ROWS) * LAYERS
    packed_loss, packed_grads = _run(trainer, model, batch, pack=True)
    torch.testing.assert_close(packed_loss, dense_loss, rtol=0, atol=_LOSS_ATOL)
    for name, grad in dense_grads.items():
        _assert_grad_close(packed_grads[name], grad, name)


def test_negative_control_a_flattened_row_without_document_markers_moves_the_loss(tmp_path, fa4_calls, monkeypatch):
    """The parity above is not vacuous: a flattened row whose positions run on and whose documents carry no markers
    attends across rows and scores differently. (RoPE is relative, so continuing positions alone move nothing.)"""
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    model.train()
    batch = _batch(tokenizer)
    base_loss, _ = _run(trainer, model, batch, pack=False)
    build = logprob_scoring.build_packed_rows

    def continuing(*args, **kwargs):
        rows = build(*args, **kwargs)
        return rows._replace(position_ids=torch.arange(rows.input_ids.size(1)).unsqueeze(0), kwargs={})

    monkeypatch.setattr(logprob_scoring, "build_packed_rows", continuing)
    wrong_loss, _ = _run(trainer, model, batch, pack=True)
    assert abs(float(wrong_loss) - float(base_loss)) > 1e-4


def test_evaluation_keeps_the_scorer_it_had(tmp_path, fa4_calls):
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    model.eval()
    trainer._pack_fa4_rows = True
    trainer._chunked_completion_logps = lambda *args, **kwargs: pytest.fail(
        "an evaluation forward took the packed branch"
    )
    with torch.no_grad():
        trainer.compute_loss(model, _batch(tokenizer))


def test_a_micro_batch_the_packed_path_cannot_take_raises_and_never_runs_padded(tmp_path, fa4_calls):
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    model.train()
    trainer._pack_fa4_rows = True
    batch = _batch(tokenizer)
    batch["completion_attention_mask"][0, 1] = 0
    fa4_calls.clear()
    with pytest.raises(ValueError, match="non-contiguous attention mask"):
        trainer.compute_loss(model, batch)
    assert not fa4_calls


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(((20, 6),) * 8, id="no pads at all"),
        pytest.param(((1, 1), (2, 1), (1, 2), (3, 3), (1, 1), (2, 2), (1, 3), (2, 1)), id="one token rows"),
        pytest.param(((100, 20), (4, 2), (4, 2), (4, 2), (4, 2), (4, 2), (4, 2), (4, 2)), id="one long row"),
    ],
)
def test_batches_of_other_shapes_train_as_the_padded_forward_does(tmp_path, fa4_calls, rows):
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED, rows)
    model.train()
    batch = _batch(tokenizer, rows)
    base_loss, base_grads = _run(trainer, model, batch, pack=False)
    packed_loss, packed_grads = _run(trainer, model, batch, pack=True)
    torch.testing.assert_close(packed_loss, base_loss, rtol=0, atol=_LOSS_ATOL)
    for name, grad in base_grads.items():
        _assert_grad_close(packed_grads[name], grad, name)


def test_a_row_with_no_completion_trains_as_the_padded_forward_does(tmp_path, fa4_calls):
    """The collator substitutes a pad token for an empty completion and masks it out of the loss."""
    trainer, model, tokenizer = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    model.train()
    batch = _batch(tokenizer)
    batch["completion_attention_mask"][3] = 0
    base_loss, base_grads = _run(trainer, model, batch, pack=False)
    packed_loss, packed_grads = _run(trainer, model, batch, pack=True)
    torch.testing.assert_close(packed_loss, base_loss, rtol=0, atol=_LOSS_ATOL)
    for name, grad in base_grads.items():
        _assert_grad_close(packed_grads[name], grad, name)


def test_construction_logs_the_verdict_and_the_switch_is_rank_uniform(tmp_path, caplog, monkeypatch):
    with caplog.at_level("INFO", logger=offline_rules.__name__.replace("offline_rules", "trainer")):
        _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    assert any("packs each micro-batch's rows into one FA4 varlen call" in record.message for record in caplog.records)
    caplog.clear()
    monkeypatch.setenv(PACK_ROWS_ENV, "0")
    with caplog.at_level("INFO", logger=offline_rules.__name__.replace("offline_rules", "trainer")):
        trainer, _, _ = _trainer(tmp_path, SinksPolicy.NEUTRALIZED)
    assert not trainer._pack_fa4_rows
    assert any(f"{PACK_ROWS_ENV}=0" in record.message for record in caplog.records)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
