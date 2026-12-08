#!/usr/bin/env python
"""Mistral4 offline GRPO packs the policy forward using the FlashAttention varlen interface."""

import logging
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import Mistral3Config, Mistral4Config, MistralConfig, modeling_flash_attention_utils
from transformers.models.mistral4 import modeling_mistral4
from transformers.models.mistral4.modeling_mistral4 import Mistral4TopkRouter

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline import offline_rules
from halo.trainers.grpo.offline.offline_rules import decide_mistral_fa4_packing, pack_gate_reason
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import (
    ROW_POSITION_FAMILIES,
    make_offline_tokenizer,
    mixed_length_groups,
    offline_grpo_config,
)
from tests.common.tiny_models import tiny_family_model

FA4 = "flash_attention_4"
ROWS = ((40, 8), (6, 4), (32, 6), (12, 4), (37, 5), (11, 3), (25, 4), (9, 2))


@pytest.mark.parametrize(
    "change",
    [None, "batch_one", "cp", "pp", "rdma", "sdpa", "other_tower", "dropout", "dynamic_rope", "legacy_dynamic_rope"],
)
def test_pack_gate(change):
    assert decide_mistral_fa4_packing(*_gate_inputs(change)) is (change is None)


def _gate_inputs(change, *, batch=8):
    """A Mistral4 run for which the gate holds, with one clause turned off by ``change``."""
    text = MistralConfig() if change == "other_tower" else Mistral4Config()
    if change == "dynamic_rope":
        text.rope_parameters = {"rope_type": "dynamic"}
    if change == "legacy_dynamic_rope":
        text.rope_parameters = None
        text.rope_scaling = {"rope_type": "dynamic", "factor": 2.0}
    config = Mistral3Config(text_config=text)
    config._attn_implementation = "sdpa" if change == "sdpa" else FA4
    args = SimpleNamespace(
        per_device_train_batch_size=1 if change == "batch_one" else batch, disable_dropout=change != "dropout"
    )
    parallelism = SimpleNamespace(is_cp_mode=change == "cp", is_pp_mode=change == "pp", requires_rdma=change == "rdma")
    return args, parallelism, config


@pytest.fixture
def gate_log(caplog):
    offline_rules._pack_gate_logged.clear()
    caplog.set_level(logging.WARNING, logger=offline_rules.logger.name)
    yield caplog
    offline_rules._pack_gate_logged.clear()


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("batch_one", "per_device_train_batch_size is 1"),
        ("dropout", "disable_dropout is false"),
        ("dynamic_rope", "rope type 'dynamic'"),
        ("legacy_dynamic_rope", "rope type 'dynamic'"),
        ("sdpa", "not 'flash_attention_4'"),
        ("cp", "context or pipeline parallelism"),
        ("pp", "context or pipeline parallelism"),
        ("rdma", "context or pipeline parallelism"),
    ],
)
def test_a_refused_gate_logs_its_reason_once_per_process(gate_log, change, reason):
    inputs = _gate_inputs(change)
    assert reason in pack_gate_reason(*inputs)
    for _ in range(3):
        assert decide_mistral_fa4_packing(*inputs) is False
    lines = [record.getMessage() for record in gate_log.records]
    assert len(lines) == 1 and "row packing is off" in lines[0] and reason in lines[0]


def test_a_batch_of_one_row_logs_and_takes_the_dense_path(gate_log):
    assert decide_mistral_fa4_packing(*_gate_inputs("batch_one", batch=1)) is False
    assert "per_device_train_batch_size is 1" in gate_log.text
    gate_log.clear()
    assert decide_mistral_fa4_packing(*_gate_inputs(None)) is True
    assert not gate_log.records


def test_the_gate_stays_silent_when_it_holds_or_the_tower_is_not_mistral4(gate_log):
    assert decide_mistral_fa4_packing(*_gate_inputs(None)) is True
    assert decide_mistral_fa4_packing(*_gate_inputs("other_tower")) is False
    assert not gate_log.records


def test_chunked_scoring_off_is_logged(gate_log):
    assert decide_mistral_fa4_packing(*_gate_inputs(None), chunked_scoring=False) is False
    assert "use_chunked_grpo_logprobs is off" in gate_log.text


@pytest.fixture
def scale_calls(monkeypatch):
    """The position ids each layer built the llama-4 query scale for."""
    calls = []
    build = modeling_mistral4.get_llama_4_attn_scale
    monkeypatch.setattr(
        modeling_mistral4, "get_llama_4_attn_scale", lambda *args: calls.append(args[0].max().item()) or build(*args)
    )
    return calls


@pytest.fixture
def flash_calls(monkeypatch):
    """Keep Transformers' dense/varlen dispatch and substitute only the final CUDA calls."""
    calls = []

    def sdpa(q, k, v, *, causal, softmax_scale):
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=causal, scale=softmax_scale
        )
        return out.transpose(1, 2)

    def dense(q, k, v, **kwargs):
        calls.append((q.size(1),))
        return sdpa(q, k, v, **kwargs)

    def varlen(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, **kwargs):
        assert cu_seqlens_q.dtype == torch.int32 and torch.equal(cu_seqlens_q, cu_seqlens_k)
        lengths = cu_seqlens_q.diff().tolist()
        assert type(max_seqlen_q) is int and max_seqlen_q == max_seqlen_k == max(lengths)
        calls.append(tuple(lengths))
        documents = zip(q.split(lengths), k.split(lengths), v.split(lengths), strict=True)
        return torch.cat([sdpa(a[None], b[None], c[None], **kwargs)[0] for a, b, c in documents])

    def process_kwargs(*, is_causal, softmax_scale, **kwargs):
        return {key: kwargs[key] for key in ("max_seqlen_q", "max_seqlen_k") if key in kwargs} | {
            "causal": is_causal,
            "softmax_scale": softmax_scale,
        }

    def import_flash(implementation):
        assert implementation == FA4
        return (dense, varlen, None, None, None), (process_kwargs, None)

    monkeypatch.setattr(modeling_flash_attention_utils, "lazy_import_flash_attention", import_flash)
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


@pytest.mark.parametrize(("family_name", "dtype"), [("mistral3", torch.float32), ("mistral4", torch.float64)])
def test_packed_policy_matches_eight_forwards(tmp_path, flash_calls, scale_calls, record_property, family_name, dtype):
    torch.manual_seed(0)
    tokenizer = make_offline_tokenizer()
    family, overrides, _, _ = ROW_POSITION_FAMILIES[family_name]
    model = tiny_family_model(family, tokenizer, overrides=overrides | {"v_head_dim": 16}).to(dtype)
    model.config.get_text_config()._attn_implementation = FA4
    if dtype == torch.float64:
        model.set_experts_implementation("eager")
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
        per_device_train_batch_size=len(ROWS),
        loss_type="dapo",
        gradient_checkpointing_kwargs={"use_reentrant": True},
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
    assert trainer._pack_mistral_rows
    model.gradient_checkpointing_enable(args.gradient_checkpointing_kwargs)
    model.train()
    routes: dict[str, list[torch.Tensor]] = {
        name: [] for name, module in model.named_modules() if isinstance(module, Mistral4TopkRouter)
    }

    def record_route(name, _module, _args, output):
        routes[name].append(output[2])

    for name in routes:
        model.get_submodule(name).register_forward_hook(partial(record_route, name))
    assert routes
    batch = _batch(tokenizer)
    row_lengths = tuple(prompt + completion for prompt, completion in ROWS)
    layers = model.config.get_text_config().num_hidden_layers

    def run(pack):
        trainer._pack_mistral_rows = pack
        model.zero_grad(set_to_none=True)
        flash_calls.clear()
        for selected in routes.values():
            selected.clear()
        loss = trainer.compute_loss(model, batch)
        expected = [row_lengths] * layers if pack else [(n,) for n in row_lengths for _ in range(layers)]
        assert flash_calls == expected
        routing = {name: torch.cat(selected) for name, selected in routes.items()}
        loss.backward()
        assert flash_calls == expected + list(reversed(expected))
        return (
            loss.detach(),
            routing,
            {name: param.grad for name, param in model.named_parameters() if param.grad is not None},
        )

    dense_loss, dense_routing, dense_grads = run(False)
    assert scale_calls, "the dense rows build the query scale"
    scale_calls.clear()
    packed_loss, packed_routing, packed_grads = run(True)
    if family_name == "mistral4":
        # The longest row (48 tokens) crosses the tiny rope's original maximum (32): the scale stays, and its positions
        # are the packed rows' own, which restart.
        assert scale_calls and max(scale_calls) == max(row_lengths) - 1
    torch.testing.assert_close(packed_loss, dense_loss, rtol=0, atol=2e-6)
    assert packed_grads.keys() == dense_grads.keys()
    assert any("experts.gate_up_proj" in name for name in packed_grads)
    assert any("lm_head" in name for name in packed_grads)
    for name, grad in dense_grads.items():
        torch.testing.assert_close(packed_grads[name], grad, atol=2e-6, rtol=2e-5, msg=name)
    for name, selected in dense_routing.items():
        assert torch.equal(packed_routing[name], selected), name
    record_property("dense_loss", dense_loss.item())
    record_property("packed_loss", packed_loss.item())
    record_property("loss_delta", (dense_loss - packed_loss).abs().item())
    record_property(
        "max_grad_delta", max((grad - packed_grads[name]).abs().max().item() for name, grad in dense_grads.items())
    )

    # Rows all under the original maximum: the base path builds the llama-4 scale on both paths, exactly one at every
    # one of those positions, and the packed forward scores what the dense rows do.
    rope = model.config.get_text_config().rope_parameters
    beta, original_max = rope.get("llama_4_scaling_beta"), rope.get("original_max_position_embeddings")
    scale = modeling_mistral4.get_llama_4_attn_scale(torch.arange(original_max)[None], beta, original_max)
    assert torch.equal(scale, torch.ones_like(scale)), "the base scale is not exactly one below the original maximum"
    stepped = modeling_mistral4.get_llama_4_attn_scale(torch.tensor([[original_max]]), beta, original_max)
    assert float(stepped.max()) > 1.0, "the base scale does not step at the original maximum"
    short_batch = _batch(tokenizer, tuple(row for row in ROWS if sum(row) <= 32))
    short_losses, short_scale_calls = {}, {}
    for pack in (False, True):
        scale_calls.clear()
        trainer._pack_mistral_rows = pack
        model.zero_grad(set_to_none=True)
        short_losses[pack] = trainer.compute_loss(model, short_batch).detach()
        short_scale_calls[pack] = len(scale_calls)
    assert short_scale_calls[False] > 0 and short_scale_calls[True] > 0, short_scale_calls
    torch.testing.assert_close(short_losses[True], short_losses[False], rtol=0, atol=2e-6)

    model.eval()
    flash_calls.clear()
    with torch.no_grad():
        torch.testing.assert_close(trainer.compute_loss(model, batch), dense_loss, rtol=0, atol=2e-6)
    assert flash_calls == [(n,) for n in row_lengths for _ in range(layers)]

    model.train()
    flash_calls.clear()
    batch["completion_attention_mask"][0, 1] = 0
    with pytest.raises(ValueError, match="non-contiguous attention mask"):
        trainer.compute_loss(model, batch)
    assert not flash_calls


# Rows the pack path never ran: row 1 is prompt-only, its empty completion replaced by one masked pad token (a
# one-token span, which the span reader widens by a neighbour so the next-token shift leaves it a position), and row 2
# completes in a single token.
ODD_ROWS = ((40, 8), (1, 0), (12, 1), (32, 6), (37, 5), (11, 3), (25, 4), (6, 4))
# The shapes a hidden point may write for this row: every per-micro-batch row count of the 6144x1..8 space, each the
# first n of ODD_ROWS, and the thin rows (empty and one-token completions, one-token prompts) at the ends and alone.
THIN_ROW_SETS = {
    "empty_completion_alone": ((1, 0),),
    "one_token_completion_alone": ((12, 1),),
    "one_token_row_alone": ((1, 1),),
    "empty_completion_first": ((1, 0), (40, 8), (6, 4)),
    "empty_completion_last": ((40, 8), (32, 6), (1, 0)),
    "one_token_completion_first": ((12, 1), (40, 8), (6, 4)),
    "one_token_completion_last": ((40, 8), (6, 4), (12, 1)),
    "all_thin": ((1, 0), (1, 1), (2, 0), (2, 1), (1, 0)),
    "one_token_prompt_beside_a_long_row": ((1, 1), (48, 8)),
}
SCORING_SHAPES = {f"{n}_rows": ODD_ROWS[:n] for n in range(1, 9)} | THIN_ROW_SETS


def _scoring_trainer(tmp_path, rows, *, rope_type=None, **overrides):
    """A float64 tiny Mistral4 trainer in training mode that scores ``rows`` rows a micro-batch under FA4, its rope
    type changed to ``rope_type`` when given (the stepped yarn rope the row uses is kept otherwise)."""
    torch.manual_seed(0)
    tokenizer = make_offline_tokenizer()
    family, model_overrides, _, _ = ROW_POSITION_FAMILIES["mistral4"]
    model = tiny_family_model(family, tokenizer, overrides=model_overrides | {"v_head_dim": 16}).to(torch.float64)
    model.config.get_text_config()._attn_implementation = FA4
    model.set_experts_implementation("eager")
    if rope_type is not None:
        text = model.config.get_text_config()
        text.rope_parameters = text.rope_parameters | {"rope_type": rope_type}
    config = {
        "steps": 1,
        "save_steps": 1,
        "seed": 0,
        "kl_beta": 0,
        "evaluate": False,
        "save": False,
        "use_cpu": True,
        "bf16": False,
        "per_device_train_batch_size": rows,
        "loss_type": "dapo",
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
    } | overrides
    trainer = OfflineGRPOTrainer(
        model=model,
        args=offline_grpo_config(str(tmp_path), **config),
        train_dataset=mixed_length_groups(8),
        processing_class=tokenizer,
        parallelism_config=ParallelismConfig(use_grouped_gemm=False),
        moe_balancing="none",
        resume_checkpoint=None,
    )
    model.train()
    return trainer, model, tokenizer


@pytest.mark.parametrize("shape", SCORING_SHAPES.values(), ids=SCORING_SHAPES.keys())
def test_packed_scoring_matches_the_dense_rows_at_every_micro_batch_size(tmp_path, flash_calls, shape):
    """The hidden 6144x1..8 space: one packed varlen call scores the rows the dense per-row forwards do, thin and
    prompt-only rows included. A single row has nothing to pack, so its gate stays off and the call is forced here."""
    trainer, model, tokenizer = _scoring_trainer(tmp_path, len(shape))
    assert trainer._pack_mistral_rows is (len(shape) > 1), "the gate packs above one row per micro-batch"
    batch = _batch(tokenizer, shape)
    input_ids, attention_mask, keep = trainer._joined_rows(batch)
    # A one-token row forwards two, its widened span, so its scored position sits inside it and not on its neighbour.
    segments = tuple(max(prompt + completion, 2) for prompt, completion in shape)
    layers = model.config.get_text_config().num_hidden_layers

    def score(packed: bool) -> torch.Tensor:
        flash_calls.clear()
        if packed:
            return trainer._chunked_completion_logps(model, input_ids, attention_mask, keep, pack_fa4_rows=True)[0]
        return trainer._get_per_token_logps(model, input_ids, attention_mask, keep)

    with torch.no_grad():
        packed_logps = score(True).detach()
        assert flash_calls == [segments] * layers, "one varlen call of one segment per row, in every layer"
        dense_logps = score(False).detach()
    assert flash_calls == [(length,) for length in segments for _ in range(layers)]
    torch.testing.assert_close(packed_logps, dense_logps, rtol=0, atol=2e-6)

    def loss_and_grads(pack: bool):
        trainer._pack_mistral_rows = pack
        model.zero_grad(set_to_none=True)
        loss = trainer.compute_loss(model, batch)
        loss.backward()
        return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    dense_loss, dense_grads = loss_and_grads(False)
    packed_loss, packed_grads = loss_and_grads(True)
    assert torch.isfinite(dense_loss) and torch.isfinite(packed_loss)
    torch.testing.assert_close(packed_loss, dense_loss, rtol=0, atol=2e-6)
    assert packed_grads.keys() == dense_grads.keys() and any("lm_head" in name for name in dense_grads)
    for name, grad in dense_grads.items():
        assert torch.isfinite(grad).all(), name
        torch.testing.assert_close(packed_grads[name], grad, atol=2e-6, rtol=2e-5, msg=name)


@pytest.mark.parametrize("shape", [ODD_ROWS[:1], ((1, 0),), ((12, 1),), ((1, 1),)], ids=str)
def test_a_single_row_micro_batch_takes_the_stock_path(tmp_path, flash_calls, gate_log, monkeypatch, shape):
    """6144x1: the pack gate refuses with its log line and the step runs the base's dense per-row forward, whose loss
    is the packed call's on the same row."""
    trainer, model, tokenizer = _scoring_trainer(tmp_path, 1)
    assert trainer._pack_mistral_rows is False
    assert "Mistral4 FA4 row packing is off" in gate_log.text and "per_device_train_batch_size is 1" in gate_log.text
    batch = _batch(tokenizer, shape)
    layers = model.config.get_text_config().num_hidden_layers
    segment = max(sum(shape[0]), 2)
    packing = []
    scorer = trainer._chunked_completion_logps
    monkeypatch.setattr(
        trainer,
        "_chunked_completion_logps",
        lambda *args, **kwargs: packing.append(kwargs.get("pack_fa4_rows", False)) or scorer(*args, **kwargs),
    )
    flash_calls.clear()
    stock = trainer.compute_loss(model, batch).detach()
    assert packing == [False] and flash_calls == [(segment,)] * layers, "the stock scorer, one attention call a layer"
    trainer._pack_mistral_rows = True
    flash_calls.clear()
    packed = trainer.compute_loss(model, batch).detach()
    assert packing == [False, True] and flash_calls == [(segment,)] * layers
    torch.testing.assert_close(packed, stock, rtol=0, atol=2e-6)


@pytest.mark.parametrize(
    ("rows", "setting", "reason"),
    [
        (4, {"disable_dropout": False}, "disable_dropout is false"),
        (4, {"rope_type": "dynamic"}, "rope type 'dynamic'"),
        (4, {"rope_type": "linear"}, "rope type 'linear'"),
        (1, {}, "per_device_train_batch_size is 1"),
    ],
    ids=["dropout_on", "dynamic_rope", "linear_rope", "batch_one"],
)
def test_a_refused_gate_takes_the_stock_scorer_and_says_why(
    tmp_path, flash_calls, gate_log, monkeypatch, rows, setting, reason
):
    """Every reason the gate refuses a Mistral4 row leaves the trainer on the base's per-row forwards, with one warning
    line naming the reason, and the loss it computes is finite."""
    trainer, model, tokenizer = _scoring_trainer(tmp_path, rows, **setting)
    assert trainer._pack_mistral_rows is False
    lines = [record.getMessage() for record in gate_log.records if "row packing is off" in record.getMessage()]
    assert len(lines) == 1 and reason in lines[0] and "each row runs its own forward" in lines[0], lines
    assert gate_log.records[-1].levelno == logging.WARNING
    packing = []
    scorer = trainer._chunked_completion_logps
    monkeypatch.setattr(
        trainer,
        "_chunked_completion_logps",
        lambda *args, **kwargs: packing.append(kwargs.get("pack_fa4_rows", False)) or scorer(*args, **kwargs),
    )
    shape = ODD_ROWS[:rows] if rows > 1 else ODD_ROWS[:1]
    layers = model.config.get_text_config().num_hidden_layers
    flash_calls.clear()
    loss = trainer.compute_loss(model, _batch(tokenizer, shape))
    assert torch.isfinite(loss)
    assert True not in packing
    assert flash_calls == [(max(sum(row), 2),) for row in shape for _ in range(layers)]


@pytest.mark.parametrize(
    "setting",
    [{"rope_type": None}, {"rope_type": "default"}, {"rope_type": "yarn"}, {"use_chunked_grpo_logprobs": False}],
    ids=["row_rope", "default_rope", "yarn_rope", "chunked_scoring_asked_off"],
)
def test_what_the_gate_accepts_packs(tmp_path, setting):
    """The rope types it packs, and chunked scoring switched off in the config: a Mistral4 tower reads row positions,
    which forces the chunked scorer on, so that refusal never fires on this row."""
    trainer, _, _ = _scoring_trainer(tmp_path, 3, **setting)
    assert trainer._pack_mistral_rows is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
