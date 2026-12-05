"""The unpadded offline GRPO step on Nemotron-H: the gate admits the family by its rules, and the loss and gradients of
the unpadded step equal the padded step's, on a tiny model with Mamba, MoE and attention blocks."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.grpo.offline.unpadded_rows import (
    MIN_SHARE_ENV,
    UNPADDED_ENV,
    packs_unpadded_rows,
    unpadded_attn_default,
    unpadded_refusal,
)
from halo.trainers.metrics.world_metrics import WorldMetrics
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

ROWS = [(3, 9), (7, 2), (1, 5), (6, 12)]
VOCAB = 128
# An fp64 model agrees to about 1e-6 of a gradient's scale through the fp32 router and head sweeps both arms share.
LOSS_RTOL, GRAD_RTOL = 1e-6, 1e-5
_MIXER = nemotron_modeling.NemotronHMamba2Mixer


def _model(dtype: torch.dtype, attn_implementation: str = "sdpa"):
    """The tiny Nemotron-H (Mamba, MoE and attention blocks), with ``in_proj`` scaled up so a row that crossed a document
    boundary would move the loss well past rounding."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["nemotron_h"]).to(dtype).eval()
    model.config._attn_implementation = attn_implementation
    # grouped_mm takes no float64 on CPU, so the routed experts run their per-expert loop.
    for module in model.modules():
        if hasattr(module, "config"):
            module.config._experts_implementation = "eager"
    model.config.get_text_config()._experts_implementation = "eager"
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, _MIXER):
                module.in_proj.weight.mul_(20.0)
    return model.train()


def _batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    features = [
        {
            "prompt_input_ids": torch.randint(1, VOCAB, (prompt,), generator=generator).tolist(),
            "completion_input_ids": torch.randint(1, VOCAB, (completion,), generator=generator).tolist(),
            "group_id": index // 2,
            "group_size": 2,
            "advantage": [1.5, -0.5, 0.7, -0.9][index],
        }
        for index, (prompt, completion) in enumerate(ROWS)
    ]
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _trainer(model, loss_type: str) -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer.model = model
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda module: module, device=torch.device("cpu"))
    trainer.parallelism_config = SimpleNamespace(is_cp_mode=False)
    trainer.args = SimpleNamespace(
        policy_gradient_formulation="reinforce", per_device_train_batch_size=len(ROWS), per_device_eval_batch_size=1
    )
    trainer._pp_runner = None
    trainer._use_chunked_grpo_logprobs = True
    trainer.temperature = 1.0
    trainer.beta = 0.0
    trainer.min_log_prob = None
    trainer.loss_type = loss_type
    trainer.max_completion_length = 16
    trainer._sign_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._head_transform = lambda _model: IDENTITY_HEAD_TRANSFORM
    # sdpa reads its documents off position_ids on CPU, where no varlen kernel runs. The gate itself is tested apart.
    trainer._unpadded_reason = None
    return trainer


def _step(loss_type: str, monkeypatch, *, unpadded: bool):
    monkeypatch.setenv(UNPADDED_ENV, "1" if unpadded else "0")
    monkeypatch.setenv(MIN_SHARE_ENV, "0.1")
    model = _model(torch.float64)
    trainer = _trainer(model, loss_type)
    calls = []
    original_packed = trainer._packed_hidden_state
    trainer._packed_hidden_state = lambda unwrapped, rows: (
        calls.append(rows.input_ids.shape) or original_packed(unwrapped, rows)
    )
    loss = trainer._compute_loss_inner(model, _batch(), normalizer=None)
    loss.backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, calls


@pytest.mark.parametrize("attention", ["flash_attention_2", "flash_attention_3"])
def test_the_gate_admits_nemotron_h_on_a_varlen_kernel_by_its_rules(attention, monkeypatch):
    model = _model(torch.float32, attention)
    args = SimpleNamespace(per_device_train_batch_size=8)
    monkeypatch.setenv(UNPADDED_ENV, "1")
    assert unpadded_refusal(model, 8) is None
    assert packs_unpadded_rows(args, None, model)
    assert not packs_unpadded_rows(args, SimpleNamespace(is_pp_mode=True), model)


def test_the_gate_keeps_the_padded_path_where_the_packed_call_would_cross_documents_or_gain_nothing(monkeypatch):
    monkeypatch.setenv(UNPADDED_ENV, "1")
    assert "no pads" in unpadded_refusal(_model(torch.float32, "flash_attention_2"), 1)
    assert "already forward one by one" in unpadded_refusal(_model(torch.float32, "flash_attention_4"), 8)
    for dense in ("sdpa", "eager"):
        assert "attention backend" in unpadded_refusal(_model(torch.float32, dense), 8)


def test_an_unpinned_nemotron_h_row_loads_a_flash_kernel_in_place_of_hopper_sdpa(monkeypatch):
    """The row config pins no attention, and off Blackwell the offline script's padded default is sdpa."""
    unpinned = SimpleNamespace(attn_implementation=None)
    args = SimpleNamespace(per_device_train_batch_size=8)
    plain = SimpleNamespace(is_pp_mode=False, is_cp_mode=False)
    monkeypatch.setenv(UNPADDED_ENV, "1")
    assert unpadded_attn_default("sdpa", unpinned, args, plain) is None
    monkeypatch.setenv(UNPADDED_ENV, "0")
    assert unpadded_attn_default("sdpa", unpinned, args, plain) == "sdpa"


@pytest.mark.parametrize("loss_type", ["dapo", "grpo", "dr_grpo"])
def test_the_unpadded_step_matches_the_padded_step_on_nemotron_h(loss_type, monkeypatch):
    padded_loss, padded_grads, padded_calls = _step(loss_type, monkeypatch, unpadded=False)
    loss, grads, calls = _step(loss_type, monkeypatch, unpadded=True)
    assert padded_calls == [] and len(calls) == 1
    real = sum(prompt + completion for prompt, completion in ROWS)
    assert calls[0] == (1, real), "the backbone sees the real tokens and no pad"
    loss_gap = abs(loss.item() - padded_loss.item()) / abs(padded_loss.item())
    names = grads.keys() | padded_grads.keys()
    largest = max(g.abs().max() for g in padded_grads.values())
    worst = 0.0
    for name in names:
        want = padded_grads.get(name)
        got = grads.get(name)
        want = torch.zeros_like(got) if want is None else want
        got = torch.zeros_like(want) if got is None else got
        scale = want.abs().max().clamp(min=1e-9 * largest)
        worst = max(worst, ((got - want).abs().max() / scale).item())
    print(f"{loss_type}: loss gap {loss_gap:.3e}, worst gradient gap {worst:.3e}")
    assert loss_gap <= LOSS_RTOL
    assert worst <= GRAD_RTOL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
