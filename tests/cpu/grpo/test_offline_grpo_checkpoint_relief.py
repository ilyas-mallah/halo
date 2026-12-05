"""Offline GRPO checkpoint relief: the layers that fit run unchecked, chosen from bytes alone, with the same loss and
gradients as full checkpointing."""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.utils.checkpoint
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.grpo.offline import checkpoint_relief as relief_module
from halo.trainers.grpo.offline.checkpoint_relief import (
    MARGIN_BYTES,
    RELIEF_ENV,
    CheckpointRelief,
    LayerGeometry,
    install_checkpoint_relief,
    layer_bytes_per_token,
    layer_geometry,
    relief_refusal,
    spread_unchecked,
    unchecked_count,
)

GIB = 2**30
# Qwen3-4B-Instruct-2507: hidden 2560, 32 heads and 8 kv heads of 128, intermediate 9728, vocab 151936, 36 layers.
QWEN3_4B = LayerGeometry(hidden=2560, q_width=4096, kv_width=1024, intermediate=9728, vocab=151936, num_layers=36)
LAYERS = 4


def _model(layers: int = LAYERS) -> Qwen3ForCausalLM:
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    return model


def _step(model, ids: torch.Tensor):
    """Loss, gradients and how many times the MLPs ran (a checkpointed layer's runs twice)."""
    runs = []
    handles = [layer.mlp.register_forward_hook(lambda *_: runs.append(1)) for layer in model.model.layers]
    model.zero_grad(set_to_none=True)
    # A non-reentrant recompute stops once it has the tensors backward needs, before the MLP's hook: run it to the end.
    with torch.utils.checkpoint.set_checkpoint_early_stop(False):
        loss = model(input_ids=ids).logits.pow(2).mean()
        loss.backward()
    for handle in handles:
        handle.remove()
    return loss.detach(), [p.grad.clone() for p in model.parameters()], len(runs)


IDS = torch.randint(1, 64, (2, 12), generator=torch.Generator().manual_seed(3))


def test_one_layer_of_qwen3_4b_saves_262144_bytes_a_token_in_bf16():
    assert layer_bytes_per_token(QWEN3_4B, 2) == 262_144


@pytest.mark.parametrize(("free_gib", "expected"), [(20, 0), (40, 0), (60, 6), (100, 18), (140, 31), (160, 36)])
def test_the_count_is_the_layers_that_fit_after_the_margin(free_gib, expected):
    # 64 MiB of bf16 hidden states: a layer saves 262144 / 5120 of that, 3.2 GiB, and the scorer's logits 18.56 GiB.
    input_bytes = 64 * 2**20
    layer = -(-262_144 * input_bytes // 5120)
    head = -(-QWEN3_4B.vocab * 10 * input_bytes // 5120)
    fixed = head + MARGIN_BYTES + 36 * input_bytes
    count = unchecked_count(
        QWEN3_4B, itemsize=2, input_bytes=input_bytes, available_bytes=free_gib * GIB, pending_bytes=0
    )
    assert count == max(0, min(36, (free_gib * GIB - fixed) // (layer - input_bytes)))
    assert count == expected


def test_the_measured_step_of_the_row_leaves_room_for_every_layer():
    """The step that measured 0.2423 GiB an unchecked layer (35.84 against 31.48 GiB over 18 layers) holds
    about 1,000 tokens, 5 MiB of hidden states, on a device whose free memory is the 140 GiB less the step's 31.48."""
    input_bytes = 5 * 2**20
    count = unchecked_count(
        QWEN3_4B, itemsize=2, input_bytes=input_bytes, available_bytes=int(140 * GIB - 31.48 * GIB), pending_bytes=0
    )
    assert count == 36


def test_pending_bytes_and_the_margin_only_ever_take_layers_away():
    kwargs = {"itemsize": 2, "input_bytes": 64 * 2**20, "available_bytes": 100 * GIB}
    by_pending = [unchecked_count(QWEN3_4B, pending_bytes=g * GIB, **kwargs) for g in (0, 10, 20, 40, 80)]
    by_margin = [unchecked_count(QWEN3_4B, pending_bytes=0, margin_bytes=g * GIB, **kwargs) for g in (0, 20, 40, 80)]
    assert by_pending == sorted(by_pending, reverse=True) and by_pending[0] > by_pending[-1] == 0
    assert by_margin == sorted(by_margin, reverse=True) and by_margin[1] == 18 and by_margin[-1] == 0


def test_the_count_reads_bytes_and_not_the_shape_that_holds_them():
    """8 rows of 100 tokens, one row of 800 and a flat 1 x 800: the same hidden bytes give the same count."""
    bytes_a = torch.empty(8, 100, 2560, dtype=torch.bfloat16, device="meta")
    bytes_b = torch.empty(1, 800, 2560, dtype=torch.bfloat16, device="meta")
    bytes_c = torch.empty(800, 2560, dtype=torch.bfloat16, device="meta")
    counts = {
        unchecked_count(
            QWEN3_4B,
            itemsize=t.element_size(),
            input_bytes=t.numel() * t.element_size(),
            available_bytes=24 * GIB + 40 * GIB,
            pending_bytes=0,
        )
        for t in (bytes_a, bytes_b, bytes_c)
    }
    assert len(counts) == 1


def test_a_longer_input_takes_fewer_layers():
    counts = [
        unchecked_count(QWEN3_4B, itemsize=2, input_bytes=tokens * 5120, available_bytes=120 * GIB, pending_bytes=0)
        for tokens in (1_000, 20_000, 40_000, 53_248, 200_000)
    ]
    assert counts == [36, 14, 3, 1, 0]


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 7, 36])
def test_a_budget_stride_spreads_its_layers(count):
    kept = spread_unchecked(36, count)
    assert len(kept) == count
    gaps = [b - a for a, b in zip(sorted(kept), sorted(kept)[1:], strict=False)]
    assert not gaps or max(gaps) - min(gaps) <= 1


def test_stride_two_of_four_layers_leaves_every_second_layer_unchecked():
    assert spread_unchecked(4, 2) == frozenset({1, 3})
    assert spread_unchecked(4, 4) == frozenset({0, 1, 2, 3})
    with pytest.raises(ValueError, match="outside"):
        spread_unchecked(4, 5)


def test_the_geometry_is_read_from_the_config():
    model = _model()
    geometry = layer_geometry(model, relief_module.plan_layers(model))
    assert geometry == LayerGeometry(hidden=32, q_width=32, kv_width=16, intermediate=64, vocab=64, num_layers=LAYERS)


def test_a_mixture_of_experts_config_is_refused():
    model = _model()
    model.config.num_experts = 8
    with pytest.raises(ValueError, match="mixture of experts"):
        layer_geometry(model, relief_module.plan_layers(model))


def _relief(model, available: int, **kwargs) -> CheckpointRelief:
    return CheckpointRelief(model, read_available=lambda _device: available, **kwargs)


def test_full_relief_matches_full_checkpointing_and_skips_the_recompute():
    reference = _model()
    stock_loss, stock_grads, stock_runs = _step(reference, IDS)
    model = _model()
    relief = _relief(model, 10_000 * GIB)
    loss, grads, runs = _step(model, IDS)
    assert (stock_runs, runs) == (2 * LAYERS, LAYERS)
    assert relief.unchecked == frozenset(range(LAYERS))
    assert torch.equal(loss, stock_loss)
    assert all(torch.equal(got, want) for got, want in zip(grads, stock_grads, strict=True))


def test_a_budget_stride_matches_full_checkpointing_and_recomputes_the_rest():
    stock_loss, stock_grads, _ = _step(_model(), IDS)
    model = _model()
    hidden_bytes = IDS.numel() * 32 * 4
    geometry = LayerGeometry(32, 32, 16, 64, 64, LAYERS)
    layer = -(-layer_bytes_per_token(geometry, 4) * hidden_bytes // (32 * 4))
    head = -(-64 * 12 * hidden_bytes // (32 * 4))
    margin = 5 * GIB
    available = margin + head + LAYERS * hidden_bytes + 2 * (layer - hidden_bytes) + 1
    relief = _relief(model, available, margin_bytes=margin)
    relief.moment_bytes = relief.grad_bytes = 0
    loss, grads, runs = _step(model, IDS)
    assert relief.unchecked == frozenset({1, 3}) and runs == 2 * LAYERS - 2
    assert torch.equal(loss, stock_loss)
    assert all(torch.equal(got, want) for got, want in zip(grads, stock_grads, strict=True))


def test_a_budget_that_fits_nothing_keeps_the_stock_policy():
    stock_loss, stock_grads, stock_runs = _step(_model(), IDS)
    model = _model()
    relief = _relief(model, 1)
    loss, grads, runs = _step(model, IDS)
    assert relief.unchecked == frozenset() and runs == stock_runs
    assert torch.equal(loss, stock_loss)
    assert all(torch.equal(got, want) for got, want in zip(grads, stock_grads, strict=True))


def test_a_failing_memory_read_keeps_every_layer_checkpointed_and_says_so(caplog):
    def broken(_device):
        raise RuntimeError("CUDA driver error")

    stock_loss, _, stock_runs = _step(_model(), IDS)
    model = _model()
    relief = CheckpointRelief(model, read_available=broken)
    with caplog.at_level(logging.ERROR):
        loss, _, runs = _step(model, IDS)
        _step(model, IDS)
    assert runs == stock_runs and torch.equal(loss, stock_loss)
    assert "CUDA driver error" in relief.refused
    assert [r.levelno for r in caplog.records if "cannot read its budget" in r.message] == [logging.ERROR]


def test_a_forward_without_gradients_or_in_eval_mode_is_left_alone():
    model = _model()
    relief = _relief(model, 10_000 * GIB)
    with torch.no_grad():
        model(input_ids=IDS)
    model.eval()
    model(input_ids=IDS)
    assert relief.unchecked is None


def test_the_gradients_and_the_first_optimizer_step_are_still_to_allocate_until_they_exist():
    model = _model()
    relief = _relief(model, 10_000 * GIB)
    params = sum(p.numel() for p in model.parameters())
    assert relief.pending_bytes() == params * 4 + params * 8
    _step(model, IDS)
    assert relief.pending_bytes() == params * 8
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    assert relief.pending_bytes() == 0
    model.zero_grad(set_to_none=True)
    assert relief.pending_bytes() == params * 4
    relief.close()


def test_closing_the_relief_removes_its_hooks():
    model = _model()
    relief = _relief(model, 10_000 * GIB)
    relief.close()
    _step(model, IDS)
    assert relief.unchecked is None


def _args(**overrides):
    values = {"gradient_checkpointing": True, "gradient_checkpointing_kwargs": {"use_reentrant": False}}
    return SimpleNamespace(**{**values, **overrides})


def test_a_run_with_its_own_policy_or_no_cuda_keeps_the_configured_checkpointing(monkeypatch):
    model = _model()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert "no CUDA" in relief_refusal(_args(), model)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert relief_refusal(_args(), model) is None
    cases = {
        "gradient_checkpointing is off": _args(gradient_checkpointing=False),
        "every_n_layers": _args(gradient_checkpointing_kwargs={"every_n_layers": 2}),
        "reentrant": _args(gradient_checkpointing_kwargs={"use_reentrant": True}),
        "owns the policy": _args(gradient_checkpointing_plan="auto"),
        "torch_compile": _args(torch_compile=True),
    }
    for needle, args in cases.items():
        assert needle in relief_refusal(args, model)
    # A dense adapter saves what a full run's layer saves, so only a quantized wrapper is refused.
    assert relief_refusal(_args(), model, peft=True) is None
    model.config.quantization_config = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    assert "bitsandbytes" in relief_refusal(_args(), model, peft=True)
    model.config.quantization_config = None
    pp = SimpleNamespace(is_pp_mode=True, is_cp_mode=False)
    assert "pipeline" in relief_refusal(_args(), model, parallelism_config=pp)
    monkeypatch.setenv(RELIEF_ENV, "0")
    assert RELIEF_ENV in relief_refusal(_args(), model)


def test_install_installs_nothing_on_a_refused_run(monkeypatch):
    model = _model()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert install_checkpoint_relief(_args(), model) is None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    relief = install_checkpoint_relief(_args(), model)
    assert isinstance(relief, CheckpointRelief)
    relief.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
