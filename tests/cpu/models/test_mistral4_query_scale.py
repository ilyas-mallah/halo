#!/usr/bin/env python
"""Mistral4's llama-4 query scale is skipped for a forward whose host-side position bound is under the original
maximum, where the scale is exactly one: outputs and gradients match the stock layer bit for bit, and a bound at or
above it, or none, leaves the stock computation."""

import pytest
import torch
from transformers import Mistral4Config
from transformers.models.mistral4 import modeling_mistral4

from halo.models.attention import mistral4_query_scale as scale_skip
from halo.models.attention.mistral4_query_scale import POSITION_BOUND_KWARG

ORIGINAL_MAX = 8192
STOCK_FORWARD = modeling_mistral4.Mistral4Attention.forward


@pytest.fixture(autouse=True)
def restore_stock_forward(monkeypatch):
    monkeypatch.setattr(modeling_mistral4.Mistral4Attention, "forward", STOCK_FORWARD)
    scale_skip._warned.clear()
    yield
    scale_skip._warned.clear()


@pytest.fixture
def scale_calls(monkeypatch):
    """How many times a layer built the llama-4 scale."""
    calls = []
    build = modeling_mistral4.get_llama_4_attn_scale
    monkeypatch.setattr(
        modeling_mistral4, "get_llama_4_attn_scale", lambda *args: calls.append(args[0].max().item()) or build(*args)
    )
    return calls


def _attention(dtype):
    config = Mistral4Config(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=32,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_hidden_layers=1,
        intermediate_size=64,
        moe_intermediate_size=32,
        n_routed_experts=4,
        num_experts_per_tok=2,
    )
    config._attn_implementation = "sdpa"
    assert config.rope_parameters["original_max_position_embeddings"] == ORIGINAL_MAX
    torch.manual_seed(0)
    attention = modeling_mistral4.Mistral4Attention(config, layer_idx=0).to(dtype)
    return attention, modeling_mistral4.Mistral4RotaryEmbedding(config)


def _forward(attention, rotary, hidden, positions, **kwargs):
    embeddings = rotary(hidden, positions)
    output, _ = attention(
        hidden_states=hidden, position_embeddings=embeddings, attention_mask=None, position_ids=positions, **kwargs
    )
    return output


def _run(dtype, positions, *, patched, bound=None):
    modeling_mistral4.Mistral4Attention.forward = STOCK_FORWARD
    if patched:
        assert scale_skip.install_query_scale_skip()
    attention, rotary = _attention(dtype)
    torch.manual_seed(1)
    hidden = torch.randn(1, positions.size(-1), 64, dtype=dtype, requires_grad=True)
    kwargs = {} if bound is None else {POSITION_BOUND_KWARG: bound}
    output = _forward(attention, rotary, hidden, positions, **kwargs)
    output.sum().backward()
    grads = {name: p.grad for name, p in attention.named_parameters()}
    return output.detach(), hidden.grad, grads


def _positions(*values):
    return torch.tensor([values])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "positions",
    [
        _positions(0, 1, 2, 3, 4, 5),
        _positions(0, 1, 2, 0, 1, 2),
        _positions(8186, 8187, 8188, 8189, 8190, 8191),
    ],
    ids=["from_zero", "restarting", "at_the_last_position_under"],
)
def test_under_the_bound_matches_the_stock_layer_bit_for_bit_and_builds_no_scale(dtype, positions, scale_calls):
    stock = _run(dtype, positions, patched=False)
    stock_calls = len(scale_calls)
    assert stock_calls == 1
    skipped = _run(dtype, positions, patched=True, bound=int(positions.max()) + 1)
    assert len(scale_calls) == stock_calls, "the layer built the scale it was told it did not need"
    assert torch.equal(skipped[0], stock[0])
    assert torch.equal(skipped[1], stock[1])
    assert skipped[2].keys() == stock[2].keys()
    for name, grad in stock[2].items():
        assert torch.equal(skipped[2][name], grad), name


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("positions", "bound"),
    [
        (_positions(8190, 8191, 8192, 8193), None),
        (_positions(8190, 8191, 8192, 8193), 8194),
        (_positions(9000, 9001, 9002, 9003), ORIGINAL_MAX + 1),
        (_positions(0, 1, 2, 3), None),
        (_positions(0, 1, 2, 3), ORIGINAL_MAX + 1),
    ],
    ids=["at_and_above_no_bound", "at_and_above", "above", "under_no_bound", "under_loose_bound"],
)
def test_at_or_above_the_bound_keeps_the_scale_and_matches_stock(dtype, positions, bound, scale_calls):
    stock = _run(dtype, positions, patched=False)
    kept = _run(dtype, positions, patched=True, bound=bound)
    assert len(scale_calls) == 2, "a layer without a proof every position is under the maximum must build the scale"
    assert torch.equal(kept[0], stock[0])
    assert torch.equal(kept[1], stock[1])
    for name, grad in stock[2].items():
        assert torch.equal(kept[2][name], grad), name


def test_the_scale_changes_the_output_at_and_above_the_original_maximum():
    """The comparison above is not vacuous: a wrong bound over such positions would move bits."""
    positions = _positions(8190, 8191, 8192, 8193)
    honest = _run(torch.float32, positions, patched=True, bound=None)[0]
    wrongly_skipped = _run(torch.float32, positions, patched=True, bound=ORIGINAL_MAX)[0]
    assert not torch.equal(honest, wrongly_skipped)


@pytest.mark.parametrize(
    ("bound", "skips"),
    [(None, False), (1, True), (ORIGINAL_MAX, True), (ORIGINAL_MAX + 1, False), (10**6, False)],
)
def test_the_bound_decision(bound, skips):
    config = Mistral4Config()
    assert scale_skip.skips_query_scale(config, bound) is skips


def test_a_bound_on_the_exact_boundary_is_the_largest_that_skips():
    """A bound of 8192 means positions up to 8191: floor(8191 / 8192) is 0, and the stock scale is exactly one there."""
    positions = torch.arange(ORIGINAL_MAX - 3, ORIGINAL_MAX)[None]
    scale = modeling_mistral4.get_llama_4_attn_scale(positions, 0.1, ORIGINAL_MAX)
    assert torch.equal(scale, torch.ones_like(scale))
    above = modeling_mistral4.get_llama_4_attn_scale(torch.tensor([[ORIGINAL_MAX]]), 0.1, ORIGINAL_MAX)
    assert above.item() != 1.0


def test_the_copy_is_made_from_the_pinned_transformers_release():
    assert scale_skip._normalized_sha256(STOCK_FORWARD) == scale_skip._STOCK_FORWARD_SHA256


def test_a_different_stock_forward_is_left_alone_with_one_warning(monkeypatch, caplog):
    monkeypatch.setattr(scale_skip, "_STOCK_FORWARD_SHA256", "0" * 64)
    caplog.set_level("WARNING", logger=scale_skip.logger.name)
    for _ in range(2):
        assert scale_skip.install_query_scale_skip() is False
    assert modeling_mistral4.Mistral4Attention.forward is STOCK_FORWARD
    assert not scale_skip.query_scale_skip_installed()
    assert scale_skip.positions_below(100) == {}
    assert len(caplog.records) == 1 and "query-scale skip is off" in caplog.text


def test_the_install_is_idempotent_and_hands_out_the_keyword():
    assert scale_skip.positions_below(100) == {}
    assert scale_skip.install_query_scale_skip() and scale_skip.install_query_scale_skip()
    assert scale_skip.query_scale_skip_installed()
    assert scale_skip.positions_below(100) == {POSITION_BOUND_KWARG: 100}


def test_the_keyword_is_not_forwarded_to_the_attention_interface(monkeypatch):
    """It reaches the layer through the decoder's ``**kwargs`` and stops there, as the flash interface would see it."""
    seen = []
    stock_interface = modeling_mistral4.ALL_ATTENTION_FUNCTIONS.get_interface("sdpa", None)

    def spy(module, *args, **kwargs):
        seen.append(set(kwargs))
        return stock_interface(module, *args, **kwargs)

    monkeypatch.setattr(
        modeling_mistral4.ALL_ATTENTION_FUNCTIONS, "get_interface", lambda impl, default: spy, raising=True
    )
    _run(torch.float32, _positions(0, 1, 2), patched=True, bound=3)
    assert seen and POSITION_BOUND_KWARG not in seen[0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
