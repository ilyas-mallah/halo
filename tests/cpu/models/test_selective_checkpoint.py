#!/usr/bin/env python
"""Operator-level selective checkpointing of the decoder layers: the saved set is the output of every matmul and of the
attention kernel, chosen by op name; loss and gradients equal the layer checkpoint's bit for bit; the backward replays
no matmul and no attention; the bytes kept match the per-token count the budget predicts, at the tiny shape and at
Glimmer's width; and a reentrant checkpoint, which takes no ``context_fn``, is refused."""

import collections
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import CheckpointPolicy
from transformers import AttentionInterface, MuseGlimmerConfig
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, AttentionMaskInterface
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerTextDecoderLayer

from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.selective_checkpoint import (
    ATTENTION_FORWARD_OPS,
    GEMM_OPS,
    OperatorSavePolicy,
    apply_selective_checkpoint,
    is_selective,
    non_reentrant_layers,
    retained_bytes_per_token,
)
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

TOKENS = 12
STAND_IN = "halo_test::standin_flash_forward"
STAND_IN_ATTENTION = "halo_test_attention"  # no "flash" in it: transformers reads that as a flash backend
stand_in_calls: list[int] = []


def _sdpa(query, key, value):
    return F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)


@torch.library.custom_op(STAND_IN, mutates_args=())
def _stand_in_forward(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A flash kernel's calling shape on CPU: a context and a logsumexp from one opaque forward."""
    stand_in_calls.append(1)
    batch, heads, tokens, _ = query.shape
    return _sdpa(query, key, value), query.new_zeros(batch, heads, tokens, dtype=torch.float32)


@_stand_in_forward.register_fake
def _(query, key, value):
    return torch.empty_like(query), query.new_empty(query.shape[:3], dtype=torch.float32)


def _stand_in_backward(ctx, grad_out, grad_lse):
    query, key, value = (tensor.detach().requires_grad_() for tensor in ctx.saved_tensors)
    with torch.enable_grad():
        grads = torch.autograd.grad(_sdpa(query, key, value), (query, key, value), grad_out)
    return grads


_stand_in_forward.register_autograd(
    _stand_in_backward, setup_context=lambda ctx, inputs, output: ctx.save_for_backward(*inputs)
)


def _stand_in_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    context, _ = torch.ops.halo_test.standin_flash_forward(query, key, value)
    return context.transpose(1, 2).contiguous(), None


AttentionInterface.register(STAND_IN_ATTENTION, _stand_in_attention)
AttentionMaskInterface.register(STAND_IN_ATTENTION, ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])


class _Tally(TorchDispatchMode):
    """Counts the ops of what runs inside, and the output bytes of those named in ``names``."""

    def __init__(self, names=frozenset()):
        super().__init__()
        self.calls = collections.Counter()
        self.bytes = collections.Counter()
        self.names = names

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = func._schema.name
        self.calls[name] += 1
        if name in self.names:
            self.bytes[name] += sum(
                t.numel() * t.element_size() for t in tree_leaves(out) if isinstance(t, torch.Tensor)
            )
        return out


def _model(dtype=torch.float32, attn=None, *, use_reentrant=False):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"]).to(dtype)
    if attn is not None:
        model.set_attn_implementation(attn)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    return model.train()


def _step(model, ids, policy: OperatorSavePolicy | None, names=frozenset()):
    """Loss, flat gradients, and the tallies of the forward and of the backward."""
    apply_selective_checkpoint(model, policy)
    with _Tally(names) as forward:
        loss = model(input_ids=ids, labels=ids).loss
    with _Tally(names) as backward:
        loss.backward()
    grads = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return loss.detach(), grads, forward, backward


def _ids():
    torch.manual_seed(1)
    return torch.randint(0, 1000, (1, TOKENS))


def _op(name: str):
    return SimpleNamespace(_schema=SimpleNamespace(name=name))


def test_the_policy_saves_matmul_and_attention_forwards_by_schema_name():
    policy = OperatorSavePolicy()
    ctx = SimpleNamespace(is_recompute=False)
    for name in GEMM_OPS | ATTENTION_FORWARD_OPS:
        assert policy(ctx, _op(name)) is CheckpointPolicy.MUST_SAVE, name
    for name in (
        "aten::mul.Tensor",
        "aten::_to_copy",
        "aten::pow.Tensor_Scalar",
        "flash_attn_3::_flash_attn_backward",
    ):
        assert policy(ctx, _op(name)) is CheckpointPolicy.PREFER_RECOMPUTE, name
    assert policy(ctx, SimpleNamespace()) is CheckpointPolicy.PREFER_RECOMPUTE, (
        "an op with no schema (a higher-order op)"
    )
    assert sum(policy.saved.values()) == len(GEMM_OPS | ATTENTION_FORWARD_OPS)
    policy(SimpleNamespace(is_recompute=True), _op("aten::mm"))
    assert policy.saved["aten::mm"] == 1, "the replay's call is not a saved op"


def test_loss_and_gradients_equal_the_layer_checkpoint_bit_for_bit_in_fp64():
    ids = _ids()
    stock_loss, stock_grads, _, _ = _step(_model(torch.float64), ids, None)
    policy = OperatorSavePolicy()
    sac_loss, sac_grads, _, _ = _step(_model(torch.float64), ids, policy)
    assert policy.saved["aten::mm"] > 0, "the selective path ran"
    assert torch.equal(stock_loss, sac_loss)
    assert torch.equal(stock_grads, sac_grads), f"max |diff| {(stock_grads - sac_grads).abs().max().item()}"


def test_the_backward_replays_no_matmul_and_no_attention_of_the_layers():
    ids = _ids()
    _, _, _, stock_backward = _step(_model(), ids, None)
    policy = OperatorSavePolicy()
    _, _, _, sac_backward = _step(_model(), ids, policy)
    layers = len(plan_layers(_model()))
    assert policy.saved["aten::mm"] == 8 * layers, "q, k, v, gate, o, MLP gate, up and down of each layer"
    assert policy.saved["aten::_scaled_dot_product_flash_attention_for_cpu"] == layers
    # The stock backward replays each layer's forward: its matmuls and its attention.
    assert stock_backward.calls["aten::mm"] - sac_backward.calls["aten::mm"] == policy.saved["aten::mm"]
    attention = "aten::_scaled_dot_product_flash_attention_for_cpu"
    assert stock_backward.calls[attention] == layers and sac_backward.calls[attention] == 0
    # What is left to replay is the pointwise ops, which the selective backward still runs.
    assert sac_backward.calls["aten::mul.Tensor"] == stock_backward.calls["aten::mul.Tensor"]


def test_the_bytes_kept_are_the_bytes_per_token_the_budget_predicts():
    """Tiny Glimmer in bf16, whose logsumexp is bf16's fp32 like the flash kernel's: the count from the layer's modules
    equals the output bytes of the saved ops, and the lm head's matmul (outside the layers) is the only difference."""
    ids = _ids()
    model = _model(torch.bfloat16)
    policy = OperatorSavePolicy()
    _, _, forward, _ = _step(model, ids, policy, policy.saved_ops)
    layers = plan_layers(model)
    per_token = retained_bytes_per_token(layers[0], torch.bfloat16.itemsize)
    head = TOKENS * model.config.get_text_config().vocab_size * torch.bfloat16.itemsize
    assert sum(forward.bytes.values()) - head == per_token * TOKENS * len(layers)
    assert per_token == 2576, (
        "q 128 + k 64 + v 64 + gate 128 + o 128 + gate/up 512 + down 128 elements, context 128, lse"
    )


def test_an_attention_kernel_outside_aten_is_saved_by_its_op_name():
    """The flash kernels are custom ops, matched by schema name: a stand-in with that calling shape is saved once a layer
    through a name list, and replayed once a layer when the list does not hold it."""
    ids = _ids()
    layers = len(plan_layers(_model()))

    stand_in_calls.clear()
    _step(_model(attn=STAND_IN_ATTENTION), ids, None)
    stock_calls = len(stand_in_calls)
    assert stock_calls == 2 * layers, "the layer checkpoint replays the attention in the backward"

    stand_in_calls.clear()
    saving = OperatorSavePolicy(GEMM_OPS | {STAND_IN})
    loss, grads, _, _ = _step(_model(attn=STAND_IN_ATTENTION), ids, saving)
    assert len(stand_in_calls) == layers and saving.saved[STAND_IN] == layers

    stand_in_calls.clear()
    unnamed = OperatorSavePolicy(GEMM_OPS)
    other_loss, other_grads, _, _ = _step(_model(attn=STAND_IN_ATTENTION), ids, unnamed)
    assert len(stand_in_calls) == 2 * layers and STAND_IN not in unnamed.saved, "a name the list misses replays"
    assert torch.equal(loss, other_loss) and torch.equal(grads, other_grads), (
        "replayed or saved, the numbers are equal"
    )


def test_a_reentrant_checkpoint_is_refused_and_the_stock_function_comes_back():
    reentrant = _model(use_reentrant=True)
    assert not non_reentrant_layers(reentrant)
    with pytest.raises(ValueError, match="use_reentrant: false"):
        apply_selective_checkpoint(reentrant, OperatorSavePolicy())

    model = _model()
    assert non_reentrant_layers(model)
    stock = [layer._gradient_checkpointing_func for layer in plan_layers(model)]
    policy = OperatorSavePolicy()
    assert apply_selective_checkpoint(model, policy) == len(stock)
    assert all(is_selective(layer) for layer in plan_layers(model)) and non_reentrant_layers(model)
    apply_selective_checkpoint(model, policy)
    assert [layer._gradient_checkpointing_func.__wrapped__ for layer in plan_layers(model)] == stock, "idempotent"
    apply_selective_checkpoint(model, None)
    assert [layer._gradient_checkpointing_func for layer in plan_layers(model)] == stock


def test_a_model_without_checkpointing_enabled_is_refused():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    with pytest.raises(RuntimeError, match="gradient checkpointing enabled"):
        apply_selective_checkpoint(model, OperatorSavePolicy())


def test_the_retained_set_at_glimmers_width_is_132_kb_a_token_a_layer():
    """The release's text config (``meta-models/Muse-Glimmer-30B`` at 1297fd7d): hidden 6,656, MLP 19,968, 32 query heads
    over 2 KV heads of 128, 52 layers. Built on the meta device, so no memory is held."""
    config = MuseGlimmerConfig(
        text_config={
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "layer_types": ["sliding_attention"] * 3 + ["full_attention"] * 1 + ["sliding_attention"] * 48,
        }
    ).get_text_config()
    with torch.device("meta"):
        layer = MuseGlimmerTextDecoderLayer(config, 0)
    per_token = retained_bytes_per_token(layer, torch.bfloat16.itemsize)
    # (q 4,096 + k 256 + v 256 + gate 4,096 + o 6,656 + MLP gate 19,968 + up 19,968 + down 6,656 + context 4,096) elements
    # in bf16, and the 32 heads' fp32 logsumexp.
    assert per_token == (4096 + 256 + 256 + 4096 + 6656 + 19968 + 19968 + 6656 + 4096) * 2 + 32 * 4 == 132_224
    assert 52 * per_token * 5000 == 34_378_240_000, "34.4 GB across the layers at 5,000 tokens a rank"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
