"""CPU parity for the qwen3 fused post-attention add + RMSNorm pair: the fused autograd Function's reference
path against the stock eager chain, then the patched decoder layer against itself pre-patch (same weights, two
passes), plus the exact-type keying and patch idempotency. The Triton kernel's GPU numerics are the GPU tier's
tests/gpu/kernels/test_fused_add_rms_norm.py; no GPU is needed here."""

from __future__ import annotations

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm

from halo.kernels.fused_add_rms_norm import FusedAddRMSNorm
from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families.qwen3 import _PATCHED_MARKER, _fused_decoder_layer_forward, apply_qwen3_patches
from halo.models.introspection.config_access import config_model_types

TINY_CONFIG = Qwen3Config(
    vocab_size=128,
    hidden_size=64,
    intermediate_size=96,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
)


@pytest.fixture()
def restore_decoder_layer():
    """The patch is a class-level edit; hand the original forward back so later tests in this session see the
    stock layer."""
    original = Qwen3DecoderLayer.__dict__.get("forward")
    yield
    if original is not None:
        Qwen3DecoderLayer.forward = original
    if _PATCHED_MARKER in Qwen3DecoderLayer.__dict__:
        delattr(Qwen3DecoderLayer, _PATCHED_MARKER)


def _stock_pair(x: torch.Tensor, r: torch.Tensor, norm: Qwen3RMSNorm) -> torch.Tensor:
    """The stock sequence the fused pair replaces: the add, then the norm module."""
    s = x + r
    return norm(s)


def _grads(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_function_matches_stock_chain(dtype):
    torch.manual_seed(0)
    rows, cols = 37, 64
    x = torch.randn(rows, cols, dtype=dtype, requires_grad=True)
    r = torch.randn(rows, cols, dtype=dtype, requires_grad=True)
    x2, r2 = x.detach().clone().requires_grad_(True), r.detach().clone().requires_grad_(True)
    norm = Qwen3RMSNorm(cols, eps=1e-6).to(dtype)
    w2 = norm.weight.detach().clone().requires_grad_(True)

    y_stock = _stock_pair(x, r, norm)
    grad_seed = torch.randn_like(y_stock)
    y_stock.backward(grad_seed)

    s, y_fused = FusedAddRMSNorm.apply(x2, r2, w2, 1e-6)
    torch.testing.assert_close(s, x + r, rtol=0, atol=0)
    torch.testing.assert_close(y_fused, y_stock, rtol=0, atol=0)
    y_fused.backward(grad_seed)

    for name, got, want in (("x", x2.grad, x.grad), ("r", r2.grad, r.grad), ("w", w2.grad, norm.weight.grad)):
        if dtype == torch.float32:
            torch.testing.assert_close(got, want, rtol=1e-6, atol=1e-6)
        else:
            torch.testing.assert_close(got, want, rtol=2**-6, atol=2**-7)


def test_reference_backward_matches_autograd_of_stock_chain():
    """The full Function against the stock composition with the real topology: the s output carries its own
    downstream gradient (the residual branch), the y output the norm path's, in fp32 where both follow the
    formula to its rounding order."""
    torch.manual_seed(1)
    rows, cols = 21, 64

    def stock(x_in: torch.Tensor, r_in: torch.Tensor, w_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s = x_in + r_in
        s_f32 = s.float()
        normed = (s_f32 * torch.rsqrt(s_f32.pow(2).mean(-1, keepdim=True) + 1e-6)).to(s.dtype)
        return s, w_in * normed

    x1 = torch.randn(rows, cols).requires_grad_(True)
    r1 = torch.randn(rows, cols).requires_grad_(True)
    w1 = torch.randn(cols).requires_grad_(True)
    grad_s = torch.randn(rows, cols)
    grad_y = torch.randn(rows, cols)

    s_stock, y_stock = stock(x1, r1, w1)
    (y_stock * grad_y + s_stock * grad_s).sum().backward()

    x2 = x1.detach().clone().requires_grad_(True)
    r2 = r1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    s2, y2 = FusedAddRMSNorm.apply(x2, r2, w2, 1e-6)
    (y2 * grad_y + s2 * grad_s).sum().backward()

    torch.testing.assert_close(s2, s_stock, rtol=0, atol=0)
    torch.testing.assert_close(y2, y_stock, rtol=0, atol=0)
    torch.testing.assert_close(x2.grad, x1.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(r2.grad, r1.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(w2.grad, w1.grad, rtol=1e-5, atol=1e-5)


def test_patched_layer_end_to_end(restore_decoder_layer):
    torch.manual_seed(2)
    model = Qwen3ForCausalLM(TINY_CONFIG)
    model.bfloat16()
    tokens = torch.randint(0, TINY_CONFIG.vocab_size, (2, 17))
    labels = tokens.clone()

    model.zero_grad(set_to_none=True)
    stock = model(input_ids=tokens, labels=labels)
    stock.loss.backward()
    stock_grads = _grads(model)
    stock_state = {k: v.clone() for k, v in model.state_dict().items()}

    apply_qwen3_patches()
    assert getattr(Qwen3DecoderLayer, _PATCHED_MARKER, False)

    model.load_state_dict(stock_state)
    model.zero_grad(set_to_none=True)
    fused = model(input_ids=tokens, labels=labels)

    torch.testing.assert_close(fused.logits, stock.logits, rtol=2**-7, atol=2**-7)
    torch.testing.assert_close(fused.loss, stock.loss, rtol=2**-6, atol=2**-6)
    fused.loss.backward()
    fused_grads = _grads(model)
    assert set(fused_grads) == set(stock_grads)
    for name, want in stock_grads.items():
        torch.testing.assert_close(fused_grads[name], want, rtol=2**-6, atol=2**-7)


def test_patch_is_idempotent_and_exact_type_keyed(restore_decoder_layer):
    apply_qwen3_patches()
    first = Qwen3DecoderLayer.__dict__["forward"]
    apply_qwen3_patches()
    assert Qwen3DecoderLayer.__dict__["forward"] is first

    assert "qwen3" in config_model_types(TINY_CONFIG)
    assert "qwen3" not in config_model_types(Qwen3MoeConfig())

    # the hook the loader actually takes: a qwen3 config arms the patch, and the installed chain reaches the
    # fused body through the checkpointing wrapper and the deprecation shim
    apply_family_patches(TINY_CONFIG, "sdpa")
    assert getattr(Qwen3DecoderLayer, _PATCHED_MARKER, False)
    seen = []
    f = Qwen3DecoderLayer.forward
    for _ in range(4):
        seen.append(f)
        f = getattr(f, "__wrapped__", None)
        if f is None:
            break
    assert _fused_decoder_layer_forward in seen
