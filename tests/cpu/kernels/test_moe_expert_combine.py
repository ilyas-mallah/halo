"""``MoEGluDownUnpermute``: the down projection and the weighted unpermute with no expert output saved. Its forward is
the unfused path's bit for bit, its gradients agree to the last bf16 rounding, and its saved set holds the GLU input
and no ``[rows, hidden]`` tensor."""

import pytest
import torch
import torch.nn.functional as F

import halo.kernels.moe_expert_combine as combine_module
from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.moe_expert_combine import MoEGluDownUnpermute
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

EXPERTS, HIDDEN, INTERMEDIATE, TOKENS, TOP_K = 4, 20, 8, 12, 2


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _glu(gate_up: torch.Tensor) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _inputs(dtype: torch.dtype):
    generator = torch.Generator().manual_seed(0)
    experts = torch.randint(0, EXPERTS, (TOKENS, TOP_K), generator=generator)
    order = torch.argsort(experts.flatten(), stable=True)
    sorted_token_idx = order // TOP_K
    counts = torch.bincount(experts.flatten(), minlength=EXPERTS)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    rows = TOKENS * TOP_K
    gate_up = torch.randn(rows, 2 * INTERMEDIATE, generator=generator).to(dtype).requires_grad_()
    down = (torch.randn(EXPERTS, INTERMEDIATE, HIDDEN, generator=generator) / 4).to(dtype)
    weights = torch.rand(rows, generator=generator).to(dtype).requires_grad_()
    grad_out = torch.randn(TOKENS, HIDDEN, generator=generator).to(dtype)
    return gate_up, down, offs, weights, sorted_token_idx, build_inv_map(sorted_token_idx, TOKENS, TOP_K), grad_out


def _unfused(gate_up, down, offs, weights, sorted_token_idx, inv_map):
    expert_out = grouped_mm(_glu(gate_up), down, offs=offs)
    return MoEWeightedUnpermute.apply(expert_out.contiguous(), weights, sorted_token_idx, inv_map)


def _fused(gate_up, down, offs, weights, sorted_token_idx, inv_map):
    return MoEGluDownUnpermute.apply(gate_up, down, offs, weights, sorted_token_idx, inv_map, _glu)


def _grads(path, dtype: torch.dtype):
    gate_up, down, offs, weights, sorted_token_idx, inv_map, grad_out = _inputs(dtype)
    out = path(gate_up, down, offs, weights, sorted_token_idx, inv_map)
    out.backward(grad_out)
    return out.detach(), gate_up.grad, weights.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_forward_is_the_unfused_paths_bit_for_bit(dtype):
    assert torch.equal(_grads(_fused, dtype)[0], _grads(_unfused, dtype)[0])


def test_the_gradients_are_the_unfused_paths_in_double_precision():
    _, fused_gate_up, fused_weights = _grads(_fused, torch.float64)
    _, gate_up, weights = _grads(_unfused, torch.float64)
    torch.testing.assert_close(fused_gate_up, gate_up, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(fused_weights, weights, rtol=1e-12, atol=1e-12)


def test_the_bf16_gradients_are_no_further_from_the_exact_ones_than_the_unfused_paths():
    """Both bf16 paths against the double-precision gradient of the same inputs; the fused path scales by the router
    weight after the GEMM, so each is a few bf16 roundings from the exact gradient, and neither is worse by more than 2x."""
    exact_gate_up, exact_weights = _grads(_unfused, torch.float64)[1:]
    for index, exact in enumerate((exact_gate_up, exact_weights), start=1):
        errors = []
        for path in (_unfused, _fused):
            gate_up, down, offs, weights, sorted_token_idx, inv_map, grad_out = _inputs(torch.bfloat16)
            path(gate_up, down, offs, weights, sorted_token_idx, inv_map).backward(grad_out)
            grad = (gate_up.grad, weights.grad)[index - 1].double()
            errors.append((grad - exact).norm() / exact.norm())
        assert errors[1] <= 2 * errors[0], errors


def test_the_saved_set_holds_the_glu_input_and_no_expert_output():
    gate_up, down, offs, weights, sorted_token_idx, inv_map, _ = _inputs(torch.bfloat16)
    rows = TOKENS * TOP_K
    saved: list[torch.Tensor] = []

    def keep(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(keep, lambda tensor: tensor):
        _fused(gate_up, down, offs, weights, sorted_token_idx, inv_map)
    shapes = [tuple(t.shape) for t in saved]
    assert (rows, 2 * INTERMEDIATE) in shapes
    assert (rows, HIDDEN) not in shapes and (rows, INTERMEDIATE) not in shapes


def test_the_switch_defaults_off():
    assert combine_module.expert_output_recompute_enabled() is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
