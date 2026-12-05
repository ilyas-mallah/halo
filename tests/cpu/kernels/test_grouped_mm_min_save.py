"""``HALO_GROUPED_MM_MIN_SAVE``: the grouped GEMM saves an operand for its backward only where the gradient that reads it
is wanted, and every gradient it still computes is the one the save-both path computes, bit for bit."""

import pytest
import torch
import torch.nn.functional

import halo.kernels.grouped_mm as grouped_mm_module
from halo.kernels.grouped_mm import grouped_mm
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm


@pytest.fixture(autouse=True)
def _patch_grouped_mm(monkeypatch):
    monkeypatch.setattr(torch.nn.functional, "grouped_mm", _reference_grouped_mm)


def _operands(*, a_grad: bool, b_grad: bool):
    generator = torch.Generator().manual_seed(0)
    mat_a = torch.randn(12, 8, generator=generator).to(torch.bfloat16).requires_grad_(a_grad)
    mat_b = torch.randn(3, 8, 4, generator=generator).to(torch.bfloat16).requires_grad_(b_grad)
    offs = torch.tensor([5, 5, 12], dtype=torch.int64)  # an empty group too
    return mat_a, mat_b, offs


def _run(monkeypatch, min_save: bool, *, a_grad: bool, b_grad: bool):
    monkeypatch.setattr(grouped_mm_module, "_GROUPED_MM_MIN_SAVE", min_save)
    mat_a, mat_b, offs = _operands(a_grad=a_grad, b_grad=b_grad)
    saved: list[torch.Tensor] = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        out = grouped_mm(mat_a, mat_b, offs=offs)
    upstream = torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    out.backward(upstream)
    holds_a = any(t.data_ptr() == mat_a.data_ptr() for t in saved)
    holds_b = any(t.data_ptr() == mat_b.data_ptr() for t in saved)
    return out.detach(), mat_a.grad, mat_b.grad, holds_a, holds_b


@pytest.mark.parametrize(("a_grad", "b_grad"), [(True, False), (False, True), (True, True)])
def test_the_gradients_that_are_computed_match_the_save_both_path_bit_for_bit(monkeypatch, a_grad, b_grad):
    old = _run(monkeypatch, False, a_grad=a_grad, b_grad=b_grad)
    new = _run(monkeypatch, True, a_grad=a_grad, b_grad=b_grad)
    for old_tensor, new_tensor in zip(old[:3], new[:3], strict=True):
        if old_tensor is None:
            assert new_tensor is None
        else:
            assert torch.equal(old_tensor, new_tensor)


def test_a_frozen_weight_leaves_the_activations_out_of_the_saved_set(monkeypatch):
    *_, a_saved, b_saved = _run(monkeypatch, True, a_grad=True, b_grad=False)
    assert not a_saved and b_saved


def test_a_frozen_input_leaves_the_weights_out_of_the_saved_set(monkeypatch):
    *_, a_saved, b_saved = _run(monkeypatch, True, a_grad=False, b_grad=True)
    assert a_saved and not b_saved


def test_both_gradients_wanted_saves_both_operands(monkeypatch):
    *_, a_saved, b_saved = _run(monkeypatch, True, a_grad=True, b_grad=True)
    assert a_saved and b_saved


def test_the_switch_off_saves_both_operands_under_a_frozen_weight(monkeypatch):
    *_, a_saved, b_saved = _run(monkeypatch, False, a_grad=True, b_grad=False)
    assert a_saved and b_saved


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
