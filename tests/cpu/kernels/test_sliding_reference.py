"""The fp64 sliding reference the GPU microbench reads its numbers against: its window against one dense mask, its block
boundaries, the fp64 answer, and the device of every index tensor, on CPU tensors built with an explicit device."""

import pytest
import torch

from tests.common.numerics import fro_rel_err
from tests.common.sliding_reference import fp64_reference

HEADS, KV_HEADS, HEAD_DIM = 4, 2, 8
# Window 3 over 10 rows: four blocks, the first reading from column 0 and every later one from a moving first column.
SEQ, WINDOW = 10, 3
DEVICE = "cpu"


def _inputs(device: str = DEVICE) -> tuple[torch.Tensor, ...]:
    """Query, key, value and the output gradient one step is timed on, 16-bit like the bench's operands, on ``device``."""
    generator = torch.Generator(device="cpu").manual_seed(0)
    query, key, value = (
        torch.randn(
            1, heads, SEQ, HEAD_DIM, dtype=torch.bfloat16, generator=generator, device=device, requires_grad=True
        )
        for heads in (HEADS, KV_HEADS, KV_HEADS)
    )
    grad = torch.randn(1, HEADS, SEQ, HEAD_DIM, dtype=torch.bfloat16, generator=generator, device=device)
    return query, key, value, grad


def _dense(query, key, value, grad, window: int, scaling: float) -> tuple[torch.Tensor, ...]:
    """The same window as one mask over the whole row, so the reference's block boundaries are read against arithmetic
    that has none."""
    query_d, key_d, value_d = (t.detach().double().requires_grad_() for t in (query, key, value))
    keys, values = (t.repeat_interleave(HEADS // KV_HEADS, dim=1) for t in (key_d, value_d))
    positions = torch.arange(SEQ, dtype=torch.float64, device=query.device)
    allowed = (positions[None] <= positions[:, None]) & (positions[:, None] - positions[None] < window)
    scores = query_d @ keys.transpose(-1, -2) * scaling
    out = torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1) @ values
    out.backward(grad.double())
    return out.detach(), query_d.grad, key_d.grad, value_d.grad


@pytest.mark.parametrize("scaling", [1.0, 0.5])
def test_the_reference_matches_one_dense_fp64_window(scaling):
    query, key, value, grad = _inputs()
    out, (grad_query, grad_key, grad_value) = fp64_reference(query, key, value, grad, WINDOW, scaling)
    want_out, want_grad_query, want_grad_key, want_grad_value = _dense(query, key, value, grad, WINDOW, scaling)
    assert out.shape == (1, HEADS, SEQ, HEAD_DIM)
    assert grad_query.shape == (1, HEADS, SEQ, HEAD_DIM)
    assert grad_key.shape == grad_value.shape == (1, KV_HEADS, SEQ, HEAD_DIM)
    for got, want in zip(
        (out, grad_query, grad_key, grad_value),
        (want_out, want_grad_query, want_grad_key, want_grad_value),
        strict=True,
    ):
        assert fro_rel_err(got, want) < 1e-12


def test_the_reference_answers_in_fp64_on_the_inputs_device():
    out, (grad_query, grad_key, grad_value) = fp64_reference(*_inputs(), WINDOW)
    for tensor in (out, grad_query, grad_key, grad_value):
        assert tensor.dtype == torch.double
        assert tensor.device == torch.device(DEVICE)


def test_every_index_tensor_is_built_on_the_inputs_device(monkeypatch):
    """The crash this pins: an index tensor without a device lands on CPU, and ``masked_fill`` then holds a CPU mask
    against scores on the GPU ("expected self and mask to be on the same device"). A CPU tensor cannot make that
    mismatch, so the pin is on the device each construction names."""
    named = []
    arange = torch.arange

    def recorded(*args, **kwargs):
        named.append(kwargs.get("device"))
        return arange(*args, **kwargs)

    monkeypatch.setattr(torch, "arange", recorded)
    fp64_reference(*_inputs(), WINDOW)
    assert named, "the reference built no index tensor"
    assert all(device is not None for device in named), "an index tensor fell back to the CPU default"
    assert set(named) == {torch.device(DEVICE)}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
