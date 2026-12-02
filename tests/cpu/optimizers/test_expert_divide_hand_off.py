"""The expert divide rides AdamWBF16's fused step only when ``HALO_FUSED_EXPERT_DIVIDE=1``, the optimizer qualifies and
the divisor is a power of two; every other case divides in place as before, and a divide handed over scales the clip
norm's expert bucket by its square."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import FUSED_EXPERT_DIVIDE_ENV, GradientClippingMixin


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def _host(optimizer) -> SimpleNamespace:
    host = SimpleNamespace(optimizer=optimizer)
    host._defer_expert_grad_divide = lambda params, divisor: GradientClippingMixin._defer_expert_grad_divide(
        host, params, divisor
    )
    return host


def _expert(dtype=torch.bfloat16, cuda=True) -> nn.Parameter:
    p = (_CudaParameter if cuda else nn.Parameter)(torch.zeros(4, dtype=dtype))
    p.grad = torch.ones(4, dtype=dtype)
    return p


def _optimizer(params, **kwargs) -> AdamWBF16:
    return AdamWBF16([(f"p{i}", p) for i, p in enumerate(params)], lr=1e-2, **kwargs)


def test_unset_the_divide_stays_in_place(monkeypatch):
    monkeypatch.delenv(FUSED_EXPERT_DIVIDE_ENV, raising=False)
    params = [_expert()]
    optimizer = _optimizer(params)
    host = _host(optimizer)

    assert host._defer_expert_grad_divide(params, 8) is False
    assert host._deferred_expert_divisor == 1
    assert optimizer._grad_reciprocals == {}


def test_set_a_qualifying_optimizer_takes_the_divide(monkeypatch):
    monkeypatch.setenv(FUSED_EXPERT_DIVIDE_ENV, "1")
    params = [_expert(), _expert()]
    optimizer = _optimizer(params)
    host = _host(optimizer)

    assert host._defer_expert_grad_divide(params, 8) is True
    assert host._deferred_expert_divisor == 8
    assert optimizer._grad_reciprocals == {id(p): 0.125 for p in params}
    optimizer.zero_grad()
    assert optimizer._grad_reciprocals == {}, "a divide for discarded gradients must not reach the next step"


@pytest.mark.parametrize(
    "divisor, dtype, cuda, use_triton",
    [
        (6, torch.bfloat16, True, True),  # the reciprocal rounds, so the norm would not match bit for bit
        (8, torch.float32, True, True),  # only the fused bf16 kernel carries the divide
        (8, torch.bfloat16, False, True),
        (8, torch.bfloat16, True, False),
    ],
    ids=["non_power_of_two", "fp32", "off_cuda", "eager_optimizer"],
)
def test_anything_else_divides_in_place(monkeypatch, divisor, dtype, cuda, use_triton):
    monkeypatch.setenv(FUSED_EXPERT_DIVIDE_ENV, "1")
    params = [_expert(dtype, cuda)]
    optimizer = _optimizer(params, use_triton=use_triton)
    host = _host(optimizer)

    assert host._defer_expert_grad_divide(params, divisor) is False
    assert host._deferred_expert_divisor == 1
    assert optimizer._grad_reciprocals == {}


def test_a_param_the_optimizer_does_not_step_divides_in_place(monkeypatch):
    monkeypatch.setenv(FUSED_EXPERT_DIVIDE_ENV, "1")
    stepped, stray = _expert(), _expert()
    host = _host(_optimizer([stepped]))

    assert host._defer_expert_grad_divide([stepped, stray], 8) is False


def test_another_optimizer_divides_in_place(monkeypatch):
    monkeypatch.setenv(FUSED_EXPERT_DIVIDE_ENV, "1")
    params = [_expert(torch.float32, cuda=False)]
    host = _host(torch.optim.SGD(params, lr=1e-2))

    assert host._defer_expert_grad_divide(params, 8) is False
