import copy

import pytest
import torch

from halo.optimizers.adamw_bf16 import AdamWBF16


def _optimizer(params):
    return AdamWBF16(
        [
            {"params": [("bf16", params[0])], "lr": 0.003},
            {"params": [("fp32", params[1])], "lr": 0.007},
        ],
        weight_decay=0.1,
        use_triton=False,
    )


def _snapshot(optimizer, params):
    result = []
    for param in params:
        state = optimizer.state.get(param, {})
        values = (param, *(state[key] for key in ("exp_avg", "exp_avg_sq") if key in state))
        bits = tuple(bytes(value.detach().view(torch.uint8).tolist()) for value in values)
        result.append((state.get("step"), bits))
    return result


def _step(optimizer, params, step, *, skip=False, missing=False):
    for index, param in enumerate(params):
        param.grad = (
            None
            if missing and index == 1
            else torch.full_like(param, float("nan") if skip else (step + index) / 32)
        )
    optimizer.defer_grad_scale(torch.tensor(0.5))
    optimizer.skip_next_step_if(torch.tensor(skip))
    optimizer.step()
    optimizer.settle_step(skip)


def test_mixed_dtype_optimizer_skip_and_resume_preserve_state_bits():
    params = [
        torch.nn.Parameter(torch.tensor([0.75, -0.5, 0.125], dtype=dtype)) for dtype in (torch.bfloat16, torch.float32)
    ]
    optimizer = _optimizer(params)
    initial = _snapshot(optimizer, params)
    _step(optimizer, params, 1, skip=True)
    assert _snapshot(optimizer, params) == initial

    _step(optimizer, params, 1, missing=True)
    assert [optimizer.state[p]["step"] for p in params] == [1, 1]
    optimizer.state[params[0]]["step"] = 6
    before_skip = _snapshot(optimizer, params)
    _step(optimizer, params, 7, skip=True)
    assert _snapshot(optimizer, params) == before_skip

    reloaded = [torch.nn.Parameter(param.detach().clone()) for param in params]
    resumed = _optimizer(reloaded)
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    assert _snapshot(resumed, reloaded) == before_skip
    for step in (7, 8):
        previous = _snapshot(optimizer, params)
        _step(optimizer, params, step)
        _step(resumed, reloaded, step)
        actual = _snapshot(optimizer, params)
        assert [counter for counter, _ in actual] == [step, step - 5]
        assert all(bits != old_bits for (_, bits), (_, old_bits) in zip(actual, previous, strict=True))
        assert _snapshot(resumed, reloaded) == actual


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
