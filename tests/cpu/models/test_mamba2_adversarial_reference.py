"""Check the independent scan recurrence against hand calculations and finite differences."""

import importlib.util
from pathlib import Path

import pytest
import torch

path = Path(__file__).resolve().parents[2] / "gpu/kernels/mamba2_adversarial.py"
spec = importlib.util.spec_from_file_location("mamba2_adversarial", path)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.cpu
def test_two_tokens_and_separate_documents():
    values = [
        torch.tensor(value, dtype=torch.float64)
        for value in (
            [[[[2.0]], [[3.0]]]],
            [[[0.5], [0.5]]],
            [0.0],
            [[[[4.0]], [[5.0]]]],
            [[[[6.0]], [[7.0]]]],
            [-1.0],
            [0.0],
        )
    ]
    output, final = module.reference(values, None, None, False, (0.0, 1.0))
    torch.testing.assert_close(output.flatten(), torch.tensor([22.0, 77.5], dtype=torch.float64))
    torch.testing.assert_close(final.flatten(), torch.tensor([11.5], dtype=torch.float64))
    output, final = module.reference(values, None, [0, 1, 2], False, (0.0, 1.0))
    torch.testing.assert_close(output.flatten(), torch.tensor([22.0, 49.5], dtype=torch.float64))
    torch.testing.assert_close(final.flatten(), torch.tensor([4.0, 7.5], dtype=torch.float64))


@pytest.mark.cpu
def test_reference_gradcheck():
    torch.manual_seed(29)
    shapes = [(1, 3, 2, 2), (1, 3, 2), (2,), (1, 3, 1, 2), (1, 3, 1, 2), (2,), (2,), (2, 2, 2, 2)]
    values = [torch.randn(shape, dtype=torch.float64, requires_grad=True) for shape in shapes]

    def run(*args):
        return module.reference(args[:7], args[7], [0, 1, 3], True, (0.001, 1.0))

    assert torch.autograd.gradcheck(run, tuple(values))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
