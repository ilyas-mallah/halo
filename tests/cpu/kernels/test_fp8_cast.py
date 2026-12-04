import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.lowp import fp8_cast

# The capability the casts feed: a kernel body Triton cannot compile must fail here, not on a paid launch.
_TARGET = GPUTarget("cuda", 90, 32)
_CAST_SIGNATURE = {
    "x_ptr": "*bf16",
    "row_ptr": "*fp8e4nv",
    "tr_ptr": "*fp8e4nv",
    "amax_in_ptr": "*fp32",
    "amax_out_ptr": "*fp32",
    "deq_ptr": "*fp32",
    "rows": "i32",
    "cols": "i32",
    "TRACK": "constexpr",
    "WRITE_T": "constexpr",
    "BR": "constexpr",
    "BC": "constexpr",
}


def _state(tensor):
    return fp8_cast.scalar(0.0, tensor)


@pytest.mark.parametrize(("track", "write_t"), [(True, True), (True, False), (False, True)])
def test_the_cast_kernel_compiles_without_a_gpu(track, write_t):
    source = ASTSource(
        fp8_cast._cast_kernel,
        _CAST_SIGNATURE,
        {"TRACK": track, "WRITE_T": write_t, "BR": fp8_cast.BLOCK_ROWS, "BC": fp8_cast.BLOCK_COLS},
    )
    compiled = triton.compile(source, target=_TARGET)
    assert compiled.asm["ptx"].count(".visible .entry") == 1


def test_the_abs_max_kernel_compiles_without_a_gpu():
    source = ASTSource(
        fp8_cast._amax_kernel,
        {"x_ptr": "*bf16", "amax_ptr": "*fp32", "n": "i64", "BLOCK": "constexpr"},
        {"BLOCK": fp8_cast.AMAX_CHUNK},
    )
    assert triton.compile(source, target=_TARGET).asm["ptx"]


def test_cast_divides_by_the_amax_it_is_given():
    x = torch.tensor([[0.0, 3.0], [-6.0, 1.5]], dtype=torch.bfloat16)
    amax = torch.tensor(6.0)
    row, transposed, deq = fp8_cast.cast(x, amax)
    assert row.dtype == torch.float8_e4m3fn and deq.ndim == 0
    torch.testing.assert_close(deq, torch.tensor(6.0 / 448))
    torch.testing.assert_close(row.float(), (x.float() / deq).clamp(-448, 448))
    assert transposed is not None and transposed.shape == (2, 2)
    torch.testing.assert_close(transposed, row.t().contiguous())


def test_extended_false_skips_the_transposed_copy():
    x = torch.ones(8, 4, dtype=torch.bfloat16)
    row, transposed, _ = fp8_cast.cast(x, torch.tensor(1.0), extended=False)
    assert transposed is None and row.dtype == torch.float8_e4m3fn


def test_carried_abs_max_is_what_the_next_call_divides_by():
    carried = _state(torch.empty(0))
    fp8_cast.cast(torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16), torch.tensor(4.0), carried=carried)
    torch.testing.assert_close(carried, torch.tensor(2.0))
    _, _, deq = fp8_cast.cast(torch.ones(1, 2, dtype=torch.bfloat16), carried)
    torch.testing.assert_close(deq, torch.tensor(2.0 / 448))


def test_abs_max_leaves_a_floor_a_later_tensor_can_divide_by():
    carried = _state(torch.empty(0))
    fp8_cast.cast(torch.zeros(2, 2, dtype=torch.bfloat16), torch.tensor(1.0), carried=carried)
    torch.testing.assert_close(carried, torch.tensor(fp8_cast.AMAX_FLOOR))
    _, _, deq = fp8_cast.cast(torch.ones(2, 2, dtype=torch.bfloat16), carried)
    assert torch.isfinite(deq).all() and deq > 0


def test_abs_max_of_a_tensor_is_one_launch_of_the_same_value():
    x = torch.tensor([[1.0, -7.5], [2.0, 0.0]], dtype=torch.bfloat16)
    out = _state(x)
    fp8_cast.abs_max(x, out)
    torch.testing.assert_close(out, x.abs().amax().float())
    assert out.ndim == 0 and out.dtype == torch.float32


def test_a_device_without_the_scaled_matmul_takes_the_eager_path():
    assert not fp8_cast.fused_casts(torch.ones(4, 4, dtype=torch.bfloat16))
    assert not fp8_cast.fused_casts(torch.ones(4, 4, dtype=torch.float32))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
