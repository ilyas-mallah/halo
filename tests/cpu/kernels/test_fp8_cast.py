import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo.kernels.lowp import fp8_cast
from tests.common.repo import probe_findings

# The capability the casts feed: a kernel body Triton cannot compile must fail here, not on a paid launch.
_TARGET = GPUTarget("cuda", 90, 32)
_CAST_SIGNATURE = {
    "x_ptr": "*bf16",
    "row_ptr": "*fp8e4nv",
    "tr_ptr": "*fp8e4nv",
    "amax_in_ptr": "*fp32",
    "amax_out_ptr": "*fp32",
    "deq_ptr": "*fp32",
    "used_amax_ptr": "*fp32",
    "keep_ptr": "*fp32",
    "slot_ptr": "*i32",
    "colmax_ptr": "*fp32",
    "compact_ptr": "*bf16",
    "rows": "i32",
    "cols": "i32",
    "kslots": "i32",
    "TRACK": "constexpr",
    "WRITE_ROW": "constexpr",
    "WRITE_T": "constexpr",
    "SAVE_AMAX": "constexpr",
    "MASKED": "constexpr",
    "SLOTS": "constexpr",
    "BR": "constexpr",
    "BC": "constexpr",
}


def _state(tensor):
    return fp8_cast.scalar(0.0, tensor)


@pytest.mark.parametrize(
    ("track", "write_row", "write_t", "save_amax", "masked", "slots"),
    [
        (True, True, True, False, False, False),
        (True, True, False, True, False, False),
        (False, True, False, False, False, False),
        (False, False, True, False, False, False),
        (False, True, False, False, True, False),
        (False, True, False, False, False, True),
    ],
)
def test_the_cast_kernel_compiles_without_a_gpu(track, write_row, write_t, save_amax, masked, slots):
    source = ASTSource(
        fp8_cast._cast_kernel,
        _CAST_SIGNATURE,
        {
            "TRACK": track,
            "WRITE_ROW": write_row,
            "WRITE_T": write_t,
            "SAVE_AMAX": save_amax,
            "MASKED": masked,
            "SLOTS": slots,
            "BR": fp8_cast.BLOCK_ROWS,
            "BC": fp8_cast.BLOCK_COLS,
        },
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


@pytest.mark.parametrize("block", [16, 4096, 16384])
def test_the_choice_kernel_compiles_without_a_gpu(block):
    source = ASTSource(
        fp8_cast._choose_kernel,
        {
            "cols_ptr": "*fp32",
            "slot_ptr": "*i32",
            "index_ptr": "*i64",
            "rest_ptr": "*fp32",
            "width": "i32",
            "count": "i32",
            "BLOCK": "constexpr",
        },
        {"BLOCK": block},
    )
    assert triton.compile(source, target=_TARGET).asm["ptx"].count(".visible .entry") == 1


def test_the_column_abs_max_kernel_compiles_without_a_gpu():
    source = ASTSource(
        fp8_cast._column_amax_kernel,
        {"x_ptr": "*bf16", "out_ptr": "*fp32", "rows": "i32", "cols": "i32", "BR": "constexpr", "BC": "constexpr"},
        {"BR": fp8_cast.BLOCK_ROWS, "BC": fp8_cast.BLOCK_COLS},
    )
    assert triton.compile(source, target=_TARGET).asm["ptx"]


def test_column_amax_reads_every_column_by_magnitude():
    x = torch.tensor([[1.0, -8.0, 0.0], [-3.0, 2.0, 0.0]], dtype=torch.bfloat16)
    torch.testing.assert_close(fp8_cast.column_amax(x), torch.tensor([3.0, 8.0, 0.0]))


def test_a_kept_out_column_is_zero_in_both_orientations_and_the_rest_is_untouched():
    x = torch.tensor([[1.0, 100.0, -2.0], [0.5, -90.0, 2.0]], dtype=torch.bfloat16)
    keep = torch.tensor([1.0, 0.0, 1.0])
    row, transposed, deq = fp8_cast.cast(x, torch.tensor(2.0), keep=keep)
    torch.testing.assert_close(deq, torch.tensor(2.0 / 448))
    assert transposed is not None
    assert torch.equal(row[:, 1].float(), torch.zeros(2))
    assert torch.equal(transposed[1].float(), torch.zeros(2))
    plain, _, _ = fp8_cast.cast(x, torch.tensor(2.0))
    torch.testing.assert_close(row[:, [0, 2]].float(), plain[:, [0, 2]].float(), rtol=0, atol=0)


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


def test_the_transposed_replay_uses_the_snapshotted_amax():
    """The backward's operand is the one the forward wrote: same scale, same rounding, transposed."""
    x = torch.linspace(-1, 1, 48, dtype=torch.bfloat16).reshape(6, 8)
    amax = torch.tensor(1.3)
    used_amax = torch.empty_like(amax)
    row, _, _ = fp8_cast.cast(x, amax, extended=False, used_amax=used_amax)
    torch.testing.assert_close(used_amax, amax)
    amax.fill_(2.6)
    replayed = fp8_cast.cast_transposed(x, used_amax)
    assert replayed.shape == (8, 6) and replayed.is_contiguous()
    torch.testing.assert_close(replayed.float(), row.t().float(), rtol=0, atol=0)


def test_the_replay_writes_one_operand_and_leaves_the_scale_alone():
    x = torch.ones(2, 3, dtype=torch.bfloat16)
    amax = torch.tensor(4.0)
    replayed = fp8_cast.cast_transposed(x, amax)
    torch.testing.assert_close(amax, torch.tensor(4.0))
    torch.testing.assert_close(replayed.float(), torch.full((3, 2), 112.0))


def test_carried_abs_max_is_what_the_next_call_divides_by():
    carried = _state(torch.empty(0))
    fp8_cast.cast(torch.tensor([[1.0, -2.0]], dtype=torch.bfloat16), torch.tensor(4.0), carried=carried)
    torch.testing.assert_close(carried, torch.tensor(2.0))
    _, _, deq = fp8_cast.cast(torch.ones(1, 2, dtype=torch.bfloat16), carried)
    torch.testing.assert_close(deq, torch.tensor(2.0 / 448))


def test_fused_cast_replaces_delayed_amax_at_fixed_replay_addresses(monkeypatch):
    class AtomicCast:
        def __getitem__(self, _grid):
            return self

        def __call__(self, x, row, _t, amax, carried, deq, _used, *_dims, **_flags):
            carried.copy_(torch.maximum(carried, x.abs().amax().float()))
            deq.copy_(amax / fp8_cast.E4M3_MAX)
            row.copy_(fp8_cast._eager_cast(x, deq))

    monkeypatch.setattr(fp8_cast, "fused_casts", lambda _x: True)
    monkeypatch.setattr(fp8_cast, "_cast_kernel", AtomicCast())
    x = torch.empty(1, 2, dtype=torch.bfloat16)
    amax = torch.ones(())
    carried = torch.ones(())
    for value, previous, quantized in ((64.0, 1.0, 448.0), (1.0, 64.0, 7.0), (1.0, 1.0, 448.0)):
        x.fill_(value)
        row, _, deq = fp8_cast.cast(x, amax, carried=carried, extended=False)
        torch.testing.assert_close(deq, torch.tensor(previous / fp8_cast.E4M3_MAX))
        torch.testing.assert_close(row.float(), torch.full_like(x, quantized, dtype=torch.float32))
        amax.copy_(carried)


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


def test_a_scale_is_filled_on_the_device_and_never_copied_from_a_host_scalar(monkeypatch):
    """A captured step may not take a pageable host-to-device copy, and one projection's weight amax is built inside the
    captured forward every step, so the scalar comes from a fill on the device."""
    like = torch.zeros(2, 2, dtype=torch.bfloat16)

    def refuse(*args, **kwargs):
        raise RuntimeError("Cannot copy between CPU and CUDA tensors during CUDA graph capture")

    monkeypatch.setattr(torch.Tensor, "copy_", refuse)
    monkeypatch.setattr(torch, "tensor", refuse)
    for value in (0.0, 3.5):
        out = fp8_cast.scalar(value, like)
        assert out.ndim == 0 and out.dtype == torch.float32 and out.device == like.device
        assert float(out) == value


def test_a_device_without_the_scaled_matmul_takes_the_eager_path():
    assert not fp8_cast.fused_casts(torch.ones(4, 4, dtype=torch.bfloat16))
    assert not fp8_cast.fused_casts(torch.ones(4, 4, dtype=torch.float32))


def test_the_capability_floor_is_open_ended_above_sm90():
    """The floor is ``MIN_CAPABILITY`` and not ``== 9``: a Blackwell card runs the same scaled matmul and the same
    casts, so the launcher and the kernel must read one predicate and both accept it."""
    assert fp8_cast.MIN_CAPABILITY == 9
    assert fp8_cast.supported_capability((9, 0))
    assert fp8_cast.supported_capability((10, 0))
    assert fp8_cast.supported_capability((12, 1))
    assert not fp8_cast.supported_capability((8, 9))
    assert not fp8_cast.supported_capability(None)


_SPLIT_MARKER = "FP8_SPLIT_FINDINGS:"
_SPLIT_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.fp8_split_reference import split_findings
print({_SPLIT_MARKER!r} + "|".join(split_findings()))
"""


def test_the_split_launches_agree_with_torch_under_the_interpreter():
    """The column abs-max against ``abs().amax(0)`` and the masked cast against the unmasked one, in a fresh process."""
    assert probe_findings(_SPLIT_PROBE, _SPLIT_MARKER) == []


def test_the_eager_masked_cast_zeroes_a_kept_out_column_even_where_it_is_not_finite():
    x = torch.tensor([[1.0, float("inf")], [2.0, float("nan")]], dtype=torch.bfloat16)
    row, _, _ = fp8_cast.cast(x, torch.tensor(2.0), keep=torch.tensor([1.0, 0.0]))
    assert torch.equal(row[:, 1].float(), torch.zeros(2))


def _columns(width=12, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(2, width, generator=generator) + 0.01


def test_the_choice_takes_the_largest_products_in_slot_order_and_clears_what_it_read():
    columns = _columns()
    columns[0, 3], columns[1, 3] = 50.0, 2.0
    columns[0, 9], columns[1, 9] = 3.0, 20.0
    before = columns.clone()
    slots, index, rest = fp8_cast.take_outliers(columns, 2, fused=False)
    assert index.tolist() == [3, 9] and index.dtype == torch.int64
    assert slots.tolist() == [-1, -1, -1, 0, -1, -1, -1, -1, -1, 1, -1, -1] and slots.dtype == torch.int32
    left = torch.tensor([c for c in range(12) if c not in (3, 9)])
    assert torch.equal(rest, torch.stack([before[0, left].max(), before[1, left].max()]))
    assert not columns.any()


def test_equal_scores_choose_the_lowest_channel_first_so_the_choice_is_the_same_on_every_device():
    columns = torch.ones(2, 10)
    slots, index, rest = fp8_cast.take_outliers(columns, 3, fused=False)
    assert index.tolist() == [0, 1, 2] and slots[:4].tolist() == [0, 1, 2, -1]
    assert rest.tolist() == [1.0, 1.0]


def test_a_choice_of_all_but_one_channel_leaves_that_channels_abs_max_as_the_rest():
    columns = _columns(width=5)
    _, index, rest = fp8_cast.take_outliers(columns.clone(), 4, fused=False)
    (left,) = sorted(set(range(5)) - set(index.tolist()))
    assert rest.tolist() == pytest.approx([float(columns[0, left]), float(columns[1, left])])


def test_the_split_cast_copies_the_chosen_channels_exactly_zeroes_them_and_measures_every_column():
    generator = torch.Generator().manual_seed(2)
    x = (torch.randn(20, 12, generator=generator) * 3).bfloat16()
    index = torch.tensor([7, 2], dtype=torch.int64)
    slots = torch.full((12,), -1, dtype=torch.int32)
    slots[index] = torch.arange(2, dtype=torch.int32)
    colmax = torch.full((12,), 0.5)
    amax = torch.tensor(float(x.abs().amax()))
    row, deq, compact = fp8_cast.cast_split(x, amax, slots, index, colmax)
    assert torch.equal(compact, x[:, index]) and compact.dtype == torch.bfloat16
    assert not row[:, index].float().any() and row.dtype == fp8_cast.FP8_DTYPE
    plain, _, plain_deq = fp8_cast.cast(x, amax, extended=False)
    keep = torch.ones(12, dtype=torch.bool).index_fill_(0, index, False)
    assert torch.equal(row[:, keep].float(), plain[:, keep].float()) and torch.equal(deq, plain_deq)
    assert torch.equal(colmax, torch.maximum(torch.full((12,), 0.5), x.abs().amax(dim=0).float()))


_DELAYED_MARKER = "FP8_DELAYED_FINDINGS:"
_DELAYED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.common.fp8_split_reference import delayed_findings
print({_DELAYED_MARKER!r} + "|".join(delayed_findings()))
"""


def test_the_choice_and_the_split_cast_launches_agree_with_their_eager_twins_under_the_interpreter():
    """The one launch that chooses and clears, and the cast that measures and copies, against the torch code a CPU run
    takes, in a fresh process."""
    assert probe_findings(_DELAYED_PROBE, _DELAYED_MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
