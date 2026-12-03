"""``cu_seqlens`` has to cover the row's tokens from zero, on both scan paths and for a direct einsum caller.

A set that starts past the first token leaves those rows to the allocator, and one that runs past the last token has
its tail silently truncated by torch's slicing. Each case is a CPU run on the einsum pipeline.
"""

import pytest
import torch

from halo.kernels.mamba2_einsum import mamba2_einsum_scan
from halo.kernels.mamba2_scan import mamba2_scan, scan_layout

HEADS, HEAD_DIM, GROUPS, STATE = 2, 16, 1, 16


def _rows(batch: int, length: int, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)

    def leaf(*dims):
        return 0.25 * torch.randn(dims, generator=generator, dtype=torch.float32)

    return (
        leaf(batch, length, HEADS, HEAD_DIM),
        leaf(batch, length, HEADS),
        -torch.ones(HEADS),
        leaf(batch, length, GROUPS, STATE),
        leaf(batch, length, GROUPS, STATE),
        leaf(HEADS),
        leaf(HEADS),
        leaf(batch, length, HEADS, HEAD_DIM),
    )


def _scan(offsets, batch: int = 1, length: int = 8):
    hidden_states, dt, a, b, c, d, bias, dy = _rows(batch, length)
    host = torch.tensor(offsets, dtype=torch.int32)
    result = mamba2_scan(hidden_states, dt, a, b, c, d, bias, True, (0.0, 2.0), None, True, host, host)
    return result, (hidden_states, dt, a, b, c, d, bias, dy)


def test_offsets_that_do_not_start_at_zero_are_refused():
    """The tokens before the first span are read by no segment, so their output row would be allocator garbage."""
    with pytest.raises(ValueError, match="cu_seqlens"):
        _scan([2, 5, 8])


def test_offsets_past_the_rows_are_refused():
    """torch clamps ``tensor[:, 4:10]`` to the row, so a span past the end is silently shorter than it claims."""
    with pytest.raises(ValueError, match="cu_seqlens"):
        _scan([0, 4, 10])


def test_offsets_that_run_backwards_are_refused():
    with pytest.raises(ValueError, match="cu_seqlens"):
        _scan([0, 6, 3, 8])


def test_a_direct_einsum_caller_gets_the_same_check():
    """``mamba2_einsum_scan`` is public, so it cannot rely on ``mamba2_scan`` having validated the offsets."""
    hidden_states, dt, a, b, c, d, bias, _ = _rows(1, 8)
    host = torch.tensor([0, 4, 10], dtype=torch.int32)
    with pytest.raises(ValueError, match="cu_seqlens"):
        mamba2_einsum_scan(hidden_states, dt, a, b, c, d, bias, True, (0.0, 2.0), None, True, host, host)


def test_the_chunk_table_refuses_the_same_sets():
    with pytest.raises(ValueError, match="cu_seqlens"):
        scan_layout(1, 8, torch.tensor([2, 5, 8], dtype=torch.int32), None, torch.device("cpu"))
    with pytest.raises(ValueError, match="cu_seqlens"):
        scan_layout(1, 8, torch.tensor([0, 4], dtype=torch.int32), None, torch.device("cpu"))


def test_a_set_that_covers_every_token_still_runs_and_matches_the_other_path():
    """The check must not refuse the packed rows the model builds: those start at 0 and end at the row's tokens."""
    packed = [0, 3, 3, 8]
    (output, final), (hidden_states, dt, a, b, c, d, bias, _) = _scan(packed)
    host = torch.tensor(packed, dtype=torch.int32)
    expected, expected_final = mamba2_einsum_scan(
        hidden_states, dt, a, b, c, d, bias, True, (0.0, 2.0), None, True, host, host
    )
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    torch.testing.assert_close(final, expected_final, rtol=0, atol=0)
    assert torch.isfinite(output).all() and torch.isfinite(final).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
