"""Host-side launch sizes for rowwise Triton kernels."""

from typing import cast

import triton


def row_block(width: int) -> int:
    return min(512, cast(int, triton.next_power_of_2(width)))


def row_grid(rows: int, width: int) -> tuple[tuple[int, int], int]:
    block = row_block(width)
    return (rows, cast(int, triton.cdiv(width, block))), block
