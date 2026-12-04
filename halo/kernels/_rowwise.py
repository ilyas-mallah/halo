"""Host-side launch sizes for rowwise Triton kernels."""

import triton


def row_block(width: int) -> int:
    return min(512, triton.next_power_of_2(width))


def row_grid(rows: int, width: int) -> tuple[tuple[int, int], int]:
    block = row_block(width)
    return (rows, triton.cdiv(width, block)), block
