"""The squared L2 norm of a rank's gradient shards in grouped launches: each program reads consecutive blocks of one
shard into a partial sum, so the clip's reduction costs a launch per dtype (and per launch width) plus one small
sum, instead of one reduction kernel and one host call per shard."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

# Elements a program reads per block and blocks it reads per program: the table lookup and the shard's element count
# amortize over a program's blocks, as the fused AdamW step's launch does.
_BLOCK_SIZE = 1024
_BLOCKS_PER_PROGRAM = 32
# Shards a launch reads: one pointer base takes one dtype, and each program binary-searches the launch's row in as
# many probes. A group of shards past this width is cut into launches of it.
MAX_SHARDS_PER_LAUNCH = tl.constexpr(256)
_PROBES = tl.constexpr(MAX_SHARDS_PER_LAUNCH.value.bit_length() - 1)
# Rows of the int64 index table: first program, element count, element offset from the launch's first shard.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_OFFSET = tl.constexpr(2)
_INDEX_ROWS = _ROW_OFFSET.value + 1
# Triton's launcher specializes an address as divisible when it is a multiple of this, and so does the offset hint.
_ALIGNMENT_BYTES = tl.constexpr(16)
_NUM_WARPS = 4


@triton.jit(do_not_specialize=["num_shards"])
def _grad_norm_sq_kernel(
    shards,
    index_table,
    partials,
    num_shards,
    OFFSET_ALIGNED: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """One partial sum of squares per program, into ``partials[program_id]``. ``OFFSET_ALIGNED`` marks every shard's
    offset as a multiple of the 16-byte alignment, which widens its loads. A shard's whole blocks are read unmasked,
    since their bounds are the table's, and only its short last block is, which keeps the mask off the wide loads."""
    pid = tl.program_id(0)
    shard = 0
    for level in tl.static_range(_PROBES):
        probe = tl.minimum(shard + (MAX_SHARDS_PER_LAUNCH >> (level + 1)), num_shards - 1)
        shard = tl.where(tl.load(index_table + probe) <= pid, probe, shard)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_shards + shard)
    offset = tl.load(index_table + _ROW_OFFSET * num_shards + shard)
    if OFFSET_ALIGNED:
        offset = tl.multiple_of(offset, _ALIGNMENT_BYTES // shards.dtype.element_ty.itemsize)
    first = (pid - tl.load(index_table + shard)) * BLOCKS_PER_PROGRAM
    end = tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))
    whole = n_elements // BLOCK_SIZE

    lane = tl.arange(0, BLOCK_SIZE)
    squares = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for block in range(first, tl.minimum(end, whole)):
        value = tl.load(shards + offset + block * BLOCK_SIZE + lane).to(tl.float32)
        squares += value * value
    if whole < end:
        offsets = whole * BLOCK_SIZE + lane
        value = tl.load(shards + offset + offsets, mask=offsets < n_elements, other=0.0).to(tl.float32)
        squares += value * value
    tl.store(partials + pid, tl.sum(squares, axis=0))


class _LaunchPlan(NamedTuple):
    base: Tensor
    index: Tensor
    programs: int
    offset_aligned: bool


def _launch_chunks(shards: list[Tensor]) -> list[list[Tensor]]:
    """``shards`` grouped by dtype, which one launch's base pointer takes, cut to :data:`MAX_SHARDS_PER_LAUNCH`."""
    groups: dict[torch.dtype, list[Tensor]] = {}
    for shard in shards:
        if shard.numel():
            groups.setdefault(shard.dtype, []).append(shard)
    width = MAX_SHARDS_PER_LAUNCH
    return [group[start : start + width] for group in groups.values() for start in range(0, len(group), width)]


def _launch_plan(chunk: list[Tensor]) -> _LaunchPlan:
    """``chunk``'s int64 index table, each shard addressed by byte offset from the launch's first, as the fused AdamW
    step's table addresses its tensors: a shard can sit before that base, which is a negative offset. The rows are not
    that table's because a clip chunk is one dtype against one base, and its alignment claim is about these relative
    offsets rather than the absolute pointers a step's four role tensors give."""
    base = chunk[0]
    itemsize = base.element_size()
    rows: list[list[int]] = [[] for _ in range(_INDEX_ROWS)]
    programs = 0
    per_program = _BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    for shard in chunk:
        rows[_ROW_FIRST_PROGRAM].append(programs)
        rows[_ROW_NUMEL].append(shard.numel())
        rows[_ROW_OFFSET].append((shard.data_ptr() - base.data_ptr()) // itemsize)
        programs += -(-shard.numel() // per_program)
    aligned = all(offset % (_ALIGNMENT_BYTES.value // itemsize) == 0 for offset in rows[_ROW_OFFSET])
    return _LaunchPlan(base, torch.tensor(rows, dtype=torch.int64), programs, aligned)


def _launch(plan: _LaunchPlan, partials: Tensor) -> None:
    # A pageable copy would synchronize the stream at the clip's head, before the reduction it feeds.
    index = plan.index.pin_memory().to(plan.base.device, non_blocking=True) if plan.base.is_cuda else plan.index
    _grad_norm_sq_kernel[(plan.programs,)](
        plan.base,
        index,
        partials,
        plan.index.shape[1],
        OFFSET_ALIGNED=plan.offset_aligned,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=_NUM_WARPS,
    )


def _shards_norm_sq(shards: list[Tensor]) -> Tensor:
    """This rank's summed squared L2 norms over ``shards`` on one device, in fp32."""
    plans = [_launch_plan(chunk) for chunk in _launch_chunks(shards)]
    if not plans:
        return torch.zeros((), device=shards[0].device, dtype=torch.float32)
    partials = torch.empty(sum(plan.programs for plan in plans), device=shards[0].device, dtype=torch.float32)
    start = 0
    for plan in plans:
        _launch(plan, partials[start : start + plan.programs])
        start += plan.programs
    return partials.sum()


def grouped_grad_norm_sq(shards: list[Tensor]) -> Tensor | None:
    """This rank's summed squared L2 norms, 0-dim fp32 on the shards' one CUDA device, accumulated in fp32 rather than
    the shard's own dtype. ``None`` when the shards are not every one of them contiguous floating-point tensors on one
    CUDA device, where the caller's per-tensor reduction stands."""
    if not shards or not all(shard.is_cuda and shard.is_contiguous() for shard in shards):
        return None
    device = shards[0].device
    if any(shard.device != device or not shard.is_floating_point() for shard in shards):
        return None
    return _shards_norm_sq(shards)
