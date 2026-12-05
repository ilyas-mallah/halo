"""AdamW with bf16 master weights and moments (6 B/param), stochastically rounded so a sub-ULP ``lr*step`` update
and the non-negative second moment stay unbiased. The fused step advances ``_version`` itself, as its Triton stores
are invisible to ATen and every reader of the counter, autograd's check on saved tensors among them, must see each
write."""

import functools
import logging
import math
from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from typing import Any, NamedTuple

import torch
import triton
import triton.language as tl
from torch import Tensor

from halo.env import env_flag
from halo.log import warn_once
from halo.optimizers.compact_expert_grad import CompactExpertGradient, compact_expert_gradient
from halo.optimizers.param_groups import decay_groups
from halo.optimizers.remainder_master import (
    REMAINDER_KEY,
    is_remainder_master,
    join_fp32,
    new_remainder_state,
    split_fp32,
)
from halo.optimizers.step_skip import DeviceStepSkipMixin, write_unless_skipped
from halo.optimizers.stochastic_rounding import (
    SR_BLOCK_SIZE,
    require_param_names,
    sr_param_index,
    sr_round_to_bf16,
    sr_seed_pair,
    stochastic_round_to_bf16,
)
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The dtype ``HALO_BF16_MOMENTS`` stores both moments of an fp32 shard in.
BF16_MOMENT_DTYPE = torch.bfloat16
# Key of this optimizer's rounding noise; Muon keys its own, so the two never share a stream.
_SR_KEY = 0xB165EED
# The gradient dtypes the fused remainder step reads: the kernel widens each to fp32 as it loads it.
_FUSED_GRAD_DTYPES = (torch.bfloat16, torch.float32)
# One thread per Philox lane of four elements, which beats Triton's default 4 warps on a memory-bound step.
_ADAM_NUM_WARPS = SR_BLOCK_SIZE // 4 // 32
# Rows of the int64 index table (_launch_tables): first program, element count, seed, each role's element offset.
_ROW_FIRST_PROGRAM = tl.constexpr(0)
_ROW_NUMEL = tl.constexpr(1)
_ROW_SEED = tl.constexpr(2)
_ROW_P = tl.constexpr(3)
_ROW_GRAD = tl.constexpr(4)
_ROW_EA = tl.constexpr(5)
_ROW_EASQ = tl.constexpr(6)
# The int16 remainder's offset, present only in a remainder master's launch (a fifth role).
_ROW_REM = tl.constexpr(7)
_ROLE_ROWS = tuple(row.value for row in (_ROW_P, _ROW_GRAD, _ROW_EA, _ROW_EASQ))
_REMAINDER_ROLE_ROWS = (*_ROLE_ROWS, _ROW_REM.value)
_INDEX_ROWS = _ROW_EASQ.value + 1
# Rows of the fp32 scalar table, in _FusedUpdate.hparams order.
_ROW_BETA1 = tl.constexpr(0)
_ROW_BETA2 = tl.constexpr(1)
_ROW_STEP_SIZE = tl.constexpr(2)
_ROW_BC2_SQRT = tl.constexpr(3)
_ROW_EPS = tl.constexpr(4)
_ROW_WD_FACTOR = tl.constexpr(5)
# 1 - beta from the float64 betas, as the eager step and the bias corrections take it: 1 minus the fp32-rounded beta
# is off by that rounding over 1 - beta (1.3e-5 relative at beta2 0.999), which the bias correction does not cancel.
_ROW_ONE_MINUS_BETA1 = tl.constexpr(6)
_ROW_ONE_MINUS_BETA2 = tl.constexpr(7)
# Each program binary-searches its launch's first-program row, one probe per halving: 8 probes at this cap.
_MAX_TENSORS_PER_LAUNCH = 256
# B200 and B300, where the multi-tensor launch is measured. Elsewhere each launch steps one tensor at TABLE_SIZE 1,
# which compiles to a lone tensor's per-element code.
_MULTI_TENSOR_LAUNCH_CAPABILITIES = frozenset({(10, 0), (10, 3)})
# A program's lookup and table reads run once for all its blocks (the two 1 - beta reads run per block), so a block
# costs about what a lone launch's program does; more would leave a launch of small tensors too few programs to fill
# the GPU.
_BLOCKS_PER_PROGRAM = 16
# 64K registers over 2,048 threads, a lone tensor's launch's count. Uncapped, the per-tensor scalars a program holds
# across its blocks take 48, and an SM fits 5 programs instead of 8.
_ADAM_MAX_REGISTERS = 32
# Triton's launcher specializes an integer argument as divisible when it is a multiple of this, and a pointer
# argument when its address is.
_DIVISIBILITY = tl.constexpr(16)
_DIVISIBILITY_FLAGS = ("NUMEL_DIVISIBLE", "P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
_REMAINDER_DIVISIBILITY_FLAGS = (*_DIVISIBILITY_FLAGS, "REM_ALIGNED")


@triton.constexpr_function
def _halvings(size: int) -> int:
    return size.bit_length() - 1


@triton.jit
def _program_blocks(
    index_table,
    num_tensors,
    NUMEL_DIVISIBLE: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """The tensor slot this program steps, its element count and the range ``[first, end)`` of its blocks. The slot is
    binary-searched in the sorted first-program row; a probe past ``num_tensors`` reads the last tensor's entry."""
    pid = tl.program_id(0)
    tensor = 0
    for level in tl.static_range(_halvings(TABLE_SIZE)):
        probe = tl.minimum(tensor + (TABLE_SIZE >> (level + 1)), num_tensors - 1)
        tensor = tl.where(tl.load(index_table + probe) <= pid, probe, tensor)
    n_elements = tl.load(index_table + _ROW_NUMEL * num_tensors + tensor)
    # Hinted on the load, as Triton drops a hint applied to the value this call returns.
    if NUMEL_DIVISIBLE:
        n_elements = tl.multiple_of(n_elements, _DIVISIBILITY)
    first = (pid - tl.load(index_table + tensor)) * BLOCKS_PER_PROGRAM
    return tensor, n_elements, first, tl.minimum(first + BLOCKS_PER_PROGRAM, tl.cdiv(n_elements, BLOCK_SIZE))


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_bf16_sr_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused Adam step for a group of bf16 params: reads bf16, computes fp32, stochastically rounds the writes.
    A block's index within its tensor keys the noise exactly as a launch over that tensor alone would. The clip scale
    applies as CUDA's ``grad.mul_(scale)`` computes it, scale and product rounded to the gradient's dtype. The
    divisibility flags restore what the table loads hide from the compiler: the per-element code, each element's FMA
    association included, depends on them, so a tensor matches its lone launch bit for bit only under its own flags.
    ``num_tensors`` is unspecialized, so how many tensors a launch steps selects no variant."""
    # One Philox call per lane of four elements: 4 x 32 bits give each element two 16-bit draws (high half for the
    # second moment, low half for the weight). A call per element would make the Philox rounds the bound over memory.
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements

        p = tl.load(p_base + p_off + offsets, mask=mask).to(tl.float32)
        grad_raw = tl.load(grad_base + grad_off + offsets, mask=mask)
        grad = grad_raw.to(tl.float32)
        if HAS_GRAD_SCALE:
            scale = tl.load(grad_scale_ptr).to(grad_raw.dtype).to(tl.float32)
            grad = (grad * scale).to(grad_raw.dtype).to(tl.float32)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        # Read here: hoisted, they change sm_100/sm_103's f32x2 pairing against the per-parameter kernel.
        one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
        one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        easq = tl.fma(one_minus_beta2 * grad, grad, beta2 * easq)

        # exp_avg is a signed ~zero-mean EMA, so nearest rounding is already unbiased.
        tl.store(ea_base + ea_off + offsets, ea.to(tl.bfloat16), mask=mask)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        easq_noise = (bits >> 16).to(tl.int32)
        rand_noise = (bits & 0xFFFF).to(tl.int32)

        # Near the bf16 underflow floor nearest rounding biases this accumulator, and the step, by tens of percent.
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, easq_noise), mask=mask)

        # The weight update reads the un-rounded second moment.
        p = p * wd_factor
        denom = tl.math.sqrt(easq) / bc2_sqrt + eps
        p = p - step_size * ea / denom
        tl.store(p_base + p_off + offsets, sr_round_to_bf16(p, rand_noise), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_fp32_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused AdamW for contiguous fp32 shards."""
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    inv_bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)

    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        p = tl.load(p_base + p_off + offsets, mask=mask)
        grad = tl.load(grad_base + grad_off + offsets, mask=mask).to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = grad * tl.load(grad_scale_ptr)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask)

        # Match the CUDA ATen add, addcmul and addcdiv kernels' rounding.
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        if one_minus_beta2 == 1.0:
            easq = tl.fma(grad, grad, beta2 * easq)
        else:
            easq = tl.fma(one_minus_beta2, grad * grad, beta2 * easq)
        denom = tl.math.sqrt_rn(easq) * inv_bc2_sqrt + eps
        p = tl.fma(-step_size, tl.math.div_rn(ea, denom), p * wd_factor)
        tl.store(ea_base + ea_off + offsets, ea, mask=mask)
        tl.store(easq_base + easq_off + offsets, easq, mask=mask)
        tl.store(p_base + p_off + offsets, p, mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_fp32_remainder_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    rem_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    REM_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """:func:`_adam_fp32_kernel` over a master held as a bf16 weight and an int16 remainder (``remainder_master``): the
    fp32 value is rebuilt from the two in registers, updated as that kernel updates it, and written back as its round
    to nearest even bf16 and the remainder that restores the rest. The gradient stays at its own dtype until it is
    read, and the clip scale multiplies it in fp32, so no rounding of the scaled gradient to bf16 enters."""
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    rem_off = tl.load(index_table + _ROW_REM * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    inv_bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)
    if REM_ALIGNED:
        rem_off = tl.multiple_of(rem_off, _DIVISIBILITY // rem_base.dtype.element_ty.itemsize)

    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)

    for block in range(first_block, end_block):
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        high = tl.load(p_base + p_off + offsets, mask=mask)
        rem = tl.load(rem_base + rem_off + offsets, mask=mask)
        # The bf16 bits sign-extend into the top half of an int32 and the signed remainder adds to it.
        p = ((high.to(tl.int16, bitcast=True).to(tl.int32) << 16) + rem.to(tl.int32)).to(tl.float32, bitcast=True)
        grad = tl.load(grad_base + grad_off + offsets, mask=mask).to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = grad * tl.load(grad_scale_ptr)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask)

        # Match the CUDA ATen add, addcmul and addcdiv kernels' rounding, as the fp32 kernel does.
        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        if one_minus_beta2 == 1.0:
            easq = tl.fma(grad, grad, beta2 * easq)
        else:
            easq = tl.fma(one_minus_beta2, grad * grad, beta2 * easq)
        denom = tl.math.sqrt_rn(easq) * inv_bc2_sqrt + eps
        p = tl.fma(-step_size, tl.math.div_rn(ea, denom), p * wd_factor)
        tl.store(ea_base + ea_off + offsets, ea, mask=mask)
        tl.store(easq_base + easq_off + offsets, easq, mask=mask)

        # Round to nearest even for the weight the GEMM reads, as integer arithmetic on the bits, so the rounding is the
        # same on every backend (the interpreter's float to bf16 cast truncates). The rest of the bits is the
        # remainder. That lies in [-32768, 32768]; the one value an int16 cannot hold (a tie rounded down) clamps to
        # 32767. A NaN keeps its class: its carry must not reach the exponent.
        bits = p.to(tl.int32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        rounded = tl.where(p != p, (bits | 0x400000) & -65536, rounded)
        tl.store(p_base + p_off + offsets, (rounded >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True), mask=mask)
        tl.store(rem_base + rem_off + offsets, tl.minimum(bits - rounded, 32767).to(tl.int16), mask=mask)


@triton.jit(do_not_specialize=["num_tensors"])
def _adam_fp32_bf16_moments_kernel(
    p_base,
    grad_base,
    ea_base,
    easq_base,
    index_table,
    hparam_table,
    num_tensors,
    grad_scale_ptr,
    skip_ptr,
    HAS_GRAD_SCALE: tl.constexpr,
    HAS_SKIP: tl.constexpr,
    NUMEL_DIVISIBLE: tl.constexpr,
    P_ALIGNED: tl.constexpr,
    GRAD_ALIGNED: tl.constexpr,
    EA_ALIGNED: tl.constexpr,
    EASQ_ALIGNED: tl.constexpr,
    TABLE_SIZE: tl.constexpr,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused AdamW for contiguous fp32 shards whose two moments are stored in bf16. The update is the fp32 kernel's,
    read from the moments widened to fp32 and written to the weight as fp32. Both moment stores round stochastically,
    one Philox call per four elements giving each element 16 bits for ``exp_avg`` and 16, disjoint, for
    ``exp_avg_sq``: rounded to nearest, an increment of ``(1 - beta2) * (g^2 - v)`` below half a bf16 step of ``v``
    (0.2 to 0.4 percent of it) is lost on every step, so ``v`` would freeze where it first settled."""
    QUARTER: tl.constexpr = BLOCK_SIZE // 4
    tensor, n_elements, first_block, end_block = _program_blocks(
        index_table, num_tensors, NUMEL_DIVISIBLE, TABLE_SIZE, BLOCKS_PER_PROGRAM, BLOCK_SIZE
    )
    if HAS_SKIP:
        end_block = tl.where(tl.load(skip_ptr), first_block, end_block)
    seed = tl.load(index_table + _ROW_SEED * num_tensors + tensor)
    p_off = tl.load(index_table + _ROW_P * num_tensors + tensor)
    grad_off = tl.load(index_table + _ROW_GRAD * num_tensors + tensor)
    ea_off = tl.load(index_table + _ROW_EA * num_tensors + tensor)
    easq_off = tl.load(index_table + _ROW_EASQ * num_tensors + tensor)
    beta1 = tl.load(hparam_table + _ROW_BETA1 * num_tensors + tensor)
    beta2 = tl.load(hparam_table + _ROW_BETA2 * num_tensors + tensor)
    step_size = tl.load(hparam_table + _ROW_STEP_SIZE * num_tensors + tensor)
    inv_bc2_sqrt = tl.load(hparam_table + _ROW_BC2_SQRT * num_tensors + tensor)
    eps = tl.load(hparam_table + _ROW_EPS * num_tensors + tensor)
    wd_factor = tl.load(hparam_table + _ROW_WD_FACTOR * num_tensors + tensor)
    if P_ALIGNED:
        p_off = tl.multiple_of(p_off, _DIVISIBILITY // p_base.dtype.element_ty.itemsize)
    if GRAD_ALIGNED:
        grad_off = tl.multiple_of(grad_off, _DIVISIBILITY // grad_base.dtype.element_ty.itemsize)
    if EA_ALIGNED:
        ea_off = tl.multiple_of(ea_off, _DIVISIBILITY // ea_base.dtype.element_ty.itemsize)
    if EASQ_ALIGNED:
        easq_off = tl.multiple_of(easq_off, _DIVISIBILITY // easq_base.dtype.element_ty.itemsize)

    one_minus_beta1 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA1 * num_tensors + tensor)
    one_minus_beta2 = tl.load(hparam_table + _ROW_ONE_MINUS_BETA2 * num_tensors + tensor)

    for block in range(first_block, end_block):
        lane = tl.arange(0, QUARTER)
        offsets = block * BLOCK_SIZE + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
        mask = offsets < n_elements
        p = tl.load(p_base + p_off + offsets, mask=mask)
        grad = tl.load(grad_base + grad_off + offsets, mask=mask).to(tl.float32)
        if HAS_GRAD_SCALE:
            grad = grad * tl.load(grad_scale_ptr)
        ea = tl.load(ea_base + ea_off + offsets, mask=mask).to(tl.float32)
        easq = tl.load(easq_base + easq_off + offsets, mask=mask).to(tl.float32)

        ea = tl.fma(one_minus_beta1, grad, beta1 * ea)
        if one_minus_beta2 == 1.0:
            easq = tl.fma(grad, grad, beta2 * easq)
        else:
            easq = tl.fma(one_minus_beta2, grad * grad, beta2 * easq)
        denom = tl.math.sqrt_rn(easq) * inv_bc2_sqrt + eps
        p = tl.fma(-step_size, tl.math.div_rn(ea, denom), p * wd_factor)

        r0, r1, r2, r3 = tl.randint4x(seed, block * QUARTER + lane)
        bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
        # The weight update above read the un-rounded moments, as the bf16 parameter kernel's does.
        tl.store(ea_base + ea_off + offsets, sr_round_to_bf16(ea, (bits >> 16).to(tl.int32)), mask=mask)
        tl.store(easq_base + easq_off + offsets, sr_round_to_bf16(easq, (bits & 0xFFFF).to(tl.int32)), mask=mask)
        tl.store(p_base + p_off + offsets, p, mask=mask)


class _FusedUpdate(NamedTuple):
    param: Tensor
    tensors: tuple[Tensor, ...]  # local p, grad, exp_avg, exp_avg_sq, and a remainder master's int16 remainder
    hparams: tuple[float, float, float, float, float, float, float, float]  # _ROW_BETA1 .. _ROW_ONE_MINUS_BETA2
    seed: int
    divisible: tuple[bool, ...]  # _divisibility(tensors)

    @property
    def group_key(self) -> tuple:
        """A launch specializes on each role's dtype and device and on the divisibility flags."""
        return (*((tensor.device, tensor.dtype) for tensor in self.tensors), self.divisible)


def _step_hparams(group: dict, step: int) -> tuple[float, float, float, float, float, float]:
    """In ``_ROW_BETA1 .. _ROW_WD_FACTOR`` order."""
    beta1, beta2 = group["betas"]
    lr = group["lr"]
    step_size = lr / (1.0 - beta1**step)
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    return beta1, beta2, step_size, bc2_sqrt, group["eps"], 1.0 - lr * group["weight_decay"]


def _flagged_fp32_operands(
    skip: Tensor, dtype: torch.dtype, beta1: float, beta2: float, wd_factor: float, eps: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """0-dim operands that let the skip flag ride the update's own ops: a -0.0 gradient, the moment decays, the weight
    decay factor and ``eps``. Unset, each holds its float's value, so the step writes the same bits. Set, the factors
    are one and ``eps`` is infinite: the moments keep their values and the weight update is a signed zero, which keeps
    every weight except a -0.0 one beside a negative (or -0.0) ``exp_avg``, which turns +0.0."""
    factors = tuple(
        torch.full((), value, dtype=dtype, device=skip.device).masked_fill_(skip, identity)
        for value, identity in ((beta1, 1.0), (beta2, 1.0), (wd_factor, 1.0), (eps, math.inf))
    )
    return torch.full((), -0.0, dtype=torch.float32, device=skip.device), *factors


def _divisibility(tensors: Sequence[Tensor]) -> tuple[bool, ...]:
    """What Triton would mark divisible in a launch over ``tensors`` alone: the element count, each tensor's start."""
    divisor = _DIVISIBILITY.value
    return (tensors[0].numel() % divisor == 0, *(tensor.data_ptr() % divisor == 0 for tensor in tensors))


def _specialization(divisible: Iterable[tuple[bool, ...]]) -> dict[str, bool]:
    """The flags must agree, as flags other than a tensor's own compile other per-element code for it."""
    distinct = set(divisible)
    if len(distinct) != 1:
        raise ValueError(f"a fused AdamWBF16 launch takes one specialization, got {sorted(distinct)}")
    flags = distinct.pop()
    names = _DIVISIBILITY_FLAGS if len(flags) == len(_DIVISIBILITY_FLAGS) else _REMAINDER_DIVISIBILITY_FLAGS
    return dict(zip(names, flags, strict=True))


def _local_shards(p: Tensor, state: dict, grad: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if grad is None:
        grad = p.grad
    assert grad is not None
    return to_local(p), to_local(grad), to_local(state["exp_avg"]), to_local(state["exp_avg_sq"])


def _remainder_shards(p: Tensor, state: dict) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return (*_local_shards(p, state), to_local(state[REMAINDER_KEY]))


def _fp32_shards_steppable(p: Tensor, tensors: tuple[Tensor, ...], compact: bool = False) -> bool:
    """Whether the fused fp32 launch takes these shards: one shape, one device, contiguous local storage, an fp32
    weight and gradient (a compact expert gradient is bf16), and both moments fp32 or both bf16."""
    local_shape = tensors[0].shape
    if not all(
        tensor.device == p.device and tensor.shape == local_shape and tensor.is_contiguous() for tensor in tensors
    ):
        return False
    moments = (tensors[2].dtype, tensors[3].dtype)
    grad_dtype = torch.bfloat16 if compact else p.dtype
    return (
        tensors[0].dtype == p.dtype
        and tensors[1].dtype == grad_dtype
        and moments
        in (
            (p.dtype, p.dtype),
            (BF16_MOMENT_DTYPE, BF16_MOMENT_DTYPE),
        )
    )


def _fused_update(
    p: Tensor, name: str, state: dict, group: dict, tensors: tuple[Tensor, ...] | None = None
) -> _FusedUpdate:
    if tensors is None:
        tensors = _remainder_shards(p, state) if is_remainder_master(p) else _local_shards(p, state)
    step = state["step"]
    # The kernel derives both noise streams from the first seed; only an fp32 shard with fp32 moments draws none. A
    # remainder master steps as an fp32 one.
    fp32 = p.dtype == torch.float32 or is_remainder_master(p)
    seed = 0 if fp32 and tensors[2].dtype == torch.float32 else sr_seed_pair(_SR_KEY, step, sr_param_index(name))[0]
    beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, step)
    # CUDA ATen implements division by a host scalar with a rounded reciprocal.
    bc2 = 1.0 / bc2_sqrt if fp32 else bc2_sqrt
    hparams = (beta1, beta2, step_size, bc2, eps, wd_factor, 1.0 - beta1, 1.0 - beta2)
    return _FusedUpdate(p, tensors, hparams, seed, _divisibility(tensors))


def _launch_tables(updates: Sequence[_FusedUpdate]) -> tuple[Tensor, Tensor, int]:
    """The int64 index table, the fp32 scalar table (rounded from Python floats as the launcher rounds a float
    argument) and the total program count. An empty update owns no program."""
    # One launch shares each role's dtype, so the first update's tensors give every role's base and element size.
    bases = [tensor.data_ptr() for tensor in updates[0].tensors]
    sizes = [tensor.element_size() for tensor in updates[0].tensors]
    per_program = SR_BLOCK_SIZE * _BLOCKS_PER_PROGRAM
    role_rows = _ROLE_ROWS if len(bases) == len(_ROLE_ROWS) else _REMAINDER_ROLE_ROWS
    rows: list[list[int]] = [[] for _ in range(max(_INDEX_ROWS, max(role_rows) + 1))]
    first_programs, numels, seeds = rows[_ROW_FIRST_PROGRAM], rows[_ROW_NUMEL], rows[_ROW_SEED]
    offsets = [rows[row] for row in role_rows]
    num_programs = 0
    for update in updates:
        n = update.tensors[0].numel()
        first_programs.append(num_programs)
        numels.append(n)
        seeds.append(update.seed)
        for column, tensor, base, size in zip(offsets, update.tensors, bases, sizes, strict=True):
            byte_offset = tensor.data_ptr() - base
            if tensor.numel() != n or not tensor.is_contiguous() or byte_offset % size:
                raise ValueError(
                    f"AdamWBF16 steps contiguous, element-aligned local shards: got a {tuple(tensor.shape)} "
                    f"tensor with strides {tensor.stride()} at byte offset {byte_offset} beside a "
                    f"{n}-element parameter"
                )
            column.append(byte_offset // size)
        num_programs += (n + per_program - 1) // per_program
    index = torch.tensor(rows, dtype=torch.int64)
    hparams = torch.tensor(list(zip(*(update.hparams for update in updates), strict=True)), dtype=torch.float32)
    return index, hparams, num_programs


def _launch_fused(
    updates: Sequence[_FusedUpdate],
    index: Tensor,
    hparams: Tensor,
    num_programs: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    table_size: int,
) -> None:
    if len(updates) > table_size or table_size & (table_size - 1):
        raise ValueError(
            f"a fused AdamWBF16 launch searches a power-of-two table no smaller than its tensors: got a table of "
            f"{table_size} for {len(updates)} tensors"
        )
    tensors = updates[0].tensors
    p, grad = tensors[:2]
    if len(tensors) > len(_ROLE_ROWS):
        kernel = _adam_fp32_remainder_kernel
    else:
        kernel = _adam_fp32_kernel if p.dtype == torch.float32 else _adam_bf16_sr_kernel
        if kernel is _adam_fp32_kernel and tensors[2].dtype == BF16_MOMENT_DTYPE:
            kernel = _adam_fp32_bf16_moments_kernel
    options = {"enable_fp_fusion": False} if kernel is not _adam_bf16_sr_kernel else {}
    kernel[(num_programs,)](
        *tensors,
        index,
        hparams,
        len(updates),
        grad_scale if grad_scale is not None else grad,
        skip if skip is not None else grad,
        HAS_GRAD_SCALE=grad_scale is not None,
        HAS_SKIP=skip is not None,
        TABLE_SIZE=table_size,
        BLOCKS_PER_PROGRAM=_BLOCKS_PER_PROGRAM,
        BLOCK_SIZE=SR_BLOCK_SIZE,
        num_warps=_ADAM_NUM_WARPS,
        maxnreg=_ADAM_MAX_REGISTERS,
        **options,
        **_specialization(update.divisible for update in updates),
    )


@functools.cache
def _tensors_per_launch(device: torch.device) -> int:
    if torch.cuda.get_device_capability(device) in _MULTI_TENSOR_LAUNCH_CAPABILITIES:
        return _MAX_TENSORS_PER_LAUNCH
    return 1


def _fused_adam_bf16_step(updates: Sequence[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
    """Step non-empty ``updates``, at most :func:`_tensors_per_launch` sharing a group key, in one kernel launch."""
    index, hparams, num_programs = _launch_tables(updates)
    device = updates[0].tensors[0].device
    # A pageable copy would synchronize the stream at the step's head.
    index = index.pin_memory().to(device, non_blocking=True)
    hparams = hparams.pin_memory().to(device, non_blocking=True)
    _launch_fused(updates, index, hparams, num_programs, grad_scale, skip, _tensors_per_launch(device))


def _scaled_grad(grad: Tensor, grad_scale: Tensor | None) -> Tensor:
    return grad if grad_scale is None else grad * grad_scale


def _eager_adam_bf16_step(
    p: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
):
    """Eager Adam step for one bf16 parameter, seeding its two SR writes with ``sr_seeds``."""
    easq_seed, weight_seed = sr_seeds
    p_data = to_local(p).detach()
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()
    exp_avg = to_local(exp_avg)
    exp_avg_sq = to_local(exp_avg_sq)

    # In fp32, as in the kernel, since in-place bf16 ops would lose small gradients.
    ea_fp32 = exp_avg.float()
    ea_fp32.mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    write_unless_skipped(exp_avg, ea_fp32.bfloat16(), skip)

    easq_fp32 = exp_avg_sq.float()
    easq_fp32.mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)

    # sqrt() stays out of place, as the SR store below reads the un-rounded second moment.
    p_fp32 = p_data.float() * wd_factor
    denom = easq_fp32.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea_fp32, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq_fp32, seed=easq_seed), skip)
    write_unless_skipped(p_data, stochastic_round_to_bf16(p_fp32, seed=weight_seed), skip)
    # A DTensor's copy_ bumps only the local shard's counter, not the wrapper's cached_fake_quant reads.
    torch.autograd.graph.increment_version(p)


def _eager_adam_fp32_step(
    p_data: Tensor,
    grad: Tensor,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
    group: dict,
    step: int,
    grad_scale: Tensor | None,
    skip: Tensor | None,
    flagged_operands: dict[torch.dtype, tuple[Tensor, ...]],
) -> None:
    """The eager update of one parameter's local shards in place. ``flagged_operands`` caches the skip flag's 0-dim
    operands per dtype for the group."""
    beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, step)
    grad_fp32 = _scaled_grad(grad, grad_scale).float()
    ea_decay, easq_decay, p_decay, denom_eps = beta1, beta2, wd_factor, eps
    if skip is not None:
        if p_data.dtype not in flagged_operands:
            flagged_operands[p_data.dtype] = _flagged_fp32_operands(skip, p_data.dtype, beta1, beta2, wd_factor, eps)
        skipped_grad, ea_decay, easq_decay, p_decay, denom_eps = flagged_operands[p_data.dtype]
        # A select, as a non-finite gradient survives multiplication by zero.
        grad_fp32 = torch.where(skip, skipped_grad, grad_fp32)
    exp_avg.mul_(ea_decay).add_(grad_fp32, alpha=1.0 - beta1)
    exp_avg_sq.mul_(easq_decay).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
    if group["weight_decay"] != 0.0:
        p_data.mul_(p_decay)
    denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
    p_data.addcdiv_(exp_avg, denom, value=-step_size)


_fp32_eager_logged: set[Hashable] = set()


class _FusedFp32Mismatch(RuntimeError):
    """The fused fp32 kernel's result on copies of one shard differs from the eager update's."""


def _close(actual: Tensor, reference: Tensor, atol: float, rtol: float = 1e-4) -> bool:
    """Equal within ``rtol`` relative and ``atol``; a NaN never is."""
    return torch.allclose(actual, reference, rtol=rtol, atol=atol)


def _verify_fused_fp32(
    updates: Sequence[_FusedUpdate], group: dict, step: int, grad_scale: Tensor | None, skip: Tensor | None
) -> None:
    """Run the fused kernel and the eager update on copies of the smallest shard of the first launch, and raise
    :class:`_FusedFp32Mismatch` when they differ. The one synchronization is paid once, on the first step."""
    smallest = min(updates, key=lambda update: update.tensors[0].numel())
    fused = tuple(tensor.detach().clone() for tensor in smallest.tensors)
    eager = tuple(tensor.detach().clone() for tensor in smallest.tensors)
    narrow = fused[2].dtype == BF16_MOMENT_DTYPE
    if narrow:
        # HALO_BF16_MOMENTS: the reference holds the moments in fp32, as the kernel widens them; the kernel's stored
        # moments are stochastically rounded, so they are compared to within one bf16 step, the weight step exactly.
        eager = (*eager[:2], eager[2].float(), eager[3].float())
    moment_rtol = 2.0**-6 if narrow else 1e-4
    weight_before = fused[0].clone()
    _fused_adam_bf16_step([smallest._replace(tensors=fused, divisible=_divisibility(fused))], grad_scale, skip)
    # A bf16 gradient (a compact expert gradient) is widened before the scale multiplies it, as the kernel reads it.
    _eager_adam_fp32_step(eager[0], eager[1].float(), eager[2], eager[3], group, step, grad_scale, skip, {})
    # The weight moves by about lr, far below its own rounding band, so its step is compared, not its value.
    moved_fused, moved_eager = fused[0] - weight_before, eager[0] - weight_before
    checks = {
        "weight step": _close(
            moved_fused, moved_eager, 1e-3 * moved_eager.abs().max().item() + 2e-7 * weight_before.abs().max().item()
        ),
        "exp_avg": _close(fused[2].float(), eager[2], 1e-6 * eager[2].abs().max().item(), moment_rtol),
        "exp_avg_sq": _close(fused[3].float(), eager[3], 1e-6 * eager[3].abs().max().item(), moment_rtol),
    }
    if not all(checks.values()):
        raise _FusedFp32Mismatch(
            "differs from the eager update on " + ", ".join(k for k, ok in checks.items() if not ok)
        )


def _fp32_eager_reason(p: Tensor, fused_enabled: bool, shards: Sequence[Tensor] | None) -> str:
    """Why an fp32 parameter takes the eager update, for the one summary line."""
    if not fused_enabled:
        return "the fused fp32 step is off (HALO_FUSED_FP32_ADAMW=0, use_triton=False, or disabled after a failure)"
    if not p.is_cuda:
        return "the parameter is not on CUDA"
    return "a local shard is not fp32 on the weight's device with the weight's shape and contiguous: " + ", ".join(
        f"{t.dtype}/{t.device.type}/contiguous={t.is_contiguous()}" for t in shards or ()
    )


def _narrow_restored_moments(optimizer: "AdamWBF16") -> None:
    """Store a restored fp32 parameter's moments in bf16 again: ``Optimizer.load_state_dict`` casts every floating
    state tensor to its parameter's dtype, so a checkpoint of a bf16-moments run comes back fp32 and one of an fp32
    run is rounded to nearest here, once."""
    for p, state in optimizer.state.items():
        if p.dtype != torch.float32:
            continue
        for key in ("exp_avg", "exp_avg_sq"):
            value = state.get(key)
            if torch.is_tensor(value) and value.dtype != BF16_MOMENT_DTYPE:
                state[key] = value.to(BF16_MOMENT_DTYPE)


def _eager_bf16_moments_step(
    p: Tensor,
    grad: Tensor,
    state: dict,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    sr_seeds: tuple[int, int],
    grad_scale: Tensor | None = None,
    skip: Tensor | None = None,
) -> None:
    """Eager fp32 AdamW step whose two moments are stored in bf16: both are read widened to fp32, updated by the fp32
    chain, and written back stochastically rounded. The weight reads the un-rounded moments and stays fp32, so a
    run that is fp32 here and one that stores fp32 moments differ in the state's rounding alone."""
    ea_seed, easq_seed = sr_seeds
    p_data = to_local(p).detach()
    exp_avg, exp_avg_sq = to_local(state["exp_avg"]), to_local(state["exp_avg_sq"])
    grad_fp32 = _scaled_grad(to_local(grad), grad_scale).float()

    ea = exp_avg.float().mul_(beta1).add_(grad_fp32, alpha=1.0 - beta1)
    easq = exp_avg_sq.float().mul_(beta2).addcmul_(grad_fp32, grad_fp32, value=1.0 - beta2)
    # A fresh buffer, so a skipped step writes no weight: ``Tensor.float`` on an fp32 tensor is the tensor itself.
    p_fp32 = p_data * wd_factor
    denom = easq.sqrt().div_(bc2_sqrt).add_(eps)
    p_fp32.addcdiv_(ea, denom, value=-step_size)
    del denom

    write_unless_skipped(exp_avg, stochastic_round_to_bf16(ea, seed=ea_seed), skip)
    write_unless_skipped(exp_avg_sq, stochastic_round_to_bf16(easq, seed=easq_seed), skip)
    write_unless_skipped(p_data, p_fp32, skip)
    torch.autograd.graph.increment_version(p)


def _eager_adam_remainder_step(
    p: Tensor,
    state: dict,
    step_size: float,
    bc2_sqrt: float,
    eps: float,
    wd_factor: float,
    beta1: float,
    beta2: float,
    grad_scale: Tensor | None,
    skip: Tensor | None,
) -> None:
    """The eager fp32 update of one remainder master: rebuild the fp32 value, step it as an fp32 parameter steps, store
    its bf16 half and remainder. The gradient is widened before the clip scale multiplies it, so the scaled gradient is
    not rounded to bf16 as the bf16 parameters' eager step rounds it."""
    p_high = to_local(p).detach()
    remainder = to_local(state[REMAINDER_KEY])
    exp_avg = to_local(state["exp_avg"])
    exp_avg_sq = to_local(state["exp_avg_sq"])
    grad = to_local(p.grad).float()
    if grad_scale is not None:
        grad = grad * grad_scale
    master = join_fp32(p_high, remainder)
    if skip is not None:
        # The identity decays and an infinite eps, as the fp32 eager step flags a skipped step.
        flagged = _flagged_fp32_operands(skip, torch.float32, beta1, beta2, wd_factor, eps)
        skipped_grad, beta1_decay, beta2_decay, master_decay, denom_eps = flagged
        grad = torch.where(skip, skipped_grad, grad)
    else:
        beta1_decay, beta2_decay, master_decay, denom_eps = beta1, beta2, wd_factor, eps
    exp_avg.mul_(beta1_decay).add_(grad, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2_decay).addcmul_(grad, grad, value=1.0 - beta2)
    master.mul_(master_decay)
    denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(denom_eps)
    master.addcdiv_(exp_avg, denom, value=-step_size)
    new_high, new_remainder = split_fp32(master)
    write_unless_skipped(p_high, new_high, skip)
    write_unless_skipped(remainder, new_remainder, skip)
    torch.autograd.graph.increment_version(p)


def _stash_remainder_state(optimizer: "AdamWBF16", state_dict: dict) -> None:
    """torch's ``load_state_dict`` casts every floating state tensor to its parameter's dtype and moves every other to
    its device, which would turn a remainder master's int16 remainder and fp32 moments into bf16. Keep the saved
    tensors of those parameters for :func:`_restore_remainder_state`, which puts them back as saved."""
    saved_state = state_dict["state"]
    stash = {}
    for saved_group, group in zip(state_dict["param_groups"], optimizer.param_groups, strict=False):
        for saved_id, p in zip(saved_group["params"], group["params"], strict=False):
            if is_remainder_master(p) and saved_id in saved_state:
                stash[p] = {key: value for key, value in saved_state[saved_id].items() if torch.is_tensor(value)}
    optimizer._exact_state = stash


def _restore_remainder_state(optimizer: "AdamWBF16") -> None:
    stash, optimizer._exact_state = optimizer._exact_state, {}
    for p, saved in stash.items():
        state = optimizer.state[p]
        local = to_local(p)
        for key, value in saved.items():
            if key != "step":
                state[key] = value.to(device=local.device)


class AdamWBF16(DeviceStepSkipMixin, torch.optim.Optimizer):
    """AdamW with stochastic rounding for bf16 and a fused step for contiguous CUDA shards. ``HALO_FUSED_FP32_ADAMW=0``
    keeps fp32 shards on the eager update, as does a failure of the fused fp32 kernel (its first launch is checked
    against the eager update on a copy of one shard): the optimizer logs it and goes on eagerly. ``HALO_BF16_MOMENTS=1``
    stores the fp32 shards' moments in bf16 (default off)."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_triton: bool = True,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2: {betas[1]}")

        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
        require_param_names(self.param_groups, type(self).__name__)
        self._use_triton = use_triton
        self._fused_fp32 = use_triton and env_flag("HALO_FUSED_FP32_ADAMW", default=True)
        self._bf16_moments = env_flag("HALO_BF16_MOMENTS", default=False)
        if self._bf16_moments:
            logger.warning(
                "HALO_BF16_MOMENTS=1: AdamWBF16 stores the moments of every fp32 parameter in bf16, "
                "stochastically rounded (exp_avg and exp_avg_sq), 4 B fewer per parameter than fp32 moments; "
                "remainder masters (HALO_BF16_REMAINDER_MASTER) keep their fp32 moments"
            )
            # A restored state dict is cast to each parameter's dtype, which would widen the moments back to fp32.
            self.register_load_state_dict_post_hook(_narrow_restored_moments)
        self._fp32_verified = False
        self._fp32_reported = False
        self._grad_scale: Tensor | None = None
        self._exact_state: dict[Tensor, dict[str, Tensor]] = {}
        self.register_load_state_dict_pre_hook(_stash_remainder_state)
        self.register_load_state_dict_post_hook(_restore_remainder_state)
        self._compact_expert_gradients: list[CompactExpertGradient] = []

    def store_compact_expert_gradients(self, params: Sequence[Tensor], divisor: int) -> None:
        """Register fp32 masters whose one bf16 dW is consumed directly by clipping and the optimizer."""
        if self._compact_expert_gradients:
            return
        if any(is_remainder_master(p) for p in params):
            raise ValueError(
                "Compact expert gradients cannot be stored for a remainder master: with the remainder master on "
                "(HALO_BF16_REMAINDER_MASTER, on unless 0) the expert gradients are already bf16. Unset "
                "HALO_MISTRAL_BF16_EXPERT_GRADS or set HALO_BF16_REMAINDER_MASTER=0."
            )
        stepped = {id(p) for group in self.param_groups for p in group["params"]}
        if not (0 < divisor <= 2**16 and divisor.bit_count() == 1) or any(
            id(p) not in stepped or p.dtype != torch.float32 for p in params
        ):
            raise ValueError("Compact expert gradients require fp32 AdamWBF16 masters and a power-of-two EP divisor.")
        for p in params:
            storage = CompactExpertGradient(divisor)
            vars(p)["_halo_compact_expert_gradient"] = storage
            self._compact_expert_gradients.append(storage)

    def defer_grad_scale(self, scale: Tensor) -> None:
        """Multiply every gradient by ``scale`` (a device fp32 scalar) once, inside the next :meth:`step`. Each is
        scaled exactly as ``grad.mul_(scale)`` would, product rounded to its dtype, so the step matches clip-then-step
        bit for bit and bf16 rounding absorbs the coefficient's last-bit run-to-run noise as the in-place clip does."""
        self._grad_scale = scale.detach().to(dtype=torch.float32).reshape(())

    def zero_grad(self, set_to_none: bool = True) -> None:
        # A scale deferred for gradients that are being discarded must not reach the next step's.
        self._grad_scale = None
        for storage in self._compact_expert_gradients:
            storage.grad = None
        super().zero_grad(set_to_none=set_to_none)

    def _group_of(self, p: Tensor) -> dict:
        return next(group for group in self.param_groups if any(q is p for q in group["params"]))

    def _launch(self, launch: list[_FusedUpdate], grad_scale: Tensor | None, skip: Tensor | None) -> None:
        """One fused launch. An fp32 launch that fails, in the first-launch check, its compile or its launch, takes the
        eager update instead and switches the fused fp32 step off."""
        if launch[0].tensors[0].dtype != torch.float32:
            _fused_adam_bf16_step(launch, grad_scale, skip)
            return
        if self._fused_fp32:
            try:
                if not self._fp32_verified:
                    group = self._group_of(launch[0].param)
                    _verify_fused_fp32(launch, group, self.state[launch[0].param]["step"], grad_scale, skip)
                    self._fp32_verified = True
                _fused_adam_bf16_step(launch, grad_scale, skip)
                return
            except Exception as error:
                # The failure is the loud line; the summary of eager parameters would repeat it.
                self._fused_fp32 = False
                self._fp32_reported = True
                logger.warning(
                    "AdamWBF16: the fused fp32 step failed (%s: %s); this and every later fp32 update runs eagerly.",
                    type(error).__name__,
                    str(error)[:500],
                )
        flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
        for update in launch:
            p, grad, exp_avg, exp_avg_sq = update.tensors
            state = self.state[update.param]
            group = self._group_of(update.param)
            if exp_avg.dtype == BF16_MOMENT_DTYPE:
                name = next(n for q, n in zip(group["params"], group["param_names"], strict=True) if q is update.param)
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                _eager_bf16_moments_step(
                    update.param,
                    grad.float(),
                    state,
                    step_size,
                    bc2_sqrt,
                    eps,
                    wd_factor,
                    beta1,
                    beta2,
                    sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                    grad_scale,
                    skip,
                )
                continue
            _eager_adam_fp32_step(
                p.detach(),
                grad.float(),
                exp_avg,
                exp_avg_sq,
                self._group_of(update.param),
                state["step"],
                grad_scale,
                skip,
                flagged_operands,
            )

    def _report_fp32(self, fused: list[int], eager: dict[str, list[tuple[str, int]]]) -> None:
        """One line, the first step an fp32 parameter takes the eager update, saying how many did and why."""
        if not eager:
            return
        self._fp32_reported = True
        took = sum(len(items) for items in eager.values())
        elements = sum(n for items in eager.values() for _, n in items)
        reasons = "; ".join(
            f"{len(items)} ({', '.join(name for name, _ in items[:3])}{', ...' if len(items) > 3 else ''}): {reason}"
            for reason, items in eager.items()
        )
        warn_once(
            logger,
            _fp32_eager_logged,
            frozenset(eager),
            "AdamWBF16: %d fp32 params (%.1fM elements) took the eager update and %d (%.1fM) the fused step. %s",
            took,
            elements / 1e6,
            len(fused),
            sum(fused) / 1e6,
            reasons,
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        grad_scale, self._grad_scale = self._grad_scale, None
        skip = self._take_step_skip(self.param_groups)
        # A full launch goes out at once, so the GPU starts on it while the host builds the rest.
        pending: dict[tuple, list[_FusedUpdate]] = defaultdict(list)
        fused_params = []
        fp32_fused: list[int] = []
        fp32_eager: dict[str, list[tuple[str, int]]] = {}
        scales = {1: grad_scale}
        for group in self.param_groups:
            # They carry the group's hyperparameters, so they live per group (and dtype).
            flagged_operands: dict[torch.dtype, tuple[Tensor, ...]] = {}
            for p, name in zip(group["params"], group["param_names"], strict=True):
                # A param with no grad counts too, so replicas whose grad presence differs agree on its seed's step.
                state = self.state[p]
                remainder = is_remainder_master(p)
                if not state:
                    state["step"] = 0
                    if remainder:
                        state.update(new_remainder_state(p))
                    else:
                        moment_dtype = (
                            BF16_MOMENT_DTYPE if self._bf16_moments and p.dtype == torch.float32 else p.dtype
                        )
                        state["exp_avg"] = torch.zeros_like(p, dtype=moment_dtype)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=moment_dtype)
                state["step"] += 1
                grad = p.grad
                divisor = 1
                is_compact = False
                storage = compact_expert_gradient(p)
                if storage is not None and storage.grad is not None:
                    if grad is not None:
                        raise RuntimeError("A compact expert master received both a native and a compact gradient.")
                    grad, storage.grad = storage.grad, None
                    is_compact = True
                    divisor = storage.divisor
                    if divisor not in scales:
                        # Both power-of-two divisions are exact before the clipped fp32 product rounds.
                        scales[divisor] = (
                            grad_scale.div(divisor)
                            if grad_scale is not None
                            else torch.full((), 1.0 / divisor, device=grad.device, dtype=torch.float32)
                        )
                if grad is None:
                    continue

                tensors = None
                unfused = None
                if p.is_cuda and (
                    (p.dtype == torch.bfloat16 and self._use_triton and not remainder)
                    or (p.dtype == torch.float32 and self._fused_fp32)
                    or (remainder and self._use_triton and self._fused_fp32)
                ):
                    tensors = _remainder_shards(p, state) if remainder else _local_shards(p, state, grad)
                    local_shape = tensors[0].shape
                    if remainder:
                        # The weight and gradient keep the run's dtypes; the moments and the remainder their own.
                        exact = all(
                            t.shape == local_shape and t.is_contiguous() and t.device == p.device for t in tensors
                        )
                        exact = exact and tensors[2].dtype == tensors[3].dtype == torch.float32
                        exact = exact and tensors[4].dtype == torch.int16 and tensors[1].dtype in _FUSED_GRAD_DTYPES
                        tensors = tensors if exact else None
                    elif p.dtype == torch.float32 and not _fp32_shards_steppable(p, tensors, compact=is_compact):
                        unfused, tensors = tensors, None
                if tensors is not None:
                    fused_params.append(p)
                    update = _fused_update(p, name, state, group, tensors)
                    if p.dtype == torch.float32 and not self._fp32_reported:
                        fp32_fused.append(p.numel())
                    if not update.tensors[0].numel():
                        continue
                    launch = pending[(divisor, update.group_key)]
                    launch.append(update)
                    if len(launch) == _tensors_per_launch(update.tensors[0].device):
                        self._launch(launch, scales[divisor], skip)
                        launch.clear()
                    continue
                beta1, beta2, step_size, bc2_sqrt, eps, wd_factor = _step_hparams(group, state["step"])
                if remainder:
                    _eager_adam_remainder_step(
                        p, state, step_size, bc2_sqrt, eps, wd_factor, beta1, beta2, grad_scale, skip
                    )
                    continue
                if p.dtype == torch.bfloat16:
                    _eager_adam_bf16_step(
                        p,
                        grad,
                        state["exp_avg"],
                        state["exp_avg_sq"],
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        grad_scale,
                        skip,
                    )
                    continue

                # _foreach_* cannot mix FSDP2 DTensor params with plain tensors. All four tensors share one sharding,
                # so the pointwise update on local shards writes through.
                if p.dtype == torch.float32 and not self._fp32_reported:
                    reason = _fp32_eager_reason(p, self._fused_fp32, unfused)
                    fp32_eager.setdefault(reason, []).append((name, p.numel()))
                grad_local = to_local(grad)
                if is_compact:
                    # The clip scale and the EP divide multiply the widened gradient, as the fused kernel reads it.
                    grad_local = grad_local.float()
                if p.dtype == torch.float32 and state["exp_avg"].dtype == BF16_MOMENT_DTYPE:
                    _eager_bf16_moments_step(
                        p,
                        grad_local,
                        state,
                        step_size,
                        bc2_sqrt,
                        eps,
                        wd_factor,
                        beta1,
                        beta2,
                        sr_seed_pair(_SR_KEY, state["step"], sr_param_index(name)),
                        scales[divisor],
                        skip,
                    )
                    continue
                _eager_adam_fp32_step(
                    to_local(p).detach(),
                    grad_local,
                    to_local(state["exp_avg"]),
                    to_local(state["exp_avg_sq"]),
                    group,
                    state["step"],
                    scales[divisor],
                    skip,
                    flagged_operands,
                )

        for (divisor, _key), launch in pending.items():
            if launch:
                self._launch(launch, scales[divisor], skip)
        self._report_fp32(fp32_fused, fp32_eager)
        if fused_params:
            torch.autograd.graph.increment_version(fused_params)
        return loss


def adamw_bf16_optimizer_from_args(model: torch.nn.Module, args: Any, decay_parameters: Sequence[str]):
    # Two groups even when one is empty, as the count defines the index space of a saved state dict.
    grouped = decay_groups(model.named_parameters(), decay_parameters, args.weight_decay, keep_empty=True)
    optimizer = AdamWBF16(
        grouped,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_epsilon,
        weight_decay=args.weight_decay,
    )
    if is_global_main_process():
        remainder_count = sum(p.numel() for g in grouped for p in g["params"] if is_remainder_master(p))
        bf16_params = [
            p for g in grouped for p in g["params"] if p.dtype == torch.bfloat16 and not is_remainder_master(p)
        ]
        bf16_count = sum(p.numel() for p in bf16_params)
        fp32_count = sum(p.numel() for g in grouped for p in g["params"] if p.dtype == torch.float32)
        launch_device = next((p.device for p in bf16_params if p.is_cuda), None)
        bf16_step = (
            "eager step"
            if launch_device is None
            else f"fused Triton step, up to {_tensors_per_launch(launch_device)} per launch"
        )
        fp32_on_cuda = any(p.is_cuda for g in grouped for p in g["params"] if p.dtype == torch.float32)
        fp32_step = "fused Triton step" if fp32_on_cuda and optimizer._fused_fp32 else "eager step"
        fp32_moments = "bf16 moments, SR" if optimizer._bf16_moments else "fp32 moments"
        logger.info(
            f"✓ AdamWBF16 optimizer: {bf16_count / 1e6:.1f}M bf16 params (SR, {bf16_step}), "
            f"{fp32_count / 1e6:.1f}M fp32 params ({fp32_step}, {fp32_moments})"
        )
        if remainder_count:
            logger.warning(
                f"✓ AdamWBF16 optimizer: {remainder_count / 1e6:.1f}M expert params are bf16 weights with an int16 "
                f"remainder (fp32 master, fp32 moments, {'fused step' if optimizer._fused_fp32 else 'eager step'})"
            )
    return optimizer
