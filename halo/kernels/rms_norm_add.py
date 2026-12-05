"""Gemma 4's norm and add chains as one kernel each, one program per row: the single branch form
``residual + post_norm(branch)``, the two branch form
``residual + post_norm(post_norm_1(first) + post_norm_2(second))`` that closes the decoder layer, and the router's pair
of norms over one tensor, which share a mean square.
"""

from __future__ import annotations

# Notes moved from the module docstring (the docstring convention is five lines):
# Each kernel is entered once per row of the plane, a block wide as the next power of two at or above the hidden size,
# so the grid is parallel over rows and each program's whole working set is one row (2,816 bf16 is 5.6 KB). One reduction
# per norm, ``tl.sum`` over a one dimensional fp32 block of elementwise products: no axis of a reduction is a matrix
# product, which keeps the mean square out of a tf32 tensor core dot. ``tests/cpu/kernels/test_gemma4_fused_chains.py``
# compiles every kernel for sm90 and inspects the ``ttgir`` for ``tt.dot`` and ``tf32``, so a lowering that grew one
# fails the CPU tier.
#
# The roundings are the eager chain's: every intermediate that ``modeling_gemma4`` materializes is cast to the plane's
# dtype here, at the same point, so a fused chain equals the modules it replaces. ``round_to`` performs those casts,
# in fp32 bits for bf16 because Triton's interpreter truncates toward zero on ``to(tl.bfloat16)`` where hardware and
# torch round to nearest even, so a cast written as a cast would compare equal to the eager chain only once compiled.
# The mean square takes ``tl.rsqrt`` where ``modeling_gemma4`` takes ``torch.pow(mean_squared, -0.5)``, a last bit of
# fp32 that the tests hold as a residue against an fp64 reference rather than as a bitwise equality.
#
# ``scale`` is ``Gemma4TextDecoderLayer.layer_scalar``, folded into the epilogue that writes the layer's output:
# ``hidden_states *= self.layer_scalar`` is one full plane pass a layer, and folding it round-trips exactly because the
# sum is cast to the plane's dtype before the multiply, as the eager form has it. It arrives as a one element tensor, so
# no layer call reads a device value on the host.

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.distributed.tensor import DTensor, distribute_tensor

# Every dtype a plane the fused chain reads can hold. The kernels upcast to fp32 and cast back once per plane.
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Rows whose fp32 products a weight gradient holds at once.
_WEIGHT_GRAD_ROWS = 4096


def block_width(hidden: int) -> int:
    """One program's columns: the next power of two at or above the hidden size, as ``tl.arange`` takes."""
    return triton.next_power_of_2(hidden)


def kernel_weight(weight: torch.Tensor) -> torch.Tensor | None:
    """``weight`` as a plain tensor a Triton kernel can address, or ``None`` when this call cannot be fused: a sharded
    parameter the layer's forward has not all-gathered, or a parameter with no device storage of its own."""
    local = weight._local_tensor if isinstance(weight, DTensor) else weight
    if local.numel() != weight.numel() or local.data_ptr() == 0:
        return None
    return local


def match_layout(gradient: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``gradient`` as ``like``'s gradient: an FSDP2 parameter takes a DTensor of its own mesh and placements, and the
    fused chain's weight gradient is a sum over rows every rank computes identically, so the shard is local and
    collective-free."""
    gradient = gradient.to(like.dtype)
    data = like.data if isinstance(like, torch.nn.Parameter) else like
    if isinstance(data, DTensor):
        return distribute_tensor(gradient, data.device_mesh, data.placements, src_data_rank=None)
    return gradient


@triton.jit
def round_to(x, dtype: tl.constexpr):
    """``x`` as it stands after a cast to ``dtype``, widened back to fp32.

    A bf16 cast is round to nearest even, and Triton's interpreter truncates toward zero instead. Rounding in fp32 bits
    costs two integers and makes the interpreted kernel produce the bits the compiled one does: the mantissa gains the
    round bit and the low mantissa bit, the low sixteen bits are then dropped, and the result is exactly a bf16, so the
    cast at a store that follows is exact under either rounding."""
    if dtype == tl.bfloat16:
        bits = x.to(tl.int32, bitcast=True)
        bits = bits + (0x7FFF + ((bits >> 16) & 1))
        return ((bits >> 16) << 16).to(tl.float32, bitcast=True)
    return x.to(dtype).to(tl.float32)


@triton.jit
def _single_fwd_kernel(
    branch_ptr, residual_ptr, weight_ptr, out_ptr, rstd_ptr, scale_ptr, eps, HIDDEN: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    keep = cols < HIDDEN
    base = row * HIDDEN
    dtype = out_ptr.dtype.element_ty
    branch = tl.load(branch_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / HIDDEN + eps)
    tl.store(rstd_ptr + row, rstd)
    weight = tl.load(weight_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    normalized = round_to(branch * rstd * weight, dtype)
    residual = tl.load(residual_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    summed = round_to(residual + normalized, dtype)
    if scale_ptr is not None:
        summed = summed * tl.load(scale_ptr).to(tl.float32)
    tl.store(out_ptr + base + cols, round_to(summed, dtype).to(dtype), mask=keep)


@triton.jit
def _single_bwd_kernel(
    grad_ptr, branch_ptr, weight_ptr, rstd_ptr, dbranch_ptr, dresidual_ptr, scale_ptr,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # With y = r * x * w and r = rsqrt(mean(x^2) + eps): dx = r * w * dy - x * r^3 * mean(w * dy * x).
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    keep = cols < HIDDEN
    base = row * HIDDEN
    plane = dresidual_ptr.dtype.element_ty
    grad = tl.load(grad_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    if scale_ptr is not None:
        grad = grad * tl.load(scale_ptr).to(tl.float32)
    tl.store(dresidual_ptr + base + cols, round_to(grad, plane).to(plane), mask=keep)
    branch = tl.load(branch_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    coefficient = rstd * rstd * rstd * tl.sum(grad * weight * branch, axis=0) / HIDDEN
    dbranch = grad * weight * rstd - branch * coefficient
    tl.store(dbranch_ptr + base + cols, round_to(dbranch, plane).to(plane), mask=keep)


@triton.jit
def _dual_fwd_kernel(
    first_ptr, second_ptr, residual_ptr, weight1_ptr, weight2_ptr, weight3_ptr, out_ptr, summed_ptr,
    rstd1_ptr, rstd2_ptr, rstd3_ptr, scale_ptr, eps, HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    keep = cols < HIDDEN
    base = row * HIDDEN
    dtype = out_ptr.dtype.element_ty
    weight1 = tl.load(weight1_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    weight2 = tl.load(weight2_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    weight3 = tl.load(weight3_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    first = tl.load(first_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    rstd1 = tl.rsqrt(tl.sum(first * first, axis=0) / HIDDEN + eps)
    second = tl.load(second_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    rstd2 = tl.rsqrt(tl.sum(second * second, axis=0) / HIDDEN + eps)
    tl.store(rstd1_ptr + row, rstd1)
    tl.store(rstd2_ptr + row, rstd2)
    normalized1 = round_to(first * rstd1 * weight1, dtype)
    normalized2 = round_to(second * rstd2 * weight2, dtype)
    summed = round_to(normalized1 + normalized2, dtype)
    tl.store(summed_ptr + base + cols, summed.to(dtype), mask=keep)
    rstd3 = tl.rsqrt(tl.sum(summed * summed, axis=0) / HIDDEN + eps)
    tl.store(rstd3_ptr + row, rstd3)
    normalized3 = round_to(summed * rstd3 * weight3, dtype)
    residual = tl.load(residual_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    combined = round_to(residual + normalized3, dtype)
    if scale_ptr is not None:
        combined = combined * tl.load(scale_ptr).to(tl.float32)
    tl.store(out_ptr + base + cols, round_to(combined, dtype).to(dtype), mask=keep)


@triton.jit
def _dual_bwd_kernel(
    grad_ptr, first_ptr, second_ptr, summed_ptr, weight1_ptr, weight2_ptr, weight3_ptr,
    rstd1_ptr, rstd2_ptr, rstd3_ptr, dfirst_ptr, dsecond_ptr, dresidual_ptr, scale_ptr,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    keep = cols < HIDDEN
    base = row * HIDDEN
    grad = tl.load(grad_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    if scale_ptr is not None:
        grad = grad * tl.load(scale_ptr).to(tl.float32)
    plane = dresidual_ptr.dtype.element_ty
    tl.store(dresidual_ptr + base + cols, round_to(grad, plane).to(plane), mask=keep)
    weight1 = tl.load(weight1_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    weight2 = tl.load(weight2_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    weight3 = tl.load(weight3_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    rstd1 = tl.load(rstd1_ptr + row)
    rstd2 = tl.load(rstd2_ptr + row)
    rstd3 = tl.load(rstd3_ptr + row)
    summed = tl.load(summed_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    # The sum enters one norm, and both branch norms take its gradient unchanged: the add is linear.
    grad3 = grad * weight3
    coefficient3 = rstd3 * rstd3 * rstd3 * tl.sum(grad3 * summed, axis=0) / HIDDEN
    grad_summed = grad3 * rstd3 - summed * coefficient3
    first = tl.load(first_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    coefficient1 = rstd1 * rstd1 * rstd1 * tl.sum(grad_summed * weight1 * first, axis=0) / HIDDEN
    tl.store(
        dfirst_ptr + base + cols,
        round_to(grad_summed * weight1 * rstd1 - first * coefficient1, plane).to(plane),
        mask=keep,
    )
    second = tl.load(second_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    coefficient2 = rstd2 * rstd2 * rstd2 * tl.sum(grad_summed * weight2 * second, axis=0) / HIDDEN
    tl.store(
        dsecond_ptr + base + cols,
        round_to(grad_summed * weight2 * rstd2 - second * coefficient2, plane).to(plane),
        mask=keep,
    )


@triton.jit
def _router_split_fwd_kernel(
    flat_ptr, scale_ptr, pre_weight_ptr, router_ptr, pre_ptr, rstd_ptr, normed_ptr, root_size, eps,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    # One mean square, two norms: the router's weightless one and its two scale multiplies, and the second
    # pre-feedforward norm with its weight.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    keep = cols < HIDDEN
    base = row * HIDDEN
    dtype = router_ptr.dtype.element_ty
    flat = tl.load(flat_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(flat * flat, axis=0) / HIDDEN + eps)
    tl.store(rstd_ptr + row, rstd)
    normalized = round_to(flat * rstd, dtype)
    tl.store(normed_ptr + base + cols, normalized.to(dtype), mask=keep)
    # ``hidden_states * self.scale * self.scalar_root_size``: two multiplies, two roundings.
    scale = tl.load(scale_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    scaled = round_to(normalized * scale, dtype)
    tl.store(router_ptr + base + cols, round_to(scaled * root_size, dtype).to(dtype), mask=keep)
    pre_weight = tl.load(pre_weight_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    tl.store(pre_ptr + base + cols, round_to(flat * rstd * pre_weight, dtype).to(dtype), mask=keep)


@triton.jit
def _router_split_bwd_kernel(
    router_grad_ptr, pre_grad_ptr, flat_ptr, scale_ptr, pre_weight_ptr, rstd_ptr, normed_ptr,
    dflat_ptr, scale_partials_ptr, pre_partials_ptr, root_size, HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    keep = cols < HIDDEN
    base = row * HIDDEN
    weight_dtype = dflat_ptr.dtype.element_ty
    normed = tl.load(normed_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    pre_weight = tl.load(pre_weight_ptr + cols, mask=keep, other=0.0).to(tl.float32)
    flat = tl.load(flat_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + row)
    router_grad = tl.load(router_grad_ptr + base + cols, mask=keep, other=0.0).to(tl.float32) * root_size
    pre_grad = tl.load(pre_grad_ptr + base + cols, mask=keep, other=0.0).to(tl.float32)
    if scale_partials_ptr is not None:
        scale_ty = scale_partials_ptr.dtype.element_ty
        tl.store(scale_partials_ptr + base + cols, round_to(router_grad * normed, scale_ty).to(scale_ty), mask=keep)
    if pre_partials_ptr is not None:
        # The eager pre-feedforward norm multiplies its weight into the fp32 normed value and casts once, so this
        # weight's gradient takes that value, not the router's rounded copy of it.
        pre_ty = pre_partials_ptr.dtype.element_ty
        tl.store(pre_partials_ptr + base + cols, round_to(pre_grad * (flat * rstd), pre_ty).to(pre_ty), mask=keep)
    grad_normed = router_grad * scale + pre_grad * pre_weight
    coefficient = rstd * rstd * rstd * tl.sum(grad_normed * flat, axis=0) / HIDDEN
    dflat = grad_normed * rstd - flat * coefficient
    tl.store(dflat_ptr + base + cols, round_to(dflat, weight_dtype).to(weight_dtype), mask=keep)


def _require_plane(tensor: torch.Tensor, hidden: int, name: str) -> int:
    if tensor.shape[-1] != hidden:
        raise ValueError(f"{name} is {tensor.shape[-1]} wide, not the hidden size {hidden}")
    if tensor.dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"{name} is {tensor.dtype}, which the fused chain does not run")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} is not contiguous, so a row is not one block")
    return tensor.numel() // hidden


def _plane(tensor: torch.Tensor, hidden: int, name: str) -> torch.Tensor:
    """``tensor`` as ``[rows, hidden]``, the shape the kernels index: a view, never a copy, so a layer passes its
    ``[batch, positions, hidden]`` states straight in."""
    return tensor.view(_require_plane(tensor, hidden, name), hidden)


def _chunks(rows: int):
    for start in range(0, rows, _WEIGHT_GRAD_ROWS):
        yield start, min(start + _WEIGHT_GRAD_ROWS, rows)


class _NormAdd(torch.autograd.Function):
    """``scale * (residual + post_norm(branch))``, in one launch."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        branch: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        scale: torch.Tensor | None,
    ):
        hidden = weight.numel()
        branch_plane = _plane(branch, hidden, "the branch output")
        residual_plane = _plane(residual, hidden, "the residual")
        rows = branch_plane.shape[0]
        if residual_plane.shape[0] != rows:
            raise ValueError("the residual and the branch output have different rows")
        local = kernel_weight(weight)
        if local is None:
            raise ValueError("the norm weight is not a plain tensor on this rank")
        out = torch.empty_like(branch_plane)
        rstd = torch.empty(rows, device=branch.device, dtype=torch.float32)
        if rows:
            _single_fwd_kernel[(rows,)](
                branch_plane, residual_plane, local, out, rstd, scale, eps, HIDDEN=hidden, BLOCK=block_width(hidden)
            )
        ctx.save_for_backward(branch_plane, rstd)
        # The weight as the kernel read it, held outside ``save_for_backward``: an FSDP2 parameter is resharded
        # between this forward and its backward, so the all-gathered view must be the one saved.
        ctx.local_weight = local
        ctx.scale = scale
        ctx.hidden = hidden
        ctx.shape = branch.shape
        return out.view(branch.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        branch, rstd = ctx.saved_tensors
        rows, hidden = rstd.numel(), ctx.hidden
        grad_out = grad_out.contiguous().view(rows, hidden)
        dbranch, dresidual = torch.empty_like(branch), torch.empty_like(branch)
        if rows:
            _single_bwd_kernel[(rows,)](
                grad_out, branch, ctx.local_weight, rstd, dbranch, dresidual, ctx.scale,
                HIDDEN=hidden, BLOCK=block_width(hidden),
            )  # fmt: skip
        dweight = None
        if ctx.needs_input_grad[2]:
            scale = 1.0 if ctx.scale is None else ctx.scale.to(torch.float32)
            dweight = torch.zeros(hidden, device=branch.device, dtype=torch.float32)
            for start, stop in _chunks(rows):
                normalized = branch[start:stop].float() * rstd[start:stop].unsqueeze(1)
                dweight += (grad_out[start:stop].float() * scale * normalized).sum(0)
            dweight = match_layout(dweight, ctx.local_weight)
        return dresidual.view(ctx.shape), dbranch.view(ctx.shape), dweight, None, None


class _DualNormAdd(torch.autograd.Function):
    """``scale * (residual + post_norm(post_norm_1(first) + post_norm_2(second)))``, in one launch."""

    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        first: torch.Tensor,
        second: torch.Tensor,
        weight1: torch.Tensor,
        weight2: torch.Tensor,
        weight3: torch.Tensor,
        eps: float,
        scale: torch.Tensor | None,
    ):
        hidden = weight1.numel()
        first_plane = _plane(first, hidden, "the first branch output")
        second_plane = _plane(second, hidden, "the second branch output")
        residual_plane = _plane(residual, hidden, "the residual")
        rows = first_plane.shape[0]
        if second_plane.shape[0] != rows or residual_plane.shape[0] != rows:
            raise ValueError("the residual and the two branch outputs have different rows")
        locals_ = [kernel_weight(weight) for weight in (weight1, weight2, weight3)]
        if any(local is None for local in locals_):
            raise ValueError("a norm weight is not a plain tensor on this rank")
        out, summed = torch.empty_like(first_plane), torch.empty_like(first_plane)
        rstd1 = torch.empty(rows, device=first.device, dtype=torch.float32)
        rstd2 = torch.empty(rows, device=first.device, dtype=torch.float32)
        rstd3 = torch.empty(rows, device=first.device, dtype=torch.float32)
        if rows:
            _dual_fwd_kernel[(rows,)](
                first_plane, second_plane, residual_plane, locals_[0], locals_[1], locals_[2], out, summed,
                rstd1, rstd2, rstd3, scale, eps, HIDDEN=hidden, BLOCK=block_width(hidden),
            )  # fmt: skip
        ctx.save_for_backward(first_plane, second_plane, summed, rstd1, rstd2, rstd3)
        ctx.local_weights = locals_
        ctx.scale = scale
        ctx.hidden = hidden
        ctx.shape = first.shape
        return out.view(first.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        first, second, summed, rstd1, rstd2, rstd3 = ctx.saved_tensors
        weight1, weight2, weight3 = ctx.local_weights
        hidden = ctx.hidden
        rows = rstd1.numel()
        grad_out = grad_out.contiguous().view(rows, hidden)
        dfirst, dsecond = torch.empty_like(first), torch.empty_like(second)
        dresidual = torch.empty_like(first)
        if rows:
            _dual_bwd_kernel[(rows,)](
                grad_out, first, second, summed, weight1, weight2, weight3, rstd1, rstd2, rstd3,
                dfirst, dsecond, dresidual, ctx.scale, HIDDEN=hidden, BLOCK=block_width(hidden),
            )  # fmt: skip
        wants = ctx.needs_input_grad
        dweights: list[torch.Tensor | None] = [None, None, None]
        if wants[3] or wants[4] or wants[5]:
            totals = [torch.zeros(hidden, device=first.device, dtype=torch.float32) for _ in range(3)]
            scale = 1.0 if ctx.scale is None else ctx.scale.to(torch.float32)
            for start, stop in _chunks(rows):
                grad = grad_out[start:stop].float() * scale
                values = summed[start:stop].float()
                third = rstd3[start:stop].unsqueeze(1)
                grad3 = grad * weight3.float()
                grad_summed = grad3 * third - values * third.pow(3) * (grad3 * values).sum(-1, keepdim=True) / hidden
                totals[2] += (grad * (values * third)).sum(0)
                totals[0] += (grad_summed * (first[start:stop].float() * rstd1[start:stop].unsqueeze(1))).sum(0)
                totals[1] += (grad_summed * (second[start:stop].float() * rstd2[start:stop].unsqueeze(1))).sum(0)
            wanted_weights = (wants[3], wants[4], wants[5])
            for index, (local, wanted) in enumerate(zip(ctx.local_weights, wanted_weights, strict=True)):
                dweights[index] = match_layout(totals[index], local) if wanted else None
        dresidual, dfirst, dsecond = (tensor.view(ctx.shape) for tensor in (dresidual, dfirst, dsecond))
        return dresidual, dfirst, dsecond, dweights[0], dweights[1], dweights[2], None, None


class _RouterSplit(torch.autograd.Function):
    """The router's weightless norm with its two scale multiplies, and the second pre-feedforward norm of the same
    tensor, off one mean square."""

    @staticmethod
    def forward(
        ctx,
        flat: torch.Tensor,
        scale: torch.Tensor,
        pre_weight: torch.Tensor,
        root_size: float,
        eps: float,
    ):
        hidden = scale.numel()
        plane = _plane(flat, hidden, "the layer's flat hidden states")
        rows = plane.shape[0]
        local_scale, local_pre = kernel_weight(scale), kernel_weight(pre_weight)
        if local_scale is None or local_pre is None:
            raise ValueError("a router weight is not a plain tensor on this rank")
        router, pre, normed = torch.empty_like(plane), torch.empty_like(plane), torch.empty_like(plane)
        rstd = torch.empty(rows, device=flat.device, dtype=torch.float32)
        if rows:
            _router_split_fwd_kernel[(rows,)](
                plane, local_scale, local_pre, router, pre, rstd, normed, root_size, eps,
                HIDDEN=hidden, BLOCK=block_width(hidden),
            )  # fmt: skip
        ctx.save_for_backward(plane, rstd, normed)
        ctx.local_weights = (local_scale, local_pre)
        ctx.root_size = root_size
        ctx.hidden = hidden
        ctx.shape = flat.shape
        return router.view(flat.shape), pre.view(flat.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, router_grad: torch.Tensor, pre_grad: torch.Tensor):
        flat, rstd, normed = ctx.saved_tensors
        local_scale, local_pre = ctx.local_weights
        hidden = ctx.hidden
        rows = rstd.numel()
        dflat = torch.empty_like(flat)
        # Each weight's gradient is a sum over rows, so each kernel writes its row's product and one sum joins them.
        # The products are fp32: a rounded per row product, summed over rows, is a residue the weights would carry.
        shape = (rows, hidden)
        wants_scale, wants_pre = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        scale_partials = torch.empty(shape, device=flat.device, dtype=torch.float32) if wants_scale else None
        pre_partials = torch.empty(shape, device=flat.device, dtype=torch.float32) if wants_pre else None
        if rows:
            _router_split_bwd_kernel[(rows,)](
                router_grad.contiguous().view(rows, hidden), pre_grad.contiguous().view(rows, hidden),
                flat, local_scale, local_pre, rstd, normed,
                dflat, scale_partials, pre_partials, ctx.root_size, HIDDEN=hidden, BLOCK=block_width(hidden),
            )  # fmt: skip
        dscale = match_layout(scale_partials.sum(0), local_scale) if scale_partials is not None else None
        dpre = match_layout(pre_partials.sum(0), local_pre) if pre_partials is not None else None
        return dflat.view(ctx.shape), dscale, dpre, None, None


def norm_add(
    residual: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``scale * (residual + Gemma4RMSNorm(weight, eps)(branch))`` for ``[rows, hidden]`` planes, in one launch."""
    return _NormAdd.apply(residual, branch, weight, eps, scale)


def norm_dual_add(
    residual: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    weight1: torch.Tensor,
    weight2: torch.Tensor,
    weight3: torch.Tensor,
    eps: float,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``scale * (residual + n3(n1(first) + n2(second)))``, one norm per weight, as the decoder layer closes."""
    return _DualNormAdd.apply(residual, first, second, weight1, weight2, weight3, eps, scale)


def router_split(
    flat: torch.Tensor,
    scale: torch.Tensor,
    pre_weight: torch.Tensor,
    root_size: float,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(round(round(x_normed * scale) * root_size), round(x * rstd * pre_weight))`` for one ``[rows, hidden]``
    ``flat``: the router's input and the second pre-feedforward norm's output, off one mean square."""
    return _RouterSplit.apply(flat, scale, pre_weight, root_size, eps)


def warm_rms_norm_add_kernels(
    device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, hidden: int, eps: float
) -> None:
    """Compile every kernel of the fused chains, forward and backward, for two rows at this hidden width and in these
    dtypes. Rank-local, no collective."""
    options = {"device": device, "requires_grad": True}
    residual = torch.zeros(2, hidden, dtype=dtype, **options)
    branch = torch.zeros(2, hidden, dtype=dtype, **options)
    weight = torch.zeros(hidden, dtype=weight_dtype, **options)
    scale = torch.ones(1, dtype=dtype, device=device)
    norm_add(residual, branch, weight, eps, scale)
    norm_dual_add(residual, branch, branch, weight, weight, weight, eps, scale)
    router_split(residual, weight, weight, hidden**-0.5, eps)
