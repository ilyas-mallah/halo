"""The cross-entropy the plain head path runs on the head's own bf16 logits: no fp32 copy of the plane, the batch's
scale folded into the gradient store, and no device read in either direction.

``transformers.loss.loss_utils``' ``ForCausalLMLoss`` upcasts the logits to fp32 before its cross-entropy, so the row
holds two planes of the same values (bf16 out of ``lm_head``, the fp32 copy) and streams the fp32 one twice in the
kernel, a third time for the scale and a fourth time for the downcast. The upcast adds no information: this kernel
loads the bf16 plane and casts each block in registers, which is the same fp32 value the upcast holds.

Forked from ``liger_kernel`` ``ops/cross_entropy.py`` at :data:`LIGER_FORKED_FROM`: ``liger_cross_entropy_kernel``
with the branches the plain path never takes removed (class weights, label smoothing, softcap, z-loss, token accuracy,
predicted tokens, mean reduction, and the 3-D soft target). What differs from the fork's source, by construction:

1. ``N_COLS`` is a ``tl.constexpr``, so every row loop has a compile-time bound. The vocabulary is fixed for a run,
   and the Triton interpreter cannot run a runtime loop bound.
2. ``loss_1d`` is fp32 whatever the plane's dtype, so an fp32 plane and a bf16 one sum the same per-row values in the
   same order.
3. The scale is multiplied into both gradient stores, in fp32, before the store rounds them. That is the single
   multiply ``liger_kernel.ops.utils.element_mul_kernel`` then ``.float()``'s backward apply to an fp32 plane, so a
   bf16 plane's stored bits are the fp32 path's bits rounded once.
4. The ignored-target branch writes zeros and returns; the two target asserts, ``n_non_ignore``'s ``.item()`` and the
   backward's ``torch.equal`` are gone. Under sum reduction ``n_non_ignore`` feeds nothing but token accuracy, which
   this path does not compute, and the targets reach this op through the kit's own collator and validation.

:data:`LIGER_FORKED_FROM` is checked by ``tests/cpu/kernels/test_bf16_cross_entropy.py``, so a Liger bump forces a
re-read of this file instead of a silent drift.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# The liger_kernel releases whose ``ops/cross_entropy.py`` this file's kernel is forked from: 0.8.5 is the dev venv the
# fork was read in, 0.8.4 the release the kit's training image installs, and the two are the same file (sha256
# 961f41ca7c06dab49be8182de1fed53165eb28ed87efaeed24afad1ecb0b78e8, 27,364 bytes), so the fork matches the release the
# row trains on as well as the one it was read from.
LIGER_FORKED_FROM = ("0.8.4", "0.8.5")

# log2(e): the hardware ex2 instruction via e^x = 2^(x * LOG2_E), as the fork's source does.
LOG2_E = tl.constexpr(1.4426950408889634)

# The fork's source caps a block at half the Triton tensor limit to bound register spilling.
MAX_FUSED_SIZE = 65536 // 2


@triton.jit
def bf16_cross_entropy_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    loss_ptr,
    scale_ptr,
    N_COLS: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
):
    """One row of ``[rows, N_COLS]``: its loss into ``loss_ptr``, and with ``HAS_GRADIENTS`` the row's gradient
    times ``scale_ptr``'s value stored back over the row, in the plane's own dtype."""
    # https://github.com/triton-lang/triton/issues/1058: B*T*V overflows int32, so the row id is int64.
    program_id = tl.program_id(0).to(tl.int64)
    y = tl.load(Y_ptr + program_id)
    X_ptr += program_id * X_stride
    if y == IGNORE_INDEX:
        # An ignored row contributes nothing: zero gradient, and its loss slot stays at the zero it was allocated with.
        if HAS_GRADIENTS:
            for i in range(0, N_COLS, BLOCK_SIZE):
                X_offsets = i + tl.arange(0, BLOCK_SIZE)
                tl.store(X_ptr + X_offsets, 0.0, mask=X_offsets < N_COLS)
        return

    scale = tl.load(scale_ptr).to(tl.float32)
    ori_X_y = tl.load(X_ptr + y).cast(tl.float32)

    # Online softmax, second pass in the paper's Algorithm 3: max and sum of e^(x - max) over the row.
    m = float("-inf")
    d = 0.0
    for i in range(0, N_COLS, BLOCK_SIZE):
        X_offsets = i + tl.arange(0, BLOCK_SIZE)
        X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < N_COLS, other=float("-inf")).cast(tl.float32)
        block_max = tl.max(X_block)
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp2((m - m_new) * LOG2_E) + tl.sum(tl.exp2((X_block - m_new) * LOG2_E))
        m = m_new

    # log(sum(e^x)) = max + log(sum(e^(x - max))).
    lse = m + tl.log(d)

    if HAS_GRADIENTS:
        # softmax(x) for every row element, times the scale, written over the row in one rounding.
        for i in range(0, N_COLS, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < N_COLS, other=float("-inf")).cast(tl.float32)
            X_block = tl.exp2((X_block - m) * LOG2_E) / d
            tl.store(X_ptr + X_offsets, X_block * scale, mask=X_offsets < N_COLS)

        # softmax(x_y) - 1, recomputed in fp32 and scaled before the store: (softmax(x_y) - 1) cancels in bf16, which
        # is why the fork's source writes the true-class slot separately too. The barrier keeps the loop's store to
        # X[y] from landing after this one.
        tl.debug_barrier()
        softmax_X_y = tl.exp2((ori_X_y - m) * LOG2_E) / d
        tl.store(X_ptr + y, (softmax_X_y - 1.0) * scale)

    tl.store(loss_ptr + program_id, lse - ori_X_y)


class _FoldedCrossEntropy(torch.autograd.Function):
    """The summed cross-entropy of ``[rows, vocab]`` logits against one target per row, its gradient scaled by the
    batch's own scale and rounded once into the plane it was read from.

    The gradient is written in the forward pass, so the backward returns the saved plane unchanged: the fold the
    caller asked for is already in it. A step that rescales the loss after this op (gradient accumulation on a loss
    HF divides itself, ``average_tokens_across_devices`` with more than one process per batch) would need that scale
    folded as well, which is why the install refuses those steps instead.
    """

    @staticmethod
    def forward(
        ctx, logits: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor, normalizer: torch.Tensor
    ) -> torch.Tensor:
        rows, vocab = logits.shape
        loss_1d = torch.zeros(rows, dtype=torch.float32, device=logits.device)
        has_gradients = logits.requires_grad
        if rows:
            block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab))
            bf16_cross_entropy_kernel[(rows,)](
                X_ptr=logits,
                X_stride=logits.stride(-2),
                Y_ptr=targets,
                loss_ptr=loss_1d,
                scale_ptr=scale,
                N_COLS=vocab,
                IGNORE_INDEX=LABEL_IGNORE_INDEX,
                BLOCK_SIZE=block_size,
                HAS_GRADIENTS=has_gradients,
                num_warps=32,
            )
        if has_gradients:
            # Saved after the kernel wrote it, detached, as the fork's source does: the plane holds the gradient now,
            # so the backward returns it instead of reading anything.
            ctx.save_for_backward(logits.detach())
        return loss_1d.sum() / normalizer

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (logits,) = ctx.saved_tensors
        if grad_output.dim() != 0:
            raise RuntimeError(
                "the folded bf16 cross-entropy holds its gradient in the logits plane, scaled by the batch's own "
                f"scale, so its backward takes one scalar from above; got a {tuple(grad_output.shape)} gradient. "
                "Score a loss that carries a per-row weight through liger_cross_entropy instead."
            )
        return logits, None, None, None


def _check(logits: torch.Tensor, targets: torch.Tensor, num_items_in_batch) -> None:
    if logits.dim() != 2 or targets.shape != (logits.shape[0],):
        raise ValueError(
            f"bf16_cross_entropy takes [rows, vocab] logits and one target per row, got logits "
            f"{tuple(logits.shape)} and targets {tuple(targets.shape)}"
        )
    if logits.stride(-1) != 1 or targets.stride(-1) != 1:
        raise ValueError("bf16_cross_entropy takes logits and targets contiguous in their last dimension")
    if (
        not isinstance(num_items_in_batch, torch.Tensor | int)
        or torch.is_tensor(num_items_in_batch)
        and (num_items_in_batch.numel() != 1)
    ):
        raise ValueError(
            f"bf16_cross_entropy takes the batch's own normalisation as one item count, got {num_items_in_batch!r}"
        )


def bf16_cross_entropy_sum(
    logits: torch.Tensor, targets: torch.Tensor, num_items_in_batch: torch.Tensor | int
) -> torch.Tensor:
    """The fp32 ``sum(-log p(target)) / num_items_in_batch`` over ``[rows, vocab]`` logits whose ignored rows
    (``LABEL_IGNORE_INDEX``) contribute nothing, and, when ``logits`` requires grad, the gradient divided by the same
    count in fp32 and rounded once into ``logits``.

    ``num_items_in_batch`` is read on the device inside the kernel, so the step scales its own gradient without a host
    read, and it is the same count ``fixed_cross_entropy`` divides the loss by.

    Bit-identical to ``liger_cross_entropy`` over the fp32 upcast of the same logits, its sum divided by the same
    count, its fp32 gradient multiplied by that quotient's gradient and then cast to bf16: same values, same
    arithmetic on them, and the one rounding in the same place.
    """
    _check(logits, targets, num_items_in_batch)
    device = logits.device
    normalizer = (
        num_items_in_batch.to(device)
        if torch.is_tensor(num_items_in_batch)
        else torch.tensor(num_items_in_batch, device=device)
    )
    # The quotient's gradient, as autograd builds it for ``loss / num_items_in_batch``: one fp32 division of 1 by the
    # count.
    scale = torch.ones((), dtype=torch.float32, device=device) / normalizer
    if logits.shape[0] == 0:
        # No row to score: the sum is zero and the empty plane's gradient is empty. Base's cross-entropy on an empty
        # target tensor gives the same, and the graph still carries the quotient.
        return logits.sum() * scale
    return _FoldedCrossEntropy.apply(logits, targets, scale, normalizer)
