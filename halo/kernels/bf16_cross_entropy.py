"""The cross-entropy the plain head path runs on the head's own bf16 logits: no fp32 copy of the plane, the batch's
scale folded into the gradient store, and no device read in either direction. Forked from the
``liger_kernel.ops.cross_entropy`` module at :data:`LIGER_FORKED_FROM`, which
``tests/cpu/kernels/test_bf16_cross_entropy.py`` checks, so a Liger bump forces a re-read. The kernel's docstring says
what differs from the fork.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# The liger_kernel releases whose ``liger_kernel.ops.cross_entropy`` module this file's kernel is forked from: 0.8.5
# is the dev venv the fork was read in, 0.8.4 the release the kit's training image installs, and the two are the same
# file (sha256 961f41ca7c06dab49be8182de1fed53165eb28ed87efaeed24afad1ecb0b78e8, 27,364 bytes), so the fork matches the
# release the row trains on as well as the one it was read from.
LIGER_FORKED_FROM = ("0.8.4", "0.8.5")

# log2(e): the hardware ex2 instruction via e^x = 2^(x * LOG2_E), as the fork's source does.
LOG2_E = tl.constexpr(1.4426950408889634)

# The fork's source caps a block at half the Triton tensor limit to bound register spilling.
MAX_FUSED_SIZE = 65536 // 2


@triton.jit
def bf16_cross_entropy_kernel(
    X_ptr,
    X_stride,
    G_ptr,
    G_stride,
    Y_ptr,
    loss_ptr,
    scale_ptr,
    accuracy_ptr,
    N_COLS: tl.constexpr,
    IGNORE_INDEX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
):
    """One row of ``[rows, N_COLS]``: its loss into ``loss_ptr``, with ``HAS_GRADIENTS`` the row's gradient times
    ``scale_ptr``'s value stored into ``G_ptr``'s row in the plane's own dtype, and with ``RETURN_TOKEN_ACCURACY`` 1.0
    or 0.0 into ``accuracy_ptr`` as its argmax equals its target.

    ``G_ptr`` is the logits plane when the caller has no reader for it and a fresh plane when it has one, so the
    kernel never overwrites values another part of the step still reads.

    ``transformers.loss.loss_utils``' ``ForCausalLMLoss`` upcasts the logits to fp32 before its cross-entropy, so the
    row holds two planes of the same values (bf16 out of ``lm_head``, the fp32 copy) and streams the fp32 one twice in
    the kernel, a third time for the scale and a fourth time for the downcast. The upcast adds no information: this
    kernel loads the bf16 plane and casts each block in registers, which is the same fp32 value the upcast holds.

    The kernel is forked from the ``liger_kernel.ops.cross_entropy`` module at :data:`LIGER_FORKED_FROM`:
    ``liger_cross_entropy_kernel`` with the branches the plain path never takes removed (class weights, label smoothing,
    softcap, z-loss, predicted tokens, mean reduction, and the 3-D soft target). What differs from the fork's source, by
    construction:

    1. ``N_COLS`` is a ``tl.constexpr``, so every row loop has a compile-time bound. The vocabulary is fixed for a run,
       and the Triton interpreter cannot run a runtime loop bound.
    2. ``loss_1d`` is fp32 whatever the plane's dtype, so an fp32 plane and a bf16 one sum the same per-row values in
       the same order.
    3. The scale is multiplied into both gradient stores, in fp32, before the store rounds them. That is the single
       multiply ``liger_kernel.ops.utils.element_mul_kernel`` then ``.float()``'s backward apply to an fp32 plane, so a
       bf16 plane's stored bits are the fp32 path's bits rounded once.
    4. The ignored-target branch writes zeros and returns; the two target asserts, ``n_non_ignore``'s ``.item()`` and
       the backward's ``torch.equal`` are gone. The targets reach this op through the kit's own collator and validation.
    5. Token accuracy, when asked for, is counted in the pass that already holds the row: the fork's source keeps the
       argmax in the same reduction (its ``is_max_mask``/``tl.min`` rule, so ties resolve to the lowest index as
       ``torch.argmax`` does) but writes an int64 index per row that its caller turns back into a comparison. Here the
       comparison happens before the store and the slot holds 1.0 or 0.0, which removes the int64 plane and the second
       pass over the vocabulary that the stock metric spends on the logits.
    6. The gradient is written through its own pointer, so ``keep_logits`` can leave the logits' plane alone for a step
       whose metrics read it, and the caller's own upstream scalar is applied in the backward unless the caller declared
       the step hands this op ``1.0``.
    """
    # https://github.com/triton-lang/triton/issues/1058: B*T*V overflows int32, so the row id is int64.
    program_id = tl.program_id(0).to(tl.int64)
    y = tl.load(Y_ptr + program_id)
    X_ptr += program_id * X_stride
    G_ptr += program_id * G_stride
    if y == IGNORE_INDEX:
        # An ignored row contributes nothing: zero gradient, a zero in the accuracy slot, and its loss slot stays at the
        # zero it was allocated with.
        if RETURN_TOKEN_ACCURACY:
            tl.store(accuracy_ptr + program_id, 0.0)
        if HAS_GRADIENTS:
            for i in range(0, N_COLS, BLOCK_SIZE):
                X_offsets = i + tl.arange(0, BLOCK_SIZE)
                tl.store(G_ptr + X_offsets, 0.0, mask=X_offsets < N_COLS)
        return

    scale = tl.load(scale_ptr).to(tl.float32)
    ori_X_y = tl.load(X_ptr + y).cast(tl.float32)

    # Online softmax, second pass in the paper's Algorithm 3: max and sum of e^(x - max) over the row. Accuracy rides
    # on the same reduction: the lowest index of each block's maximum, kept when the block lifts the running maximum,
    # which is the fork's own rule and what torch.argmax returns.
    m = float("-inf")
    d = 0.0
    argmax_index = 0
    for i in range(0, N_COLS, BLOCK_SIZE):
        X_offsets = i + tl.arange(0, BLOCK_SIZE)
        X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < N_COLS, other=float("-inf")).cast(tl.float32)
        block_max = tl.max(X_block)
        if RETURN_TOKEN_ACCURACY:
            block_index = tl.min(tl.where(X_block == block_max, X_offsets, N_COLS))
            argmax_index = tl.where(block_max > m, block_index, argmax_index)
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp2((m - m_new) * LOG2_E) + tl.sum(tl.exp2((X_block - m_new) * LOG2_E))
        m = m_new

    # log(sum(e^x)) = max + log(sum(e^(x - max))).
    lse = m + tl.log(d)

    if HAS_GRADIENTS:
        # softmax(x) for every row element, times the scale, written into the gradient row in one rounding.
        for i in range(0, N_COLS, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < N_COLS, other=float("-inf")).cast(tl.float32)
            X_block = tl.exp2((X_block - m) * LOG2_E) / d
            tl.store(G_ptr + X_offsets, X_block * scale, mask=X_offsets < N_COLS)

        # softmax(x_y) - 1, recomputed in fp32 and scaled before the store: (softmax(x_y) - 1) cancels in bf16, which
        # is why the fork's source writes the true-class slot separately too. The barrier keeps the loop's store to
        # X[y] from landing after this one.
        tl.debug_barrier()
        softmax_X_y = tl.exp2((ori_X_y - m) * LOG2_E) / d
        tl.store(G_ptr + y, (softmax_X_y - 1.0) * scale)

    tl.store(loss_ptr + program_id, lse - ori_X_y)
    if RETURN_TOKEN_ACCURACY:
        # Whether this row's prediction is its target, decided here rather than as an index the caller compares.
        tl.store(accuracy_ptr + program_id, tl.where(argmax_index == y, 1.0, 0.0))


class _FoldedCrossEntropy(torch.autograd.Function):
    """The summed cross-entropy of ``[rows, vocab]`` logits against one target per row, its gradient scaled by the
    batch's own scale and rounded once.

    The batch's scale is written in the forward pass, so the backward has only the caller's own scalar left to apply.
    It applies it, which costs one pass over the plane, unless the caller declared ``unit_upstream_scale`` because it
    proved the step hands this op exactly ``1.0``; the SFT trainer is such a caller and proves it in
    :meth:`halo.trainers.sft.DistributedSFTTrainer._settle_folded_bf16_loss`.

    ``keep_logits`` gives the gradient its own plane. Without it the gradient is written over the logits, which is
    right only when nothing else reads them afterwards: a metric that reads ``outputs.logits``, as the SFT trainer's
    token accuracy did before it took the count off this loss, would read the gradient instead.

    ``return_token_accuracy`` asks for the count of rows whose argmax is their target as a second, non-differentiable
    output, counted in the pass that already holds each row.
    """

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        scale: torch.Tensor,
        normalizer: torch.Tensor,
        keep_logits: bool = True,
        unit_upstream_scale: bool = False,
        return_token_accuracy: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        rows, vocab = logits.shape
        loss_1d = torch.zeros(rows, dtype=torch.float32, device=logits.device)
        accuracy_1d = torch.zeros(rows, dtype=torch.float32, device=logits.device)
        has_gradients = logits.requires_grad
        traces = torch.empty_like(logits) if has_gradients and keep_logits else logits
        if rows:
            block_size = min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab))
            bf16_cross_entropy_kernel[(rows,)](
                X_ptr=logits,
                X_stride=logits.stride(-2),
                G_ptr=traces,
                G_stride=traces.stride(-2),
                Y_ptr=targets,
                loss_ptr=loss_1d,
                scale_ptr=scale,
                accuracy_ptr=accuracy_1d,
                N_COLS=vocab,
                IGNORE_INDEX=LABEL_IGNORE_INDEX,
                BLOCK_SIZE=block_size,
                HAS_GRADIENTS=has_gradients,
                RETURN_TOKEN_ACCURACY=return_token_accuracy,
                num_warps=32,
            )
        if has_gradients:
            # Saved after the kernel wrote it, detached, as the fork's source does: the plane holds the gradient now,
            # so the backward returns it instead of reading anything.
            ctx.save_for_backward(traces.detach())
        ctx.unit_upstream_scale = unit_upstream_scale
        loss = loss_1d.sum() / normalizer
        if not return_token_accuracy:
            return loss
        # The count, not the fraction: the caller knows the batch's supervised count and weighs every window by it, so
        # the division belongs there and one more device tensor never reaches the step.
        accuracy = accuracy_1d.sum()
        ctx.mark_non_differentiable(accuracy)
        return loss, accuracy

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, _grad_accuracy: torch.Tensor | None = None):
        (traces,) = ctx.saved_tensors
        if grad_output.dim() != 0:
            raise RuntimeError(
                "the folded bf16 cross-entropy holds its gradient in one plane, scaled by the batch's own scale, "
                f"so its backward takes one scalar from above; got a {tuple(grad_output.shape)} gradient. "
                "Score a loss that carries a per-row weight through liger_cross_entropy instead."
            )
        # The caller's scalar: applied, unless the caller proved the step hands this op 1.0, where the multiply would
        # be a pass over the whole plane for nothing.
        applied = traces if ctx.unit_upstream_scale else traces * grad_output
        # The last None is the accuracy output's gradient, which forward marks non-differentiable.
        return applied, None, None, None, None, None, None


def _check(logits: torch.Tensor, targets: torch.Tensor, num_items_in_batch) -> None:
    if logits.dim() != 2 or targets.shape != (logits.shape[0],):
        raise ValueError(
            f"bf16_cross_entropy takes [rows, vocab] logits and one target per row, got logits "
            f"{tuple(logits.shape)} and targets {tuple(targets.shape)}"
        )
    if logits.stride(-1) != 1 or targets.stride(-1) != 1:
        raise ValueError("bf16_cross_entropy takes logits and targets contiguous in their last dimension")
    if not torch.is_tensor(num_items_in_batch) or num_items_in_batch.numel() != 1:
        raise ValueError(
            "bf16_cross_entropy takes the batch's own normalisation as one count on the logits' device: an int or a "
            f"host tensor here would have to be built or copied on a device mid step, which a captured step cannot "
            f"do; got {num_items_in_batch!r}"
        )
    if num_items_in_batch.device != logits.device:
        raise ValueError(
            f"bf16_cross_entropy takes its item count on the logits' device {logits.device}, got it on "
            f"{num_items_in_batch.device}: copying it there mid step is a synchronisation a captured step cannot hold"
        )


def bf16_cross_entropy_sum(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_items_in_batch: torch.Tensor,
    *,
    keep_logits: bool = True,
    unit_upstream_scale: bool = False,
    return_token_accuracy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """The fp32 ``sum(-log p(target)) / num_items_in_batch`` over ``[rows, vocab]`` logits whose ignored rows
    (``LABEL_IGNORE_INDEX``) contribute nothing, and, when ``logits`` requires grad, the gradient of that quotient
    divided by the same count in fp32 and rounded once into one plane.

    ``num_items_in_batch`` is read on the device inside the kernel, so the step scales its own gradient without a host
    read, and it is the same count ``fixed_cross_entropy`` divides the loss by. It has to be a tensor already on the
    logits' device: see ``_check``.

    ``keep_logits`` decides which plane holds the gradient. ``True`` (the default) allocates one and leaves the logits
    alone, for a step that reads them after the loss, as the SFT trainer's metrics do. ``False`` writes over the
    logits, which is only right when nothing reads them afterwards, and saves a plane of ``rows * vocab`` elements.

    ``unit_upstream_scale`` promises that the caller above this op hands it exactly ``1.0``, so the backward stores
    the plane as is instead of multiplying it, which is one pass over ``rows * vocab`` elements.

    With ``return_token_accuracy`` the op also returns how many rows predicted their target, counted in the pass that
    already holds each row and with ``torch.argmax``'s lowest-index rule for a tie. The metric needs a fraction, and
    its caller knows the batch's supervised count, so this returns the count and no division.

    Bit-identical to ``liger_cross_entropy`` over the fp32 upcast of the same logits, its sum divided by the same
    count, its fp32 gradient multiplied by that quotient's gradient and then cast to bf16: same values, same
    arithmetic on them, and the one rounding in the same place.
    """
    _check(logits, targets, num_items_in_batch)
    device = logits.device
    # A batch with no supervised label counts 0: the sum is 0 and the gradient plane is all zeros, so the loss is 0 and
    # the gradient 0 once the divisor is 1. Unclamped, 0 / 0 logs NaN for the rest of the run and 1 / 0 multiplies an
    # infinite scale into the plane. A count of 1 or more is untouched, so every other batch keeps its bits.
    normalizer = num_items_in_batch.clamp(min=1)
    # The quotient's gradient, as autograd builds it for ``loss / num_items_in_batch``: one fp32 division of 1 by the
    # count.
    scale = torch.ones((), dtype=torch.float32, device=device) / normalizer
    if logits.shape[0] == 0:
        # No row to score: the sum is zero and the empty plane's gradient is empty. Base's cross-entropy on an empty
        # target tensor gives the same, and the graph still carries the quotient.
        loss = logits.sum() * scale
        return (loss, torch.zeros((), dtype=torch.float32, device=device)) if return_token_accuracy else loss
    return _FoldedCrossEntropy.apply(
        logits, targets, scale, normalizer, keep_logits, unit_upstream_scale, return_token_accuracy
    )
