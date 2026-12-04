"""Liger's cross-entropy summed over the supervised rows with no host read, so a CUDA graph can capture it: Liger's own
forward reads the supervised count and two bounds checks back to the host, and its backward compares the upstream
gradient to one there. The kernels, their arguments and their order are Liger's, so the loss and the gradient match
Liger's ``reduction="sum"`` bit for bit; the bounds checks run as device asserts."""

import torch
import triton
from liger_kernel.ops.cross_entropy import MAX_FUSED_SIZE, liger_cross_entropy_kernel
from liger_kernel.ops.utils import element_mul_kernel, is_hip
from liger_kernel.utils import infer_device_arch

from halo.kernels.logprobs import LABEL_IGNORE_INDEX

# The supervised count Liger hands its kernel, which a ``reduction="sum"`` launch never reads (the reduction is a
# compile-time constant); one fixed value keeps every launch on one compiled variant.
_UNREAD_COUNT = 1

# Whether the training loss takes this path; set by a trainer that captures its step in a CUDA graph.
_enabled = {"on": False}


def configure_sync_free_cross_entropy(enabled: bool) -> None:
    """Route every following ``reduction="sum"`` Liger cross-entropy through :func:`sync_free_cross_entropy_sum`. Set
    from the first training step on, so the eager steps compile the kernels a captured step replays."""
    _enabled["on"] = enabled


def uses_sync_free_cross_entropy() -> bool:
    return _enabled["on"]


def _ce_num_warps(logits: torch.Tensor) -> int:
    """Liger's warps per row program: 8 for a 2-byte plane on Blackwell, 16 on ROCm, 32 elsewhere."""
    if is_hip():
        return 16
    return 8 if logits.element_size() == 2 and infer_device_arch().startswith("blackwell") else 32


class _SyncFreeCrossEntropySum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        rows, vocab = logits.shape
        supervised = target != LABEL_IGNORE_INDEX
        torch._assert_async(((target * supervised) < vocab).all() & ((target * supervised) >= 0).all())
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        if target.stride(-1) != 1:
            target = target.contiguous()
        loss_1d = torch.zeros(rows, dtype=logits.dtype, device=logits.device)
        # The kernel writes the logits' gradient over them.
        liger_cross_entropy_kernel[(rows,)](
            X_ptr=logits,
            X_stride=logits.stride(-2),
            Y_ptr=target,
            Y_stride=target.stride(-1),
            weight_ptr=None,
            loss_ptr=loss_1d,
            z_loss_ptr=None,
            loss_stride=loss_1d.stride(-1),
            token_accuracy_ptr=None,
            token_accuracy_stride=0,
            predicted_tokens_ptr=None,
            predicted_tokens_stride=0,
            n_cols=vocab,
            n_non_ignore=_UNREAD_COUNT,
            sum_non_ignore_weight=_UNREAD_COUNT,
            ignore_index=LABEL_IGNORE_INDEX,
            weight_sum=0.0,
            lse_square_scale=0.0,
            label_smoothing=0.0,
            reduction="sum",
            softcap=None,
            RETURN_Z_LOSS=False,
            RETURN_TOKEN_ACCURACY=False,
            RETURN_PREDICTED_TOKENS=False,
            BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
            HAS_WEIGHT=False,
            HAS_SOFTCAPPING=False,
            HAS_GRADIENTS=logits.requires_grad,
            num_warps=_ce_num_warps(logits),
        )
        if logits.requires_grad:
            ctx.save_for_backward(logits.detach())
        return torch.sum(loss_1d)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (grad,) = ctx.saved_tensors
        rows, vocab = grad.shape
        # Liger skips the scaling at an upstream gradient of exactly one, where it changes no bit; deciding that
        # would read the gradient back to the host.
        element_mul_kernel[(rows,)](
            grad,
            grad.stride(-2),
            grad_output,
            vocab,
            BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
            num_warps=16 if is_hip() else 32,
        )
        return grad, None


def sync_free_cross_entropy_sum(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The summed cross-entropy of ``logits`` ``[N, V]`` against ``target`` ``[N]``, ignoring ``LABEL_IGNORE_INDEX``, as
    ``LigerCrossEntropyLoss(reduction="sum")`` computes it, with no host read in forward or backward."""
    return _SyncFreeCrossEntropySum.apply(logits, target)
