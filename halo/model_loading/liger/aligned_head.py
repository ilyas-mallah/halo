"""The fused head loss with its GEMMs over a vocabulary padded to 64 rows: a [chunk, 200,058] logits plane has an
odd leading dimension, so cuBLAS takes a 2-element aligned Ampere kernel, and at 200,064 a Hopper one. The extra
weight rows are zero and the cross-entropy kernel reads ``vocab`` columns of each padded row, so the loss is the cut's
and the extra columns keep a zero gradient into the dX GEMM. A ``-inf`` bias cannot mask them: the kernel caps the
logits first, and ``tanh(-inf)`` is the finite ``-softcap``."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
from liger_kernel.ops.cross_entropy import liger_cross_entropy_kernel
from liger_kernel.ops.fused_linear_cross_entropy import MAX_FUSED_SIZE

ALIGN = 64
# Rows a chunk scores: each chunk reads the 0.92 GiB head twice, so 1,024 rows (a 410 MB logits plane) take 16 chunk
# GEMM pairs at 16,384 tokens where Liger's rule takes 64 at 256 rows, at the cost of 307 MB more transient.
CHUNK_ROWS = 1024


def aligned_rows(vocab: int) -> int:
    return -(-vocab // ALIGN) * ALIGN


def padded_head_weight(head: nn.Linear, vocab: int) -> torch.Tensor:
    """The head's first ``vocab`` rows then zeros, copied once per weight (0.92 GiB at 200,064 x 2,304 bf16)."""
    weight = head.weight
    key = (weight.data_ptr(), weight._version, vocab)
    cached = getattr(head, "_aligned_weight", None)
    if cached is None or cached[0] != key:
        padded = weight.new_zeros(aligned_rows(vocab), weight.shape[1])
        padded[:vocab] = weight[:vocab]
        head._aligned_weight = cached = (key, padded)
    return cached[1]


_UNSUPPORTED = ("ce_weight", "lse_square_scale", "label_smoothing", "return_z_loss", "use_token_scaling")


def supports_aligned_head(hidden, head: nn.Linear, vocab: int | None, kwargs: dict) -> bool:
    """A cut that padding moves, a frozen head, a CUDA plane with matching dtypes, only the loss options implemented."""
    return (
        vocab is not None
        and aligned_rows(vocab) != vocab
        and hidden.is_cuda
        and not head.weight.requires_grad
        and hidden.dtype == head.weight.dtype
        and not torch.is_autocast_enabled()
        and not any(kwargs.get(name) for name in _UNSUPPORTED)
    )


class _AlignedHeadCE(torch.autograd.Function):
    """Liger's chunk loop (head GEMM, cross-entropy kernel writing the logit gradient in place, dX GEMM) with the
    kernel's ``n_cols`` the cut, its row stride the padded width and ``CHUNK_ROWS`` rows a chunk. No dW: the head is
    frozen."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, vocab, softcap, ignore_index, reduction):
        n = hidden.shape[0]
        rows = weight.shape[0]
        chunk = min(CHUNK_ROWS, n)
        grad = torch.empty_like(hidden)
        loss = torch.zeros(n, dtype=torch.float32, device=hidden.device)
        hits = torch.zeros_like(loss)
        non_ignore = (targets != ignore_index).sum()
        # The kernel reads the count only under a mean; a sum stays on the device, with no host read.
        count = int(non_ignore) if reduction == "mean" else n
        logits = torch.empty(chunk, rows, dtype=hidden.dtype, device=hidden.device)
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            plane = logits[: stop - start]
            torch.mm(hidden[start:stop], weight.t(), out=plane)
            liger_cross_entropy_kernel[(stop - start,)](
                X_ptr=plane,
                X_stride=rows,
                Y_ptr=targets[start:stop],
                Y_stride=1,
                weight_ptr=None,
                loss_ptr=loss[start:stop],
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=hits[start:stop],
                token_accuracy_stride=1,
                predicted_tokens_ptr=None,
                predicted_tokens_stride=0,
                n_cols=vocab,
                n_non_ignore=count,
                sum_non_ignore_weight=count,
                weight_sum=0.0,
                ignore_index=ignore_index,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction=reduction,
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=True,
                RETURN_PREDICTED_TOKENS=False,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=softcap is not None,
                HAS_GRADIENTS=True,
                BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
                num_warps=32,
            )
            torch.mm(plane, weight, out=grad[start:stop])
        ctx.save_for_backward(grad)
        accuracy = hits.sum() / non_ignore.clamp(min=1)
        ctx.mark_non_differentiable(accuracy)
        return loss.sum(), accuracy

    @staticmethod
    def backward(ctx, grad_loss, _):
        (grad,) = ctx.saved_tensors
        return grad * grad_loss, None, None, None, None, None, None


def aligned_head_loss(hidden_states, head, vocab, labels, shift_labels, *, final_logit_softcapping=None, **kwargs):
    """``LigerForCausalLMLoss``'s ``(loss, None, token accuracy, None)`` over the head's first ``vocab`` rows."""
    if shift_labels is None:
        shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:]
    ignore_index = kwargs.get("ignore_index", -100)
    items = kwargs.get("num_items_in_batch")
    loss, accuracy = _AlignedHeadCE.apply(
        hidden_states.reshape(-1, head.weight.shape[-1]),
        padded_head_weight(head, vocab),
        shift_labels.reshape(-1).to(hidden_states.device).contiguous(),
        vocab,
        final_logit_softcapping,
        ignore_index,
        "mean" if items is None else "sum",
    )
    return loss if items is None else loss / items, None, accuracy, None
