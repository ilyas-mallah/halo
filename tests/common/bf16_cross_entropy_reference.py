"""The bf16 cross-entropy against the fp32 path it replaces, run under ``TRITON_INTERPRET=1`` so both configurations
of the kernel execute on CPU.

The plain head path holds the head's bf16 logits and, in ``ForCausalLMLoss``, an fp32 copy of them; the cross-entropy
streams the fp32 copy twice, the scale multiplies it a third time and the downcast a fourth. The fork streams the bf16
plane and folds the scale into the same store. Two things therefore have to be shown, and this module shows them on
the two arms of one kernel:

1. Reading bf16 and casting in registers computes exactly what reading the fp32 upcast computes: the arms agree bit
   for bit on the per-row losses and, value for value, on the gradient, with the planes' dtypes the only difference.
2. Folding the scale into the store is the caller's ``element_mul`` and downcast: the folded arm's plane is the
   unfolded arm's plane multiplied by the same fp32 scalar, bit for bit.

An independent check rides along: the per-row loss and the gradient against ``torch``'s own fp32 cross-entropy, so a
kernel that computes something other than cross-entropy fails here rather than on a GPU.

What only a device can settle: Triton's interpreter truncates a bf16 store, while the hardware converts round to
nearest even, so the final bf16 rounding is asserted as "the truncation of the fp32 arm's value" here and hashed
against the shipped path by the A/B job. What this module cannot settle either is drift inside the kernel's
arithmetic, since the base arm runs this fork's kernel in the base configuration rather than Liger's file: the fork is
line for line ``liger_kernel`` 0.8.5's ``liger_cross_entropy_kernel`` with the edits its module docstring lists, and
the CPU tier pins that version.
"""

import torch
import torch.nn.functional as F
import triton

from halo.kernels.bf16_cross_entropy import (
    MAX_FUSED_SIZE,
    bf16_cross_entropy_kernel,
    bf16_cross_entropy_sum,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX


def _logits(rows: int, vocab: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    # Spread over several binades, so the softmax has both dominant and negligible classes.
    return (torch.randn((rows, vocab), generator=generator) * 4).to(torch.bfloat16)


def _targets(rows: int, vocab: int, seed: int) -> torch.Tensor:
    """One target per row, a quarter of the rows ignored: the shifted-label layout of a real batch."""
    generator = torch.Generator().manual_seed(seed + 1)
    targets = torch.randint(0, vocab, (rows,), generator=generator)
    targets[::4] = LABEL_IGNORE_INDEX
    return targets


def _run(plane: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor, *, gradients: bool) -> torch.Tensor:
    """The kernel in one configuration, its per-row losses; ``plane`` holds the gradient times ``scale`` after it."""
    rows, vocab = plane.shape
    loss_1d = torch.zeros(rows, dtype=torch.float32, device=plane.device)
    bf16_cross_entropy_kernel[(rows,)](
        X_ptr=plane,
        X_stride=plane.stride(-2),
        Y_ptr=targets,
        loss_ptr=loss_1d,
        scale_ptr=scale,
        N_COLS=vocab,
        IGNORE_INDEX=LABEL_IGNORE_INDEX,
        BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
        HAS_GRADIENTS=gradients,
        num_warps=32,
    )
    return loss_1d


def _truncated_to_bf16(values: torch.Tensor) -> torch.Tensor:
    """The conversion Triton's interpreter applies to a bf16 store: the mantissa's low 16 bits dropped."""
    return (values.view(torch.int32) >> 16 << 16).view(torch.float32)


def _mismatches(name: str, actual: torch.Tensor, expected: torch.Tensor, findings: list[str]) -> None:
    if actual.shape != expected.shape:
        findings.append(f"{name}: shape {tuple(actual.shape)}, expected {tuple(expected.shape)}")
    elif not torch.equal(actual, expected):
        differing = (actual != expected).sum().item()
        worst = (actual.float() - expected.float()).abs().max().item()
        findings.append(f"{name}: {differing} of {actual.numel()} differ, worst {worst:.3e}")


def interpreted_findings() -> list[str]:
    findings: list[str] = []
    rows, vocab = 64, 256
    targets = _targets(rows, vocab, seed=0)
    logits = _logits(rows, vocab, seed=0)
    num_items = int((targets != LABEL_IGNORE_INDEX).sum())

    # Base: the fp32 upcast, no fold, then the caller's element_mul and downcast.
    base_plane = logits.float()
    base_loss_1d = _run(base_plane, targets, torch.ones(()), gradients=True)
    base_gradient_fp32 = base_plane.clone() * (torch.ones(()) / num_items)

    # Fork: the bf16 plane, the scale in the store.
    fork_logits = logits.clone().requires_grad_(True)
    fork_loss = bf16_cross_entropy_sum(fork_logits, targets, num_items)
    (fork_gradient,) = torch.autograd.grad(fork_loss, fork_logits)

    # 1. The loss, bit for bit, from the bf16 plane and from its fp32 upcast.
    _mismatches("summed loss", fork_loss.detach(), base_loss_1d.sum() / num_items, findings)
    _mismatches("per-row loss", _run(logits.clone(), targets, torch.ones(()), gradients=False), base_loss_1d, findings)
    if not torch.equal(fork_logits.detach().float(), _truncated_to_bf16(base_gradient_fp32)):
        differing = (fork_logits.detach().float() != _truncated_to_bf16(base_gradient_fp32)).sum().item()
        findings.append(f"gradient plane: {differing} of {fork_logits.numel()} values differ from the fp32 arm's")

    # 2. The fold: the same fp32 multiply element_mul applies, in the same place.
    folded_plane = logits.float()
    folded_scale = torch.ones(()) / num_items
    _run(folded_plane, targets, folded_scale, gradients=True)
    _mismatches("folded gradient", folded_plane, base_gradient_fp32, findings)

    # 3. Ignored rows contribute nothing, in the loss and in the gradient.
    ignored = targets == LABEL_IGNORE_INDEX
    if not bool((base_loss_1d[ignored] == 0).all()):
        findings.append("ignored rows carry a loss")
    if not bool((fork_logits.detach()[ignored] == 0).all()):
        findings.append("ignored rows carry a gradient")

    # 4. The values themselves, against torch's own fp32 cross-entropy.
    reference_1d = F.cross_entropy(logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="none")
    if not torch.allclose(base_loss_1d[~ignored], reference_1d[~ignored], rtol=1e-6, atol=1e-6):
        worst = (base_loss_1d[~ignored] - reference_1d[~ignored]).abs().max().item()
        findings.append(f"per-row loss against torch: worst {worst:.3e}")
    softmax = logits.float().softmax(-1)
    expected_gradient = softmax.clone()
    expected_gradient[torch.arange(rows), targets.clamp(min=0)] -= 1.0
    expected_gradient[ignored] = 0.0
    expected_gradient = expected_gradient / num_items
    if not torch.allclose(folded_plane[~ignored], expected_gradient[~ignored], rtol=1e-5, atol=1e-8):
        worst = (folded_plane[~ignored] - expected_gradient[~ignored]).abs().max().item()
        findings.append(f"gradient against torch's softmax: worst {worst:.3e}")

    # 5. No host read on the step: neither pass may drain the device.
    def _no_host_read(*_args, **_kwargs):
        raise AssertionError("the loss read a device value on the host")

    original_item = torch.Tensor.item
    original_equal = torch.equal
    torch.Tensor.item = _no_host_read
    torch.equal = _no_host_read
    try:
        silent = logits.clone().requires_grad_(True)
        silent_loss = bf16_cross_entropy_sum(silent, targets, num_items)
        torch.autograd.grad(silent_loss, silent)
    except AssertionError as exc:
        findings.append(str(exc))
    finally:
        torch.Tensor.item = original_item
        torch.equal = original_equal

    return findings
