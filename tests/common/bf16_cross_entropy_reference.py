"""The bf16 cross-entropy against the fp32 path it replaces, run under ``TRITON_INTERPRET=1`` so both configurations
of the kernel execute on CPU.

The plain head path holds the head's bf16 logits and, in ``ForCausalLMLoss``, an fp32 copy of them; the cross-entropy
streams the fp32 copy twice, the scale multiplies it a third time and the downcast a fourth. The fork streams the bf16
plane and folds the scale into the same store. Three things therefore have to be shown, and this module shows them on
the two arms of one kernel:

1. Reading bf16 and casting in registers computes exactly what reading the fp32 upcast computes: the arms agree bit
   for bit on the per-row losses and, value for value, on the gradient, with the planes' dtypes the only difference.
2. Folding the scale into the store is the caller's ``element_mul`` and downcast: the folded arm's plane is the
   unfolded arm's plane multiplied by the same fp32 scalar, bit for bit.
3. The plane the gradient lands in, and the scalar the caller above applies, are both the caller's to choose:
   ``keep_logits`` takes a second plane so the logits stay the values the head wrote, and the caller's scalar is
   applied unless the caller declared it proved the scalar is ``1.0``.

The token-accuracy count the op optionally returns rides the same reduction: it is compared against ``torch``'s argmax
over the same plane, ties included, since a metric that disagrees with the one it replaces is a silent change.

An independent check rides along: the per-row loss and the gradient against Liger's own plain cross-entropy arithmetic,
``logsumexp - x_y`` per row and ``(softmax - onehot) / num_items``, evaluated in float64 so the comparison is against
the exact value rather than a second fp32 route, and against ``torch``'s fp32 cross-entropy, so a
kernel that computes something other than cross-entropy fails here rather than on a GPU.

What only a device can settle: Triton's interpreter truncates a bf16 store, while the hardware converts round to
nearest even, so the final bf16 rounding is asserted as "the truncation of the fp32 arm's value" here and hashed
against the shipped path by the A/B job. Nor can Liger's own file run here at all, since its kernel walks the vocabulary
in a runtime loop bound that the interpreter does not compile, so arm 4 reproduces its arithmetic instead of importing
it. What this module cannot settle either is drift inside the kernel's arithmetic, since the base arm runs this fork's
kernel in the base configuration rather than Liger's file: the fork is line for line ``liger_kernel`` 0.8.5's
``liger_cross_entropy_kernel`` with the edits its module docstring lists, and the CPU tier pins that version.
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


def _run(
    plane: torch.Tensor,
    targets: torch.Tensor,
    scale: torch.Tensor,
    *,
    gradients: bool,
    gradient_plane: torch.Tensor | None = None,
) -> torch.Tensor:
    """The kernel in one configuration, its per-row losses; with ``gradients`` the gradient times ``scale`` lands in
    ``gradient_plane`` (the logits' own plane when the caller passes none)."""
    return _run_with_accuracy(plane, targets, scale, gradients=gradients, gradient_plane=gradient_plane)[0]


def _run_with_accuracy(
    plane: torch.Tensor,
    targets: torch.Tensor,
    scale: torch.Tensor,
    *,
    gradients: bool,
    gradient_plane: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The per-row losses, and the per-row 1.0 or 0.0 the kernel writes for a row whose argmax is its target."""
    rows, vocab = plane.shape
    loss_1d = torch.zeros(rows, dtype=torch.float32, device=plane.device)
    accuracy_1d = torch.zeros(rows, dtype=torch.float32, device=plane.device)
    gradient_plane = plane if gradient_plane is None else gradient_plane
    bf16_cross_entropy_kernel[(rows,)](
        X_ptr=plane,
        X_stride=plane.stride(-2),
        G_ptr=gradient_plane,
        G_stride=gradient_plane.stride(-2),
        Y_ptr=targets,
        loss_ptr=loss_1d,
        scale_ptr=scale,
        accuracy_ptr=accuracy_1d,
        N_COLS=vocab,
        IGNORE_INDEX=LABEL_IGNORE_INDEX,
        BLOCK_SIZE=min(MAX_FUSED_SIZE, triton.next_power_of_2(vocab)),
        HAS_GRADIENTS=gradients,
        RETURN_TOKEN_ACCURACY=True,
        num_warps=32,
    )
    return loss_1d, accuracy_1d


# The fork's fp32 arithmetic against the exact value, as a multiple of the fp32 ulp at the loss's or the gradient's
# largest magnitude. Measured on the batch below: 0.97 ulps for the loss from the bf16 plane, 0.66 from the fp32 upcast
# by ``torch``, and 0.25 for the stored gradient plane, so the bounds sit just above what the arithmetic shows.
LOSS_ULPS = 2.0
GRADIENT_ULPS = 1.0
ULP32 = 2.0**-24


def _worst_ulps(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Worst deviation as a multiple of the fp32 ulp at ``expected``'s largest magnitude."""
    scale = expected.double().abs().max()
    return float(((actual.double() - expected.double()).abs() / scale).max() / ULP32)


def _plain_cross_entropy_values(
    logits: torch.Tensor, targets: torch.Tensor, num_items: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Liger's plain cross-entropy in float64: the per-row loss ``logsumexp - x_y`` and the gradient
    ``(softmax - onehot) / num_items``, the two quantities its fp32 configuration computes from the upcast."""
    wide = logits.double()
    kept = targets != LABEL_IGNORE_INDEX
    rows = wide.shape[0]
    supervised = wide[kept]
    loss = torch.zeros(rows, dtype=torch.float64)
    loss[kept] = torch.logsumexp(supervised, -1) - supervised.gather(1, targets[kept].unsqueeze(1)).squeeze(1)
    gradient = torch.zeros_like(wide)
    gradient[kept] = supervised.softmax(-1)
    gradient[torch.arange(rows)[kept], targets[kept]] -= 1.0
    return loss, gradient / num_items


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
    count = torch.tensor(num_items)
    ignored = targets == LABEL_IGNORE_INDEX
    supervised = targets != LABEL_IGNORE_INDEX

    # Base: the fp32 upcast, no fold, its own gradient plane, then the caller's element_mul and downcast.
    base_plane = logits.float()
    base_gradient_plane = torch.empty_like(base_plane)
    base_loss_1d = _run(base_plane, targets, torch.ones(()), gradients=True, gradient_plane=base_gradient_plane)
    base_gradient_fp32 = base_gradient_plane.clone() * (torch.ones(()) / num_items)

    # Fork: the bf16 plane, the scale in the store, the gradient in a plane of its own.
    fork_logits = logits.clone().requires_grad_(True)
    fork_loss = bf16_cross_entropy_sum(fork_logits, targets, count)
    (fork_gradient,) = torch.autograd.grad(fork_loss, fork_logits)

    # 1. The loss, bit for bit, from the bf16 plane and from its fp32 upcast.
    _mismatches("summed loss", fork_loss.detach(), base_loss_1d.sum() / num_items, findings)
    _mismatches("per-row loss", _run(logits.clone(), targets, torch.ones(()), gradients=False), base_loss_1d, findings)

    # 2. The logits are still the values the head wrote, and the gradient is its own plane: the truncation of the
    # fp32 arm's gradient. The logits feed metrics (token accuracy, entropy) in the same step, so a gradient written
    # over them would be read as logits.
    _mismatches("logits after the loss", fork_logits.detach(), logits, findings)
    _mismatches("gradient plane", fork_gradient, _truncated_to_bf16(base_gradient_fp32), findings)

    # 3. The fold: the same fp32 multiply element_mul applies, in the same place.
    folded_plane = logits.float()
    folded_gradient_plane = torch.empty_like(folded_plane)
    folded_scale = torch.ones(()) / num_items
    _run(folded_plane, targets, folded_scale, gradients=True, gradient_plane=folded_gradient_plane)
    _mismatches("folded gradient", folded_gradient_plane, base_gradient_fp32, findings)

    # 4. The slot reuse the caller may ask for: with keep_logits=False the gradient is written over the logits, the
    # same values as the plane above, and nothing else reads them.
    reused_logits = logits.clone().requires_grad_(True)
    reused_loss = bf16_cross_entropy_sum(reused_logits, targets, count, keep_logits=False)
    (reused_gradient,) = torch.autograd.grad(reused_loss, reused_logits)
    _mismatches("reused plane", reused_logits.detach(), fork_gradient, findings)
    _mismatches("reused gradient", reused_gradient, fork_gradient, findings)

    # 5. The caller's scalar, applied by default: twice the loss, exactly twice the plane, since a bf16 double is an
    # exponent step.
    plain_logits = logits.clone().requires_grad_(True)
    plain_loss = bf16_cross_entropy_sum(plain_logits, targets, count)
    (plain_gradient,) = torch.autograd.grad(plain_loss, plain_logits)
    doubled_logits = logits.clone().requires_grad_(True)
    doubled_loss = bf16_cross_entropy_sum(doubled_logits, targets, count) * 2
    (doubled_gradient,) = torch.autograd.grad(doubled_loss, doubled_logits)
    _mismatches("doubled loss", doubled_loss.detach(), plain_loss.detach() * 2, findings)
    _mismatches("doubled gradient", doubled_gradient, plain_gradient * 2, findings)

    # 6. And skipped only where the caller declared it proved the scalar is 1.0, which is the whole of the opt-in: the
    # plane is then the unscaled one even when the caller above multiplies. A caller that says so on a step it did not
    # prove gets this wrong gradient, which is why the default applies the scalar.
    declared_logits = logits.clone().requires_grad_(True)
    declared_loss = bf16_cross_entropy_sum(declared_logits, targets, count, unit_upstream_scale=True) * 2
    (declared_gradient,) = torch.autograd.grad(declared_loss, declared_logits)
    _mismatches("declared gradient", declared_gradient, plain_gradient, findings)

    # 7. Token accuracy: the rows whose argmax is their target, counted in the pass that already holds each row. It has
    # to agree with torch's argmax on the same plane, including where two classes tie, since the metric's value is what
    # the stock metric logged before this path existed.
    _, row_accuracy = _run_with_accuracy(logits.clone(), targets, torch.ones(()), gradients=False)
    expected_rows = ((logits.float().argmax(dim=-1) == targets) & supervised).float()
    _mismatches("row accuracy", row_accuracy, expected_rows, findings)
    # The count the op hands back is the same number, from the same pass.
    _, counted = bf16_cross_entropy_sum(logits.clone(), targets, count, return_token_accuracy=True)
    if float(counted) != float(expected_rows.sum()):
        findings.append(f"accuracy count: {float(counted)} against {float(expected_rows.sum())}")
    # A tie is resolved to the lowest index, as torch's argmax does, inside one block and across block boundaries.
    for vocab, tied_at, expected_hit in ((32, (5, 9), (True, False)), (40_000, (7, 33_000), (True, False))):
        tied = _logits(2, vocab, seed=vocab)
        top = tied[0].max()
        tied[0, tied_at[0]] = top
        tied[0, tied_at[1]] = top
        tied_targets = torch.tensor([tied_at[0], tied_at[1]])
        _, tie_accuracy = _run_with_accuracy(tied.clone(), tied_targets, torch.ones(()), gradients=False)
        if tuple(bool(hit) for hit in tie_accuracy) != expected_hit:
            findings.append(f"a tie at columns {tied_at}: {tuple(tie_accuracy.tolist())} against {expected_hit}")

    # 8. Ignored rows contribute nothing, in the loss and in the gradient.
    if not bool((base_loss_1d[ignored] == 0).all()):
        findings.append("ignored rows carry a loss")
    if not bool((fork_gradient[ignored] == 0).all()):
        findings.append("ignored rows carry a gradient")

    # 9. The values themselves, against Liger's plain cross-entropy: the per-row loss and the gradient its fp32
    # configuration computes from the upcast. Evaluated in float64, so the bound is the exact value rather than another
    # fp32 route. Both this kernel and torch's own fp32 cross-entropy land under one fp32 ulp of it, and the stored
    # plane is the truncation of a value under a quarter of an ulp away, which is the bf16 the head hands back.
    exact_loss_1d, exact_gradient = _plain_cross_entropy_values(logits, targets, num_items)
    torch_loss_1d = F.cross_entropy(logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="none")
    for name, loss_1d in (("this kernel", base_loss_1d), ("torch's fp32 cross-entropy", torch_loss_1d)):
        worst = _worst_ulps(loss_1d[supervised], exact_loss_1d[supervised])
        if worst > LOSS_ULPS:
            findings.append(f"{name}: per-row loss {worst:.2f} fp32 ulps from the exact value, bound {LOSS_ULPS}")
    quantized = _truncated_to_bf16(exact_gradient.float())
    worst = _worst_ulps(fork_gradient.float()[supervised], quantized[supervised])
    if worst > GRADIENT_ULPS:
        findings.append(f"stored gradient: {worst:.2f} fp32 ulps from the truncation of the exact value")

    # 10. No host read on the step: neither pass may drain the device.
    def _no_host_read(*_args, **_kwargs):
        raise AssertionError("the loss read a device value on the host")

    original_item = torch.Tensor.item
    original_equal = torch.equal
    torch.Tensor.item = _no_host_read
    torch.equal = _no_host_read
    try:
        silent = logits.clone().requires_grad_(True)
        silent_loss = bf16_cross_entropy_sum(silent, targets, count)
        torch.autograd.grad(silent_loss, silent)
    except AssertionError as exc:
        findings.append(str(exc))
    finally:
        torch.Tensor.item = original_item
        torch.equal = original_equal

    # 11. A window with no supervised label scores 0 with a zero gradient, not NaN, at one and at three rows; a 3 token
    # window with labels keeps the count's own divisor. The clamp is on the divisor, so a count of 1 or more is untouched.
    for rows, supervised_rows in ((1, 0), (3, 0), (3, 2)):
        window = _logits(rows, 64, 7).requires_grad_(True)
        window_targets = _targets(rows, 64, 7)
        window_targets[:] = LABEL_IGNORE_INDEX
        window_targets[:supervised_rows] = torch.arange(supervised_rows) + 1
        window_count = torch.tensor(supervised_rows)
        window_loss = bf16_cross_entropy_sum(window, window_targets, window_count)
        (window_gradient,) = torch.autograd.grad(window_loss, window)
        label = f"{rows} rows, {supervised_rows} supervised"
        if not bool(torch.isfinite(window_loss)):
            findings.append(f"{label}: the loss reads {float(window_loss)}")
        if not bool(torch.isfinite(window_gradient.float()).all()):
            findings.append(f"{label}: the gradient is not finite")
        if supervised_rows == 0 and (float(window_loss) != 0.0 or bool((window_gradient != 0).any())):
            findings.append(f"{label}: an empty batch must score 0 with a zero gradient")
        if supervised_rows > 0:
            expected = _plain_cross_entropy_values(window.detach(), window_targets, supervised_rows)[0].sum()
            if abs(float(window_loss) * supervised_rows - float(expected)) > 1e-4 * abs(float(expected)):
                findings.append(f"{label}: the loss {float(window_loss)} is not the sum over its own count")

    return findings
