#!/usr/bin/env python
"""Gemma 4's softcapped loss head alone on one GPU (hidden 2,816, vocabulary 262,144, cap 30, tied BF16 weight), forward
and backward, no model: the wrapper head's torch chunk loop, the same head routed through Liger's fused linear
cross-entropy with a byte budgeted chunk plan, that route with the budget held at 512 MiB at every size, Liger's
Triton operator called directly with its default chunking, and the two CuTe routes (the planned chunks with the CuTe
cross-entropy inside, and Liger's own dispatcher left to pick). Each arm records which kernel actually ran. Per token count: the median device time of a forward plus backward,
the peak allocated memory above the inputs, and the loss and both gradients against an fp32 reference of the objective.

One arm per process. The ``r3`` arm is meant to run with ``halo`` imported from the r3 tree and the others from the head
tree: the arm calls the tree's own ``wrapper_head_loss``.

    python tests/gpu/profiling/benchmark_flce_head.py --arm ours --out flce_head.jsonl
"""

import argparse
import contextlib
import importlib.metadata
import importlib.util
import json
import statistics
from pathlib import Path

import liger_kernel.ops.fused_linear_cross_entropy as flce_ops
import torch
from liger_kernel.functional import fused_linear_cross_entropy as dispatched_flce
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from torch import nn

from halo.model_loading.liger.multimodal_head import wrapper_head_loss
from halo.models.head_transform import HeadTransform

# Loaded by path from the head tree beside this file, so the r3 arm, whose own tree lacks it, reads the same yardstick.
_spec = importlib.util.spec_from_file_location(
    "flce_head_reference", Path(__file__).resolve().parents[2] / "common" / "flce_head_reference.py"
)
_reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_reference)
reference, gap, CAP = _reference.reference, _reference.gap, _reference.CAP

HIDDEN, VOCAB = 2816, 262144
ARMS = ("r3", "ours", "ours_b512", "liger", "ours_cute", "liger_cute")
TOKENS = (1024, 4096, 8192, 16384, 49152)
WARMUPS, REPEATS = 3, 7
# Logits are about this wide before the cap, so the cap bends the tail without saturating the row.
LOGIT_STD = 6.0
FLAT_BUDGET_BYTES = 512 * 1024 * 1024


def make_inputs(tokens: int, device: str = "cuda", seed: int = 0):
    """Hidden states of ``tokens + 1`` positions and their labels (the head shifts once, so ``tokens`` rows are scored,
    every one supervised), and the tied head weight."""
    generator = torch.Generator(device=device).manual_seed(seed)
    hidden = torch.randn(1, tokens + 1, HIDDEN, device=device, generator=generator, dtype=torch.bfloat16)
    labels = torch.randint(0, VOCAB, (1, tokens + 1), device=device, generator=generator)
    head = nn.Linear(HIDDEN, VOCAB, bias=False, device=device, dtype=torch.bfloat16)
    head.weight.data = torch.randn(VOCAB, HIDDEN, device=device, generator=generator, dtype=torch.bfloat16) * (
        LOGIT_STD / HIDDEN**0.5
    )
    return hidden.requires_grad_(), labels, head


def _planned_chunk_mem_const(tokens: int, budget_bytes: int | None = None) -> int:
    from halo.model_loading.liger.flce_head import plan_chunk_mem_const  # noqa: PLC0415 - head tree only

    return plan_chunk_mem_const(tokens, HIDDEN, VOCAB, 2, budget_bytes=budget_bytes)


def _function_sum(hidden, head, labels, tokens: int, ce_impl: str | None, chunk_mem_const: int) -> torch.Tensor:
    """Liger's autograd function itself, the one entry that names the inner cross-entropy: summed loss over the rows."""
    outputs = flce_ops.LigerFusedLinearCrossEntropyFunction.apply(
        hidden[0, :tokens], head.weight, labels[0, 1:], None, None, -100, 0.0, 0.0, "sum", CAP, False, torch.float32,
        False, False, False, ce_impl, None, chunk_mem_const,
    )  # fmt: skip
    return outputs[0]


def arm_step(arm: str, hidden: torch.Tensor, labels: torch.Tensor, head: nn.Linear):
    """The mean loss of one forward, with the graph a backward walks, through the arm's route."""
    tokens = hidden.size(1) - 1
    if arm == "liger":
        total = liger_fused_linear_cross_entropy(
            hidden[0, :tokens], head.weight, labels[0, 1:], reduction="sum", softcap=CAP, accum_dtype=torch.float32
        )
        return total / tokens
    if arm == "ours_cute":
        return _function_sum(hidden, head, labels, tokens, "nvidia-cutedsl", _planned_chunk_mem_const(tokens)) / tokens
    if arm == "liger_cute":
        total = dispatched_flce(
            hidden[0, :tokens], head.weight, labels[0, 1:], reduction="sum", softcap=CAP, accum_dtype=torch.float32
        )[0]
        return total / tokens
    kwargs = {}
    if arm == "ours_b512":
        kwargs["chunk_mem_const"] = _planned_chunk_mem_const(tokens, FLAT_BUDGET_BYTES)
    terms = wrapper_head_loss(head, HeadTransform(softcap=CAP), hidden, labels, **kwargs)
    if arm != "r3" and terms.entropy_sum is not None:
        raise RuntimeError("the fused kernel did not serve this call: the torch loop answered")
    return terms.loss


class _CountedLaunches:
    """Stands in for a Triton kernel object and counts how often it is launched."""

    def __init__(self, kernel):
        self.kernel, self.launches = kernel, 0

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def counted(*args, **kwargs):
            self.launches += 1
            return launch(*args, **kwargs)

        return counted


@contextlib.contextmanager
def traced_kernels():
    """Which cross-entropy kernel the operator reaches inside the block: the Triton launches it counts, and the
    implementation each ``dispatch`` of the inner primitive resolved to."""
    from liger_kernel.backends import resolve_impl  # noqa: PLC0415

    counted = _CountedLaunches(flce_ops.liger_cross_entropy_kernel)
    dispatched: list[str] = []
    real_dispatch = flce_ops.dispatch

    def recording_dispatch(op_name, *args, impl=None, **kwargs):
        dispatched.append(resolve_impl(op_name, requested=impl).impl_name)
        return real_dispatch(op_name, *args, impl=impl, **kwargs)

    flce_ops.liger_cross_entropy_kernel, flce_ops.dispatch = counted, recording_dispatch
    trace = {}
    try:
        yield trace
    finally:
        flce_ops.liger_cross_entropy_kernel, flce_ops.dispatch = counted.kernel, real_dispatch
        trace.update({"triton_ce_launches": counted.launches, "dispatched_ce_impls": sorted(set(dispatched))})


def fwd_bwd(arm: str, hidden: torch.Tensor, labels: torch.Tensor, head: nn.Linear) -> torch.Tensor:
    hidden.grad = head.weight.grad = None
    loss = arm_step(arm, hidden, labels, head)
    loss.backward()
    return loss.detach()


def time_arm(arm: str, hidden: torch.Tensor, labels: torch.Tensor, head: nn.Linear) -> dict:
    for _ in range(WARMUPS):
        fwd_bwd(arm, hidden, labels, head)
    samples = []
    for _ in range(REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fwd_bwd(arm, hidden, labels, head)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return {"fwd_bwd_ms": statistics.median(samples), "fwd_bwd_ms_min": min(samples), "fwd_bwd_ms_max": max(samples)}


def peak_arm(arm: str, hidden: torch.Tensor, labels: torch.Tensor, head: nn.Linear) -> dict:
    """Peak allocated bytes of one forward plus backward, in total and above the inputs (hidden, labels, weight)."""
    hidden.grad = head.weight.grad = None
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fwd_bwd(arm, hidden, labels, head)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return {"peak_alloc_gib": peak / 2**30, "peak_above_inputs_gib": (peak - before) / 2**30}


def error_arm(arm: str, hidden: torch.Tensor, labels: torch.Tensor, head: nn.Linear) -> dict:
    """One forward and backward of the arm against the fp32 reference, loss and both gradients, and the kernel it ran."""
    with traced_kernels() as trace:
        loss = fwd_bwd(arm, hidden, labels, head).item()
    grad_hidden, grad_weight = hidden.grad[0, :-1].clone(), head.weight.grad.clone()
    hidden.grad = head.weight.grad = None
    tokens = hidden.size(1) - 1
    ref_loss, ref_hidden, ref_weight = reference(hidden.detach()[0, :tokens], head.weight.detach(), labels[0, 1:])
    return {
        "loss": loss,
        "loss_ref": ref_loss,
        "loss_abs": abs(loss - ref_loss),
        "loss_rel": abs(loss - ref_loss) / abs(ref_loss),
        "grad_hidden": gap(grad_hidden, ref_hidden),
        "grad_weight": gap(grad_weight, ref_weight),
        "grad_weight_dtype": str(grad_weight.dtype),
        "kernel": trace,
    }


def run_point(arm: str, tokens: int) -> dict:
    record = {"arm": arm, "tokens": tokens}
    try:
        hidden, labels, head = make_inputs(tokens)
        record.update(time_arm(arm, hidden, labels, head))
        record.update(peak_arm(arm, hidden, labels, head))
        torch.cuda.empty_cache()
        record.update(error_arm(arm, hidden, labels, head))
    except torch.cuda.OutOfMemoryError as exc:
        record["oom"] = str(exc).splitlines()[0]
    except Exception as exc:  # A route rejecting a shape is a result, not a crash.
        record["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    hidden = labels = head = None
    torch.cuda.empty_cache()
    return record


def _available_impls() -> dict:
    """The implementations Liger's dispatcher finds usable here for the ops this benchmark reaches."""
    try:
        from liger_kernel.backends import available_impls, resolve_impl  # noqa: PLC0415

        ops = ("cross_entropy_loss_and_grad", "fused_linear_cross_entropy")
        return {op: {"available": available_impls(op), "auto": resolve_impl(op).impl_name} for op in ops}
    except Exception as exc:  # An older Liger without the dispatcher is a result too.
        return {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=TOKENS)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    record = {
        "arm": args.arm,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "liger": importlib.metadata.version("liger-kernel"),
        "cutlass_cute": importlib.util.find_spec("cutlass") is not None,
        "halo": __import__("halo").__file__,
        "available_impls": _available_impls(),
        "points": [],
    }
    for tokens in args.tokens:
        record["points"].append(run_point(args.arm, tokens))
        print("FLCE_HEAD_POINT " + json.dumps(record["points"][-1]), flush=True)
    print("FLCE_HEAD_SUMMARY " + json.dumps(record), flush=True)
    with open(args.out, "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
