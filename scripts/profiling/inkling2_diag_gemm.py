#!/usr/bin/env python
"""Grouped GEMM of Inkling-2-Mini's experts at small M: ``torch._grouped_mm`` (the call the head makes) and, where the
image holds it, quack's grouped GEMM, in TFLOP/s at the shapes the row runs.

    python scripts/profiling/inkling2_diag_gemm.py --backend torch --out DIR
    python scripts/profiling/inkling2_diag_gemm.py --backend quack --out DIR [--quack-tune]

Mini's experts (hidden 2304, expert width 1152, 128 routed experts, top 8): ``gate_up_proj`` ``[128, 2304, 2304]`` and
``down_proj`` ``[128, 1152, 2304]``, both frozen, so a pass is the forward of each and the activation gradient of each
(``grad_a``, the same GEMM against the transposed bank); a micro-batch of T tokens routes R = 8 T rows over the 128
experts. T runs over 512 to 20,480 tokens, which holds the rows the brief names (R = 4,096, 8,192 and 16,384 are
T = 512, 1,024 and 2,048; T = 4,096, 8,192 and 16,384 are R = 32,768, 65,536 and 131,072) and every row of the kit's
nine points. Group sizes follow a law: ``uniform`` (R / 128 each), and two skewed ones (a softmax of Gaussian logits,
standard deviation 0.5 and 1.0, drawn into R rows), because the real per expert counts of a routed Mini step are not on
record. ``bmm`` times the uniform case as one batched cuBLAS call, the upper bound of a padded layout.

The head's ``F.grouped_mm`` takes no tile argument (its signature is recorded in the header), so the tile of a call is
what the library picks from the mean rows per group and the output width."""

# ruff: noqa: PLC0415
from __future__ import annotations

import argparse
import inspect

import _diag_common as common
import torch
import torch.nn.functional as F

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 2304, 1152, 128, 8
# (K, N) of each projection's [E, K, N] bank.
PROJECTIONS = {"gate_up": (HIDDEN, 2 * INTERMEDIATE), "down": (INTERMEDIATE, HIDDEN)}
TOKENS = (512, 1024, 2048, 4096, 8192, 16384, 20480)
LAWS = {"uniform": 0.0, "skew0.5": 0.5, "skew1.0": 1.0}


def group_counts(rows: int, law: str, seed: int = 0) -> torch.Tensor:
    """Rows per expert, ``EXPERTS`` int64 counts that sum to ``rows``."""
    if law == "uniform":
        counts = torch.full((EXPERTS,), rows // EXPERTS, dtype=torch.int64)
        counts[-1] += rows - int(counts.sum())
        return counts
    generator = torch.Generator().manual_seed(seed)
    probabilities = torch.softmax(torch.randn(EXPERTS, generator=generator) * LAWS[law], dim=0)
    return torch.multinomial(probabilities, rows, replacement=True, generator=generator).bincount(minlength=EXPERTS)


def flops(rows: int, k: int, n: int) -> float:
    return 2.0 * rows * k * n


def operands(rows: int, device: torch.device, banks: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    generator = torch.Generator(device=device).manual_seed(rows)
    found = {}
    for name, (k, n) in PROJECTIONS.items():
        found[name] = {
            "a": torch.randn(rows, k, device=device, dtype=torch.bfloat16, generator=generator),
            "grad": torch.randn(rows, n, device=device, dtype=torch.bfloat16, generator=generator),
            "bank": banks[name],
        }
    return found


def torch_calls(op: dict[str, torch.Tensor], offs: torch.Tensor):
    """The head's two grouped GEMMs of one projection: forward and ``grad_a`` (``grouped_mm_grads``' own calls)."""
    bank = op["bank"]
    return {
        "fwd": lambda: F.grouped_mm(op["a"], bank, offs=offs),
        "grad_a": lambda: F.grouped_mm(op["grad"], bank.transpose(-2, -1), offs=offs),
    }


def bmm_calls(op: dict[str, torch.Tensor], rows: int):
    bank, per = op["bank"], rows // EXPERTS
    return {
        "fwd": lambda: torch.bmm(op["a"].view(EXPERTS, per, -1), bank),
        "grad_a": lambda: torch.bmm(op["grad"].view(EXPERTS, per, -1), bank.transpose(-2, -1)),
    }


def quack_calls(op: dict[str, torch.Tensor], offs: torch.Tensor, gemm, tuned: bool):
    """quack's varlen-M grouped GEMM over the same operands: ``cu_seqlens_m`` is ``offs`` with a leading zero."""
    cu = torch.cat([offs.new_zeros(1), offs]).to(torch.int32)
    bank = op["bank"]
    bank_t = bank.transpose(-2, -1)
    bank_t_dense = bank_t.contiguous()  # a copy for the case the kernel refuses the transposed view (not timed)

    def grad_a():
        try:
            return gemm(op["grad"], bank_t, cu_seqlens_m=cu, tuned=tuned)
        except Exception:  # noqa: BLE001, the view's layout may be refused; the dense copy answers whether the GEMM is
            return gemm(op["grad"], bank_t_dense, cu_seqlens_m=cu, tuned=tuned)

    return {"fwd": lambda: gemm(op["a"], bank, cu_seqlens_m=cu, tuned=tuned), "grad_a": grad_a}


def header(device: torch.device) -> dict:
    found = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }  # noqa: E501
    try:
        found["grouped_mm_signature"] = str(inspect.signature(F.grouped_mm))
        found["aten_schema"] = str(torch.ops.aten._grouped_mm.default._schema)
    except Exception as error:  # noqa: BLE001
        found["signature_error"] = repr(error)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=("torch", "quack"), required=True)
    parser.add_argument("--out", help="directory the JSON goes to")
    parser.add_argument(
        "--tokens", type=int, action="append", help="a micro-batch of tokens (R = 8 T rows); default 512 to 20,480"
    )  # noqa: E501
    parser.add_argument("--laws", nargs="+", default=list(LAWS), choices=list(LAWS))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--budget-s", type=float, default=400.0)
    parser.add_argument(
        "--quack-tune",
        action="store_true",
        help="after the fixed config, time quack's autotuned call at 4,096 and 16,384 tokens",
    )  # noqa: E501
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-smoke", action="store_true", help="skip the tiny-shape run that comes first")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("This bench times CUDA kernels: run it on a GPU machine.")
        return 1
    if not args.no_smoke:  # 64 tokens (512 rows) first, so a bug fails in seconds
        small = argparse.Namespace(
            **{
                **vars(args),
                "tokens": [64],
                "laws": ["uniform"],
                "repeats": 2,
                "out": None,
                "budget_s": 120.0,
                "quack_tune": False,
                "no_smoke": True,
            }
        )  # noqa: E501
        try:
            report = run(small, device)
        except Exception as error:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"SMOKE_FAIL gemm {args.backend}: {type(error).__name__}: {error}"[:600], flush=True)
            return 3
        if not report.data["rows"] and "quack_missing" not in report.data:
            print(
                f"SMOKE_FAIL gemm {args.backend}: no row at 64 tokens, errors {report.data['errors']}"[:900],
                flush=True,
            )
            return 3
        print(f"SMOKE_OK gemm {args.backend}", flush=True)
    run(args, device)
    return 0


def run(args, device: torch.device) -> common.Report:
    clock = common.Clock(args.budget_s)
    report = common.Report(args.out, f"gemm-{args.backend}", header(device))
    gemm = None
    if args.backend == "quack":
        try:
            import quack
            from quack.gemm_interface import gemm

            report.set("quack", {"file": quack.__file__, "version": getattr(quack, "__version__", None)})
        except Exception as error:  # noqa: BLE001, the image may not carry it, or not for this CUDA
            report.set("quack_missing", f"{type(error).__name__}: {error}"[:500])
            report.finish("DIAG_GEMM")
            return report
    banks = {
        name: (torch.randn(EXPERTS, k, n, device=device, dtype=torch.bfloat16) * 0.02)
        for name, (k, n) in PROJECTIONS.items()
    }
    tokens = tuple(args.tokens) if args.tokens else TOKENS
    stages = [("fixed", False)] + ([("tuned", True)] if args.backend == "quack" and args.quack_tune else [])
    for stage, tuned in stages:
        for law in args.laws:
            for t in tokens:
                if stage == "tuned" and (law != "uniform" or t not in (4096, 16384)):
                    continue
                if not clock.has(25):
                    report.error(f"{stage}/{law}/{t}", RuntimeError("skipped, the bench's budget is spent"))
                    continue
                rows = TOP_K * t
                try:
                    counts = group_counts(rows, law)
                    offs = torch.cumsum(counts, 0).to(device=device, dtype=torch.int32)
                    ops = operands(rows, device, banks)
                    mean = rows / EXPERTS
                    base = {
                        "backend": args.backend,
                        "stage": stage,
                        "law": law,
                        "tokens": t,
                        "rows": rows,
                        "mean_rows_per_expert": mean,
                        "max_rows_per_expert": int(counts.max()),
                    }  # noqa: E501
                    kinds = [("grouped", None)] if args.backend == "torch" else [("quack", None)]
                    if args.backend == "torch" and law == "uniform":
                        kinds.append(("bmm", None))
                    for kind, _ in kinds:
                        total_ms = {"fwd": 0.0, "grad_a": 0.0}
                        total_flops = 0.0
                        for name, (k, n) in PROJECTIONS.items():
                            if kind == "grouped":
                                calls = torch_calls(ops[name], offs)
                            elif kind == "bmm":
                                calls = bmm_calls(ops[name], rows)
                            else:
                                calls = quack_calls(ops[name], offs, gemm, tuned)
                            for phase, call in calls.items():
                                timing = common.time_cuda(call, args.repeats, warmup=4)
                                total_ms[phase] += timing["median"]
                                total_flops += flops(rows, k, n)
                                report.row(
                                    "GEMM",
                                    {
                                        **base,
                                        "kind": kind,
                                        "projection": name,
                                        "phase": phase,
                                        "ms": timing["median"],
                                        "min_ms": timing["min"],
                                        "spread": timing["spread"],
                                        "tflops": flops(rows, k, n) / (max(timing["median"], 1e-9) * 1e9),
                                    },
                                )  # noqa: E501
                        report.row(
                            "PASS",
                            {
                                **base,
                                "kind": kind,
                                "fwd_ms": total_ms["fwd"],
                                "grad_a_ms": total_ms["grad_a"],
                                "pass_ms": sum(total_ms.values()),
                                "tflops": total_flops / (max(sum(total_ms.values()), 1e-9) * 1e9),
                            },
                        )  # noqa: E501
                    if args.backend == "quack" and stage == "fixed" and law == "uniform" and t == 1024:
                        reference = F.grouped_mm(ops["gate_up"]["a"], banks["gate_up"], offs=offs).float()
                        cu = torch.cat([offs.new_zeros(1), offs]).to(torch.int32)
                        found = gemm(ops["gate_up"]["a"], banks["gate_up"], cu_seqlens_m=cu, tuned=False).float()
                        report.set(
                            "quack_vs_torch_max_rel", float((found - reference).abs().max() / reference.abs().max())
                        )
                    del ops
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except Exception as error:  # noqa: BLE001
                    report.error(f"{args.backend}/{stage}/{law}/{t}", error)
    report.set("seconds", clock.spent())
    report.finish("DIAG_GEMM")
    return report


if __name__ == "__main__":
    raise SystemExit(main())
