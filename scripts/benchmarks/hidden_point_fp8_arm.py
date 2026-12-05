"""The short extra arm of the final SFT pair job: the row's FP8 dispatch, the fused add and norm, the bf16 loss fork and
the grouped AdamW on one H200 at token counts a hidden point may take (1, 3, 17, 127 and 129), against the same model
in plain BF16.

Actions: ``run`` (the arm itself, CUDA), ``selftest`` (the same code on a tiny random Qwen3 on CPU, where the FP8
calls fall back to BF16, for the pod side check that the arm's lines parse). Every result line is ``HIDDEN_POINT_ARM ``
then a word then a JSON object, so a driver step's ``expect_line`` finds ``HIDDEN_POINT_ARM RESULT `` and reads one.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

MARK = "HIDDEN_POINT_ARM "
ROWS = (1, 3, 17, 127, 129)
STEPS = 3
SEED = 0
# The arms: the cost gate as shipped (the short rows decline to BF16 and say so), and the gate held open so the real
# casts and scaled matmuls run at the odd row counts.
ARMS = ("shipped", "forced")
# The first step's loss may differ from BF16's by this share: random weights give a flat distribution, so the real
# gap is far smaller, and the kit's own step 1 band is 1 percent.
STEP1_LOSS_SHARE = 0.05
LOGGER = "halo.kernels.lowp.fp8_linear"


def emit(word: str, payload: dict) -> None:
    print(MARK + word + " " + json.dumps(payload, allow_nan=True), flush=True)


class _Lines(logging.Handler):
    """The messages the FP8 projections log, so a case reports each decline cause that was said."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def config(tiny: bool) -> Qwen3Config:
    """Qwen3-4B's widths with four blocks (the middle two convert), or a tiny model for the CPU selftest."""
    if tiny:
        return Qwen3Config(
            vocab_size=256, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, max_position_embeddings=256, tie_word_embeddings=True,
        )  # fmt: skip
    return Qwen3Config(
        vocab_size=151936, hidden_size=2560, intermediate_size=9728, num_hidden_layers=4, num_attention_heads=32,
        num_key_value_heads=8, head_dim=128, max_position_embeddings=4096, tie_word_embeddings=True,
        rms_norm_eps=1e-6,
    )  # fmt: skip


def build(cfg: Qwen3Config, device: torch.device, *, head: bool) -> Qwen3ForCausalLM:
    """The same random weights twice: ``head`` arms the stack as ``scripts/training/sft.py`` does at its defaults."""
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    if head:
        from halo.kernels.lowp.fp8_gemm_plans import install_fp8_gemm_plans
        from halo.model_loading.fp8_decoder import install_fp8_linears
        from halo.model_loading.gemm_plan_decoder import install_qwen3_gemm_plans
        from halo.models.families.qwen3 import apply_qwen3_patches

        apply_qwen3_patches()
        # The defaults of ``SFTConfig``: auto group, FP8 backward, the split on q, o and down at 0.0016, not delayed.
        converted = install_fp8_linears(model, "auto", fp8_backward=True, outlier_share=0.0016)
        if device.type == "cuda":
            install_fp8_gemm_plans()
            install_qwen3_gemm_plans(model)
        model.fp8_converted = converted
    return model


def _loss(model: Qwen3ForCausalLM, ids: torch.Tensor, *, head: bool) -> torch.Tensor:
    """The summed next token loss over ``len - 1`` targets divided by that count: the bf16 fork for the head, torch's
    fp32 cross-entropy for the reference. A one token row has no target and scores 0."""
    logits = model(input_ids=ids).logits[0, :-1]
    targets = ids[0, 1:]
    count = int(targets.numel())
    if head:
        from halo.kernels.bf16_cross_entropy import bf16_cross_entropy_sum

        return bf16_cross_entropy_sum(logits.contiguous(), targets, torch.tensor(count, device=ids.device))
    return F.cross_entropy(logits.float(), targets, reduction="sum") / max(count, 1)


def h1_cases(device: torch.device, vocab: int) -> list[dict]:
    """The bf16 loss fork's own kernel at each row count with no label, one label and every label, against a window count of
    0 (clamped to 1), the supervised count, and a larger one as an accumulation window holds: loss and gradient against
    torch's fp32 cross-entropy, and a zero loss and gradient where no label counts."""
    from halo.kernels.bf16_cross_entropy import bf16_cross_entropy_sum
    from halo.kernels.logprobs import LABEL_IGNORE_INDEX

    cases = []
    for rows in ROWS:
        generator = torch.Generator().manual_seed(SEED + rows)
        logits = (torch.randn((rows, vocab), generator=generator) * 4).to(torch.bfloat16).to(device)
        for name, supervised in (("none", []), ("one", [rows - 1]), ("all", list(range(rows)))):
            targets = torch.full((rows,), LABEL_IGNORE_INDEX)
            targets[supervised] = torch.randint(0, vocab, (len(supervised),), generator=generator)
            targets = targets.to(device)
            for window in sorted({0, len(supervised), len(supervised) + 5}):
                plane = logits.clone().requires_grad_(True)
                loss = bf16_cross_entropy_sum(plane, targets, torch.tensor(window, device=device))
                (gradient,) = torch.autograd.grad(loss, plane)
                reference = F.cross_entropy(
                    logits.float(), targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"
                ) / max(window, 1)
                finite = bool(torch.isfinite(loss)) and bool(torch.isfinite(gradient.float()).all())
                gap = abs(float(loss) - float(reference)) / max(1.0, abs(float(reference)))
                zero = not supervised and float(loss) == 0.0 and not bool((gradient != 0).any())
                cases.append(
                    {"arm": "h1", "rows": rows, "labels": name, "window": window, "finite": finite, "gap": gap,
                     "zero_ok": zero if not supervised else None, "error": None}
                )  # fmt: skip
    return cases


def run_arm(model, rows: int, *, head: bool, vocab: int, optimizer) -> dict:
    """``STEPS`` forward, backward, clip and optimizer steps on one row of ``rows`` tokens: the losses, the gradient norms
    and whether every gradient and parameter stayed finite."""
    generator = torch.Generator().manual_seed(SEED + rows)
    losses, norms, finite = [], [], True
    device = next(model.parameters()).device
    for _ in range(STEPS):
        ids = torch.randint(0, vocab, (1, rows), generator=generator).to(device)
        loss = _loss(model, ids, head=head)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if optimizer is not None:
            optimizer.step()
        model.zero_grad(set_to_none=True)
        losses.append(float(loss))
        norms.append(float(norm))
        finite = finite and math.isfinite(losses[-1]) and math.isfinite(norms[-1])
    if device.type == "cuda":
        torch.cuda.synchronize()
    finite = finite and all(bool(torch.isfinite(p.float()).all()) for p in model.parameters())
    return {"loss": losses, "grad_norm": norms, "finite": finite}


def main_run(tiny: bool) -> dict:
    from halo.kernels.lowp import fp8_linear
    from halo.optimizers.adamw_bf16 import AdamWBF16

    device = torch.device("cpu" if tiny else "cuda")
    cfg = config(tiny)
    started = time.time()
    cases, failures = [], []
    reference = build(cfg, device, head=False)
    references = {rows: run_arm(reference, rows, head=False, vocab=cfg.vocab_size, optimizer=None) for rows in ROWS}
    del reference
    handler = _Lines()
    logging.getLogger(LOGGER).addHandler(handler)
    logging.getLogger(LOGGER).setLevel(logging.INFO)
    real_scaled, real_cost = fp8_linear._scaled, fp8_linear._cost_wins
    for arm in ARMS:
        for rows in ROWS:
            model = build(cfg, device, head=True)
            names = [name for name, _ in model.named_parameters()]
            optimizer = AdamWBF16([{"params": list(model.parameters()), "param_names": names}], lr=1e-4)
            calls = {"scaled": 0}

            def counted(*args, _real=real_scaled, **kwargs):
                calls["scaled"] += 1
                return _real(*args, **kwargs)

            fp8_linear._scaled = counted
            fp8_linear._cost_wins = (lambda *a, **k: True) if arm == "forced" else real_cost
            fp8_linear._LOGGED_DECLINES.clear()
            fp8_linear._DECLINED_SHAPES.clear()
            handler.messages.clear()
            began, error = time.time(), None
            try:
                record = run_arm(model, rows, head=True, vocab=cfg.vocab_size, optimizer=optimizer)
            except Exception as caught:  # a kernel failure is the finding, not a crash of the arm
                record, error = {"loss": [], "grad_norm": [], "finite": False}, f"{type(caught).__name__}: {caught}"
            finally:
                fp8_linear._scaled, fp8_linear._cost_wins = real_scaled, real_cost
            ref = references[rows]
            gap = abs(record["loss"][0] - ref["loss"][0]) / max(abs(ref["loss"][0]), 1e-6) if record["loss"] else None
            case = {
                "arm": arm, "rows": rows, "converted": getattr(model, "fp8_converted", 0), "error": error,
                "finite": record["finite"], "loss": record["loss"], "ref_loss": ref["loss"],
                "grad_norm": record["grad_norm"], "ref_grad_norm": ref["grad_norm"], "step1_gap": gap,
                "scaled_matmuls": calls["scaled"], "declines": sorted(set(handler.messages)),
                "seconds": round(time.time() - began, 2),
            }  # fmt: skip
            cases.append(case)
            emit("CASE", case)
            problems = []
            if error:
                problems.append(error)
            if not record["finite"]:
                problems.append("a loss, a gradient norm or a parameter is not finite")
            if gap is not None and gap > STEP1_LOSS_SHARE:
                problems.append(f"the first step's loss differs from BF16's by {gap:.4f}")
            if problems:
                failures.append({"arm": arm, "rows": rows, "problems": problems})
            del model, optimizer
            if device.type == "cuda":
                torch.cuda.empty_cache()
    for case in h1_cases(device, cfg.vocab_size):
        emit("CASE", case)
        cases.append(case)
        problems = []
        if not case["finite"]:
            problems.append("the loss or its gradient is not finite")
        if case["gap"] > 1e-4:
            problems.append(f"the loss is {case['gap']:.2e} from torch's")
        if case["zero_ok"] is False:
            problems.append("a window with no label must score 0 with a zero gradient")
        if problems:
            failures.append({"arm": "h1", "rows": case["rows"], "labels": case["labels"], "window": case["window"],
                             "problems": problems})  # fmt: skip
    return {
        "ok": not failures, "cases": len(cases), "failures": failures, "seconds": round(time.time() - started, 1),
        "device": torch.cuda.get_device_name() if not tiny else "cpu",
        "armed_cases": sum(1 for case in cases if case.get("scaled_matmuls", 0) > 0),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "selftest"))
    action = parser.parse_args(argv).action
    if action == "selftest":
        # The CPU has no Triton driver: the loss fork's kernel runs in the interpreter, set before any kernel is defined.
        os.environ["TRITON_INTERPRET"] = "1"
    summary = main_run(tiny=action == "selftest")
    if action == "selftest":
        emit("SELFTEST", {"ok": summary["ok"], "cases": summary["cases"]})
        return 0 if summary["ok"] else 1
    emit("RESULT", summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
