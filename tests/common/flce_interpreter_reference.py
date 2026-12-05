"""Liger's fused linear cross-entropy kernel behind the Gemma head, run on CPU tensors under ``TRITON_INTERPRET=1`` set
before Triton is imported, and held to a float64 reference written from the objective. The interpreter runs the kernel's
own Python, so the chunk plan, the in-place gradient, the ignore rows, the fp32 weight gradient accumulator, the cast to
the weight dtype, the incoming scalar and the argmax are the real ones. Two things are not: the interpreter cannot call
``libdevice.tanh``, so the cap's tanh is ``(e^2x - 1) / (e^2x + 1)`` in fp32, and it passes Python scalars unwrapped, so
they are wrapped here. No Triton compile, no tensor core GEMM, no H200 tile order, no speed or memory is exercised."""

from unittest.mock import patch

import liger_kernel.ops.cross_entropy as liger_cross_entropy
import numpy as np
import torch
import triton
import triton.language as tl
import triton.runtime.interpreter as interpreter
from torch import nn

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import multimodal_head
from halo.model_loading.liger.multimodal_head import (
    LIGER_WRAPPER_HEAD_ATTR,
    install_wrapper_head_loss,
    wrapper_head_loss,
)
from halo.models.head_transform import HeadTransform
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

CAP = 30.0
HIDDEN, VOCAB = 16, 128
# The head's loss against float64 (relative), its two gradients (relative norm of the gap), and the stock route's own
# error is measured the same way; the bf16 logits plane and the bf16 gradient written over it set these.
LOSS_REL = 2e-3
GRAD_REL = 2e-2


def install_interpreter_shims() -> None:
    """Wrap the Python scalars the interpreter leaves bare and swap the cap's tanh for one it can run."""
    original = interpreter._implicit_cvt

    def wrapped(arg):
        if isinstance(arg, float):
            return tl.tensor(interpreter.TensorHandle(np.array(arg, dtype=np.float32), tl.float32), tl.float32)
        if isinstance(arg, int) and not isinstance(arg, bool):
            ty = tl.str_to_ty(triton.runtime.jit.mangle_type(arg), None)
            dtype = np.int32 if -(2**31) <= arg < 2**31 else np.int64
            return tl.tensor(interpreter.TensorHandle(np.array(arg, dtype=dtype), ty), ty)
        return original(arg)

    def tanh(x):
        e = tl.exp(2.0 * x)
        return (e - 1.0) / (e + 1.0)

    interpreter._implicit_cvt = wrapped
    liger_cross_entropy.tanh = tanh


def _head_inputs(tokens: int, batch: int, window: str) -> tuple[nn.Linear, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1000 * tokens + batch)
    head = nn.Linear(HIDDEN, VOCAB, bias=False).to(torch.bfloat16)
    head.weight.data = torch.randn(VOCAB, HIDDEN, generator=generator).to(torch.bfloat16)
    hidden = (3.0 * torch.randn(batch, tokens, HIDDEN, generator=generator)).to(torch.bfloat16)
    labels = torch.randint(0, VOCAB, (batch, tokens), generator=generator)
    if window == "none":
        labels[:] = LABEL_IGNORE_INDEX
    elif window == "row0_none":
        labels[0] = LABEL_IGNORE_INDEX
    elif window == "scattered":
        labels[:, ::3] = LABEL_IGNORE_INDEX
    return head, hidden, labels


def _reference(head: nn.Linear, hidden: torch.Tensor, labels: torch.Tensor, count) -> tuple[float, torch.Tensor, ...]:
    """The loss, ``d hidden`` and ``d weight`` in float64 from the same bf16 values, one forward and backward."""
    weight = head.weight.detach().double().requires_grad_()
    rows = hidden.detach().double().requires_grad_()
    length = labels.size(1) - 1
    logits = rows[:, :length].reshape(-1, HIDDEN) @ weight.t()
    capped = CAP * torch.tanh(logits / CAP)
    targets = labels[:, 1 : length + 1].reshape(-1)
    total = torch.nn.functional.cross_entropy(capped, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum")
    denominator = float(count) if count else max(float((targets != LABEL_IGNORE_INDEX).sum()), 1.0)
    loss = total / denominator
    loss.backward()
    return float(loss.detach()), rows.grad, weight.grad


def _head_run(fused_kernel: bool, head: nn.Linear, hidden: torch.Tensor, labels: torch.Tensor, count):
    head.weight.grad = None
    rows = hidden.detach().clone().requires_grad_()
    terms = wrapper_head_loss(
        head, HeadTransform(softcap=CAP), rows, labels, num_items_in_batch=count, fused_kernel=fused_kernel
    )
    terms.loss.backward()
    # No row to score leaves the weight out of the graph, as the stock head's zero rows do: a zero gradient.
    return terms, rows.grad, torch.zeros_like(head.weight) if head.weight.grad is None else head.weight.grad


def _gap(value: torch.Tensor, reference: torch.Tensor) -> float:
    scale = float(reference.norm())
    return float((value.double() - reference).norm()) / scale if scale else float(value.double().norm())


def _cases() -> list[tuple[int, int, str, int | None]]:
    return [
        (tokens, batch, window, count)
        for tokens in (1, 3, 100, 129, 3000)
        for batch in (1, 3)
        for window, count in (("all", None), ("scattered", 7), ("none", None), ("row0_none", None))
        if not (window == "row0_none" and batch == 1) and not (tokens == 3000 and window != "all")
    ]


def measurements() -> list[dict]:
    """One record per case: the fused route and the stock torch route against float64, and their gradient dtypes."""
    install_interpreter_shims()
    records = []
    for tokens, batch, window, count in _cases():
        head, hidden, labels = _head_inputs(tokens, batch, window)
        loss, reference_hidden, reference_weight = _reference(head, hidden, labels, count)
        record = {
            "name": f"tokens={tokens} batch={batch} window={window} count={count}",
            "supervised": int((labels[:, 1:] != LABEL_IGNORE_INDEX).sum()),
            "loss": loss,
        }
        for route, fused in (("fused", True), ("stock", False)):
            terms, hidden_grad, weight_grad = _head_run(fused, head, hidden, labels, count)
            record[route] = {
                "loss": float(terms.loss.detach()),
                "entropy_reported": terms.entropy_sum is not None,
                "dtypes": (str(hidden_grad.dtype), str(weight_grad.dtype)),
                "finite": bool(
                    torch.isfinite(terms.loss)
                    and torch.isfinite(hidden_grad).all()
                    and torch.isfinite(weight_grad).all()
                ),
                "hidden_gap": _gap(hidden_grad, reference_hidden),
                "weight_gap": _gap(weight_grad, reference_weight),
                "grad_max": max(float(hidden_grad.abs().max()), float(weight_grad.abs().max())),
                "last_position_grad": float(hidden_grad[:, -1].abs().max()),
            }
        records.append(record)
    return records


def kernel_mismatches() -> list[str]:
    """What the head's fused route reads against float64 at 1, 3, 100, 129 and 3000 tokens, batch 1 and 3, a window with
    nothing supervised, one row with nothing, scattered ignores, and the trainer's own count."""
    findings: list[str] = []
    for record in measurements():
        name, fused = record["name"], record["fused"]
        if fused["dtypes"] != ("torch.bfloat16", "torch.bfloat16"):
            findings.append(f"{name}: gradients are {fused['dtypes']}, not the bf16 of the operands")
        if fused["entropy_reported"]:
            findings.append(f"{name}: the fused route reported an entropy moment it never reduced")
        if not fused["finite"]:
            findings.append(f"{name}: a non finite loss or gradient")
        elif record["supervised"] == 0:
            if fused["loss"] != 0.0 or fused["grad_max"] != 0.0:
                findings.append(f"{name}: a window with nothing supervised moved a value or a weight")
        else:
            if abs(fused["loss"] - record["loss"]) > LOSS_REL * abs(record["loss"]):
                findings.append(f"{name}: loss {fused['loss']:.6f} against float64 {record['loss']:.6f}")
            for label in ("hidden", "weight"):
                if fused[f"{label}_gap"] > GRAD_REL:
                    findings.append(f"{name}: {label} gradient gap {fused[f'{label}_gap']:.3e} against float64")
        if fused["last_position_grad"] != 0.0:
            findings.append(f"{name}: the last position, which has no target, got a gradient")
    return findings


def _model_step(model, inputs: dict) -> tuple[float, torch.Tensor]:
    """One forward and backward: the loss and the tied embedding's gradient, which holds the head's and the lookup's."""
    model.zero_grad(set_to_none=True)
    loss = model(**inputs).loss
    loss.backward()
    return float(loss.detach()), model.get_input_embeddings().weight.grad.detach().double().clone()


def model_measurements() -> list[dict]:
    """The installed head with the fused kernel serving it against the stock head of the same composite, per case."""
    install_interpreter_shims()
    records = []
    for length, batch, window in ((3, 3, "all"), (100, 3, "all"), (100, 3, "none"), (1, 1, "all")):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"final_logit_softcapping": CAP})
        model = model.to(torch.bfloat16).train()
        generator = torch.Generator().manual_seed(100 * length + batch)
        ids = torch.randint(1, model.config.get_text_config().vocab_size, (batch, length), generator=generator)
        labels = torch.full_like(ids, LABEL_IGNORE_INDEX) if window == "none" else ids.clone()
        inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}
        stock_loss, stock_grad = _model_step(model, inputs)
        setattr(model.config, LIGER_WRAPPER_HEAD_ATTR, "gemma4")
        with patch.object(torch.cuda, "is_available", lambda: True):
            assert install_wrapper_head_loss(model, {"cross_entropy": True})
        with patch.object(multimodal_head, "kernel_serves", lambda hidden, weight: True):
            loss, grad = _model_step(model, inputs)
        records.append(
            {
                "name": f"model length={length} batch={batch} window={window}",
                "supervised": int(labels[:, 1:].ne(LABEL_IGNORE_INDEX).sum()),
                "stock_loss": stock_loss,
                "loss": loss,
                "gradient_gap": _gap(grad, stock_grad),
                "gradient_max": float(grad.abs().max()),
                "finite": bool(torch.isfinite(grad).all()),
            }
        )
    return records


def model_mismatches() -> list[str]:
    """The fused kernel's loss and tied embedding gradient (the head's weight gradient added to the lookup's) against the
    stock head's, and a window with nothing supervised scoring 0.0 with a zero gradient."""
    findings: list[str] = []
    for record in model_measurements():
        name = record["name"]
        if not record["finite"]:
            findings.append(f"{name}: a non finite gradient")
        elif record["supervised"] == 0:
            if record["loss"] != 0.0 or record["gradient_max"] != 0.0:
                findings.append(
                    f"{name}: nothing supervised, loss {record['loss']}, gradient max {record['gradient_max']}"
                )
        else:
            if abs(record["loss"] - record["stock_loss"]) > LOSS_REL * abs(record["stock_loss"]):
                findings.append(f"{name}: loss {record['loss']:.6f} against stock {record['stock_loss']:.6f}")
            if record["gradient_gap"] > GRAD_REL:
                findings.append(f"{name}: tied embedding gradient gap {record['gradient_gap']:.3e} against stock")
    return findings
