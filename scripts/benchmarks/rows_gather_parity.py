#!/usr/bin/env python3
"""Parity of the supervised rows gather against the stock fused head, on CPU, at the gpt-oss head's real widths.

Liger's fused linear cross-entropy needs Triton and a GPU, so ``cpu_fused_linear_ce`` runs its algorithm in torch: the
same chunk plan (``chunk_mem_const``, hidden and vocabulary width), a bf16 or fp32 head GEMM per chunk, the
cross-entropy in fp32 (fp64 for fp64 inputs) with its gradient written back in the logits dtype, and the weight
gradient accumulated chunk by chunk in the weight's dtype. ``parity`` runs the stock call (every row reaches the head) and the gathered call (the
supervised rows alone) on one batch and reports how far apart the loss, the hidden gradient and the weight gradient
are, next to each one's distance from a higher precision reference of the same inputs.

    .venv/bin/python scripts/benchmarks/rows_gather_parity.py --rows 1024 --dtype bf16 --json out.json

What it shows: the arithmetic of the gather, the chunk plan it changes and the rounding that follows. What it does not
show: the GPU's cuBLAS tile choice for a different row count, or the Triton kernel's own reduction order.
"""

from __future__ import annotations

import argparse
import json

import torch

from halo.model_loading.liger.cross_entropy import _supervised_rows

VOCAB, HIDDEN = 201088, 2880
# Liger's own gpt-oss forward passes this (liger_kernel.transformers.model.gpt_oss, `_GPT_OSS_FLCE_CHUNK_MEM_CONST`).
GPT_OSS_CHUNK_MEM_CONST = 8
MASKED_FRACTION = 0.25
IGNORE = -100


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def chunk_plan(rows: int, vocab: int, hidden: int, chunk_mem_const: int) -> tuple[int, int]:
    """``(chunk_size, num_chunks)`` as Liger's ``fused_linear_cross_entropy_forward`` picks them."""
    inc_factor = _cdiv(vocab, chunk_mem_const * hidden)
    chunk_size = min(_next_pow2(_cdiv(rows, inc_factor)), rows)
    return chunk_size, _cdiv(rows, chunk_size)


def cpu_fused_linear_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    *,
    num_items_in_batch: int | None = None,
    ignore_index: int = IGNORE,
    chunk_mem_const: int = GPT_OSS_CHUNK_MEM_CONST,
    accum_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss, grad_hidden, grad_weight)`` of Liger's fused linear cross-entropy, as the kernel computes them in its
    forward: gradients of the loss at ``grad_output`` 1, the weight gradient in ``accum_dtype`` (the weight's dtype when
    None) and cast back to the weight's dtype at the end."""
    rows, width = hidden.shape
    vocab = weight.shape[0]
    chunk_size, num_chunks = chunk_plan(rows, vocab, width, chunk_mem_const)
    reduction_sum = num_items_in_batch is not None
    n_non_ignore = max(int((target != ignore_index).sum()), 1)
    grad_hidden = torch.zeros_like(hidden)
    grad_weight = torch.zeros_like(weight, dtype=accum_dtype or weight.dtype)
    math_dtype = torch.promote_types(hidden.dtype, torch.float32)
    loss_1d = torch.zeros(rows, dtype=math_dtype)
    for chunk in range(num_chunks):
        start, end = chunk * chunk_size, min((chunk + 1) * chunk_size, rows)
        x = hidden[start:end]
        logits = x @ weight.t()
        y = target[start:end]
        kept = y != ignore_index
        z = logits.to(math_dtype)
        probs = torch.softmax(z, dim=-1)
        lse = torch.logsumexp(z, dim=-1)
        safe = torch.where(kept, y, torch.zeros_like(y))
        row_loss = lse - z.gather(1, safe[:, None])[:, 0]
        grad = probs
        grad[torch.arange(end - start), safe] -= 1.0
        if not reduction_sum:
            row_loss = row_loss / n_non_ignore
            grad = grad / n_non_ignore
        loss_1d[start:end] = torch.where(kept, row_loss, torch.zeros_like(row_loss))
        grad = (grad * kept[:, None]).to(logits.dtype)
        grad_hidden[start:end] = grad @ weight
        if grad_weight.dtype == weight.dtype:
            grad_weight = torch.addmm(grad_weight, grad.t(), x)
        else:
            grad_weight += grad.t().to(grad_weight.dtype) @ x.to(grad_weight.dtype)
    loss = loss_1d.sum()
    if reduction_sum:
        loss = loss / num_items_in_batch
    return loss, grad_hidden, grad_weight.to(weight.dtype)


def reference(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    dtype: torch.dtype,
    num_items_in_batch: int | None = None,
    rows_per_chunk: int = 128,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same loss and gradients over the full logits plane in ``dtype`` (fp64, or fp32 for bf16 inputs, whose
    products fp32 holds exactly), a chunk of rows at a time: the value both paths approximate."""
    w = weight.to(dtype)
    n_non_ignore = max(int((target != IGNORE).sum()), 1)
    divisor = num_items_in_batch or n_non_ignore
    loss = torch.zeros((), dtype=dtype)
    grad_hidden = torch.zeros(hidden.shape, dtype=dtype)
    grad_weight = torch.zeros_like(w)
    for start in range(0, hidden.shape[0], rows_per_chunk):
        x = hidden[start : start + rows_per_chunk].to(dtype)
        y = target[start : start + rows_per_chunk]
        kept = y != IGNORE
        z = x @ w.t()
        safe = torch.where(kept, y, torch.zeros_like(y))
        row = torch.logsumexp(z, dim=-1) - z.gather(1, safe[:, None])[:, 0]
        loss += (row * kept).sum() / divisor
        g = torch.softmax(z, dim=-1)
        g[torch.arange(x.shape[0]), safe] -= 1.0
        g = g * kept[:, None] / divisor
        grad_hidden[start : start + rows_per_chunk] = g @ w
        grad_weight += g.t() @ x
    return loss, grad_hidden, grad_weight


def make_batch(rows: int, dtype: torch.dtype, *, vocab: int = VOCAB, hidden: int = HIDDEN, masked=MASKED_FRACTION):
    """Hidden rows, head weight and pre-shifted targets. A fraction of the targets is masked, spread over the batch as
    prompt tokens are, with hidden of unit scale and a weight of std 0.02 (logit std about 1)."""
    generator = torch.Generator().manual_seed(2026)
    x = torch.randn(rows, hidden, generator=generator).to(dtype)
    w = (torch.randn(vocab, hidden, generator=generator) * 0.02).to(dtype)
    target = torch.randint(0, vocab, (rows,), generator=generator)
    target[torch.rand(rows, generator=generator) < masked] = IGNORE
    return x, w, target


def _gap(a: torch.Tensor, b: torch.Tensor) -> dict:
    """How far ``a`` is from ``b``, read in fp64 over blocks so the 201,088 x 2,880 gradients fit beside each other."""
    a, b = a.reshape(-1), b.reshape(-1)
    block = 1 << 25
    max_abs = max_ref = diff_sq = ref_sq = 0.0
    for start in range(0, a.numel(), block):
        x, y = a[start : start + block].double(), b[start : start + block].double()
        diff = (x - y).abs()
        max_abs, max_ref = max(max_abs, diff.max().item()), max(max_ref, y.abs().max().item())
        diff_sq, ref_sq = diff_sq + float(diff.square().sum()), ref_sq + float(y.square().sum())
    return {
        "bitwise": bool(torch.equal(a, b)),
        "max_abs": max_abs,
        "max_rel_to_max": max_abs / max_ref if max_ref else 0.0,
        "norm_rel": (diff_sq / ref_sq) ** 0.5 if ref_sq else 0.0,
    }


def parity(
    rows: int, dtype: torch.dtype, *, chunk_mem_const=GPT_OSS_CHUNK_MEM_CONST, accum_dtype=None, **batch
) -> dict:
    """Stock against gathered on one batch, each against a reference (fp64 for fp32 inputs, fp32 for bf16 inputs)."""
    x, w, target = make_batch(rows, dtype, **batch)
    stock = cpu_fused_linear_ce(x, w, target, chunk_mem_const=chunk_mem_const, accum_dtype=accum_dtype)
    selected = _supervised_rows(x, None, target)
    assert selected is not None
    sx, st = selected
    kept = target != IGNORE
    gathered = cpu_fused_linear_ce(sx, w, st, chunk_mem_const=chunk_mem_const, accum_dtype=accum_dtype)
    scattered = torch.zeros_like(x)
    scattered[kept] = gathered[1]
    truth = reference(x, w, target, torch.float64 if dtype == torch.float32 else torch.float32)
    names = ("loss", "grad_hidden", "grad_weight")
    gathered_full = (gathered[0], scattered, gathered[2])
    return {
        "rows": rows,
        "supervised_rows": int(kept.sum()),
        "dtype": str(dtype).removeprefix("torch."),
        "accum_dtype": str(accum_dtype or dtype).removeprefix("torch."),
        "chunk_mem_const": chunk_mem_const,
        "chunks_stock": chunk_plan(rows, w.shape[0], x.shape[1], chunk_mem_const),
        "chunks_gathered": chunk_plan(int(kept.sum()), w.shape[0], x.shape[1], chunk_mem_const),
        "stock_loss": float(stock[0]),
        "gathered_loss": float(gathered[0]),
        "reference_loss": float(truth[0]),
        "reference_dtype": str(truth[0].dtype).removeprefix("torch."),
        "gather_vs_stock": {n: _gap(g, s) for n, g, s in zip(names, gathered_full, stock, strict=True)},
        "stock_vs_reference": {n: _gap(s, t) for n, s, t in zip(names, stock, truth, strict=True)},
        "gather_vs_reference": {n: _gap(g, t) for n, g, t in zip(names, gathered_full, truth, strict=True)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, nargs="+", default=[1024])
    parser.add_argument("--dtype", choices=["bf16", "fp32"], nargs="+", default=["bf16", "fp32"])
    parser.add_argument("--chunk-mem-const", type=int, default=GPT_OSS_CHUNK_MEM_CONST)
    parser.add_argument("--json")
    args = parser.parse_args()
    dtypes = {"bf16": torch.bfloat16, "fp32": torch.float32}
    results = []
    for name in args.dtype:
        for rows in args.rows:
            results.append(parity(rows, dtypes[name], chunk_mem_const=args.chunk_mem_const))
            print(f"done {name} {rows} rows", flush=True)
    text = json.dumps(results, indent=1)
    print(text, flush=True)
    if args.json:
        with open(args.json, "w") as handle:
            handle.write(text)


if __name__ == "__main__":
    main()
