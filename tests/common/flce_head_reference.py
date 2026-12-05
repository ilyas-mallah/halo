"""The fp32 yardstick of the Gemma head microbenchmark: the capped mean cross-entropy and both gradients, written from the
objective, a row chunk at a time. Self-contained (torch only) so the benchmark can load it by path under any tree."""

import torch

CAP = 30.0
REFERENCE_ROWS = 1024


def reference(hidden_rows: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, rows: int = REFERENCE_ROWS):
    """The mean cross-entropy of ``cap * tanh(h W^T / cap)`` and its gradients, in fp32 from the same bf16 values, a row
    chunk at a time with the softmax gradient written out. Full fp32 GEMMs: TF32 is off."""
    torch.backends.cuda.matmul.allow_tf32 = False
    h, w = hidden_rows.float(), weight.float()
    count = h.size(0)
    grad_hidden = torch.empty_like(h)
    grad_weight = torch.zeros_like(w)
    total = torch.zeros((), dtype=torch.float64, device=h.device)
    for start in range(0, count, rows):
        chunk, target = h[start : start + rows], targets[start : start + rows]
        z = chunk @ w.t()
        t = torch.tanh(z / CAP)
        y = CAP * t
        total += (torch.logsumexp(y, dim=-1) - y.gather(-1, target[:, None]).squeeze(-1)).sum().double()
        d = torch.softmax(y, dim=-1)
        d.scatter_add_(-1, target[:, None], -torch.ones_like(d[:, :1]))
        d *= 1.0 - t * t
        del z, t, y
        grad_hidden[start : start + rows] = d @ w
        grad_weight += d.t() @ chunk
        del d
    return (total / count).item(), grad_hidden / count, grad_weight / count


def gap(value: torch.Tensor, want: torch.Tensor) -> dict:
    """Largest absolute difference and the relative norm of the difference against ``want``."""
    diff = value.float() - want
    return {"max_abs": diff.abs().max().item(), "rel": (diff.norm() / want.norm()).item()}
