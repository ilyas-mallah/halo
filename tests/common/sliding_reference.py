"""The windowed sliding layer's attention in fp64, one query block at a time: what a windowed kernel's numbers are read
against, built in the head-major layout of its output, gradients and indices, and on the device of its inputs."""

import torch


def fp64_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad: torch.Tensor,
    window: int,
    scaling: float = 1.0,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """The window's attention in fp64, one query block of ``window`` rows at a time: the block reads the keys from
    ``window - 1`` behind its first row to its own last, so no block squares the whole row. Every index and score tensor
    is built on ``query``'s device, since a mask that defaults to CPU meets CUDA scores in a ``masked_fill`` and raises.
    Returns the output and the query, key and value gradients, as ``[B, H, S, D]``."""
    device = query.device
    group = query.shape[1] // key.shape[1]
    query_d, key_d, value_d = (t.detach().double().requires_grad_() for t in (query, key, value))
    keys, values = (t.repeat_interleave(group, dim=1) for t in (key_d, value_d))
    outs = []
    for start in range(0, query.shape[-2], window):
        stop = min(start + window, query.shape[-2])
        first = max(0, start - window + 1)
        rows = torch.arange(start, stop, dtype=torch.float64, device=device)[:, None]
        columns = torch.arange(first, stop, dtype=torch.float64, device=device)[None]
        scores = query_d[:, :, start:stop] @ keys[:, :, first:stop].transpose(-1, -2) * scaling
        allowed = (columns <= rows) & (rows - columns < window)
        out = torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1) @ values[:, :, first:stop]
        outs.append(out)
        out.backward(grad[:, :, start:stop].double())
    return torch.cat(outs, dim=-2), (query_d.grad, key_d.grad, value_d.grad)
