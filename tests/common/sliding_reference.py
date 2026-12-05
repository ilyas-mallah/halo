"""A masked attention call in fp64, the numbers a kernel's output and gradients are read against: the window one query
block at a time, and the packed documents one document at a time. Both are built in the head-major layout of the output,
gradients and indices, and on the device of their inputs."""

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


def fp64_documents_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    grad: torch.Tensor,
    cu_seqlens: list[int],
    scaling: float = 1.0,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """The packed documents' causal attention in fp64, one document at a time: the reference a varlen kernel's THD call
    is read against. A document sits inside one batch row, which is what a packing's ``cu_seqlens`` states, and every
    query head reads the key and value head ``repeat_kv`` gives it, ``h // group``, which is the sharing a kernel's
    ``enable_gqa`` applies. Returns the output and the query, key and value gradients, as ``[B, H, S, D]``."""
    device = query.device
    group = query.shape[1] // key.shape[1]
    seq = query.shape[-2]
    query_d, key_d, value_d = (t.detach().double().requires_grad_() for t in (query, key, value))
    keys, values = (t.repeat_interleave(group, dim=1) for t in (key_d, value_d))
    rows: dict[int, list[torch.Tensor]] = {}
    for start, stop in zip(cu_seqlens[:-1], cu_seqlens[1:], strict=True):
        row, first = divmod(start, seq)
        last = first + stop - start
        scores = query_d[row, :, first:last] @ keys[row, :, first:last].transpose(-1, -2) * scaling
        allowed = torch.ones(last - first, last - first, dtype=torch.bool, device=device).tril()
        rows.setdefault(row, []).append(
            torch.softmax(scores.masked_fill(~allowed, float("-inf")), -1) @ values[row, :, first:last]
        )
    if sorted(rows) != list(range(query.shape[0])):
        raise ValueError(f"cu_seqlens {list(cu_seqlens)} does not cover every row of {tuple(query.shape)}")
    out = torch.stack([torch.cat(documents, dim=-2) for _, documents in sorted(rows.items())], dim=0)
    out.backward(grad.double())
    return out, (query_d.grad, key_d.grad, value_d.grad)
