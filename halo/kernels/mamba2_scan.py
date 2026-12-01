"""Mamba-2's state space scan on FLA's chunked simple gated linear attention kernel: the SSD recurrence is that kernel
with queries C, keys B, values x * dt and the scalar log decay A * dt per head, so one fused forward and backward
replaces the chunked einsum pipeline and its per-layer intermediates."""

import torch
import torch.nn.functional as F
from fla.ops.simple_gla import chunk_simple_gla


def mamba2_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``hidden_states`` ``[batch, length, heads, head_dim]``, ``dt`` ``[batch, length, heads]``, ``A`` and ``D``
    ``[heads]``, ``B`` and ``C`` ``[batch, length, groups, state]``, ``initial_states`` ``[sequences, heads, head_dim,
    state]``. Returns the fp32 output with the ``D`` skip added and, under ``return_final_states``, the state past each
    sequence's last token (else ``None``). The kernel runs in the dtype of ``hidden_states`` with fp32 decay and state
    accumulation.

    ``cu_seqlens`` (``[sequences + 1]`` offsets into the ``batch * length`` tokens in row-major order, ``cu_seqlens_cpu``
    its host copy) makes each span a sequence of its own from a zero state, however the rows cut it."""
    heads = hidden_states.shape[2]
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    x = hidden_states.float()
    kernel_dtype = hidden_states.dtype
    repeats = heads // B.shape[2]
    q, k = (tensor.to(kernel_dtype).repeat_interleave(repeats, dim=2) for tensor in (C, B))
    v = (x * dt[..., None]).to(kernel_dtype)
    g = A.float() * dt
    if cu_seqlens is not None:
        q, k, v, g = (tensor.reshape(1, -1, *tensor.shape[2:]) for tensor in (q, k, v, g))
    output, final_state = chunk_simple_gla(
        q,
        k,
        v,
        g=g,
        scale=1.0,
        initial_state=None if initial_states is None else initial_states.float(),
        output_final_state=return_final_states,
        state_v_first=True,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return output.reshape(x.shape).float() + D[..., None] * x, final_state
