"""FLA's ``chunk_simple_gla`` contract as a float64 recurrence that runs on CPU, where the Triton kernel cannot: the fused
Mamba scan's CPU tests call it in the kernel's place, so everything around the kernel call runs for real."""

import torch

import halo.kernels.mamba2_scan as mamba2_scan


def naive_chunk_simple_gla(
    q,
    k,
    v,
    g=None,
    scale=None,
    initial_state=None,
    output_final_state=False,
    state_v_first=False,
    cu_seqlens=None,
    cu_seqlens_cpu=None,
):
    """``q`` and ``k`` [batch, length, heads, K], ``v`` [batch, length, heads, V], ``g`` [batch, length, heads]: per
    sequence (each row, or each span of ``cu_seqlens`` over the one flattened row), S_t = exp(g_t) S_{t-1} + k_t v_t^T and
    o_t = scale * q_t S_t. Returns the output in ``q``'s dtype and, when asked, the fp32 states [sequences, heads, V, K]
    (or [sequences, heads, K, V] without ``state_v_first``)."""
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if cu_seqlens is None:
        spans = [(row, 0, length) for row in range(batch)]
    else:
        offsets = cu_seqlens.tolist()
        spans = [(0, start, stop) for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    outputs, finals = [], []
    for index, (row, start, stop) in enumerate(spans):
        state = (
            torch.zeros(heads, key_dim, value_dim, dtype=torch.float64, device=q.device)
            if initial_state is None
            else initial_state[index].double().transpose(-1, -2)
            if state_v_first
            else initial_state[index].double()
        )
        rows = []
        for step in range(start, stop):
            state = torch.exp(g[row, step].double())[:, None, None] * state + torch.einsum(
                "hk,hv->hkv", k[row, step].double(), v[row, step].double()
            )
            rows.append(scale * torch.einsum("hk,hkv->hv", q[row, step].double(), state))
        outputs.append(torch.stack(rows))
        finals.append(state.transpose(-1, -2) if state_v_first else state)
    output = torch.cat(outputs) if cu_seqlens is not None else torch.stack(outputs)
    return output.reshape(batch, length, heads, value_dim).to(q.dtype), (
        torch.stack(finals).float() if output_final_state else None
    )


def install_cpu_simple_gla() -> None:
    """Make the fused Mamba scan call ``naive_chunk_simple_gla`` for CPU tensors and FLA's kernel for CUDA ones, in this
    process from now on. A spawned rank or a probe subprocess installs it where it builds its model."""
    kernel = getattr(mamba2_scan, "chunk_simple_gla", None)
    if kernel is None:
        # the Triton scan has no FLA kernel symbol; its wrapper already runs the einsum pipeline on CPU
        return
    if getattr(kernel, "_cpu_reference", False):
        return

    def chunk_simple_gla(q, *args, **kwargs):
        return (kernel if q.is_cuda else naive_chunk_simple_gla)(q, *args, **kwargs)

    chunk_simple_gla._cpu_reference = True
    mamba2_scan.chunk_simple_gla = chunk_simple_gla
