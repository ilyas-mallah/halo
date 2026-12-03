"""Mamba-2's scan as the chunked einsum pipeline with the state contractions per group, in fp32: the path for GPUs where
FLA's gated backward is refused, and the oracle the fused scan is held to beside the float64 reference. Upstream's chunk
scan copies B and C per head, which this one does not."""

import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling

_CHUNK_SIZE = 128


def grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def checked_offsets(offsets: list[int], tokens: int) -> list[int]:
    """``cu_seqlens`` refused unless it starts at 0, never falls and ends at the row's token count."""
    if offsets[:1] != [0] or offsets[-1] != tokens or offsets != sorted(offsets):
        raise ValueError(f"cu_seqlens {offsets[:8]} must start at 0, never fall and end at the {tokens} tokens")
    return offsets


def mamba2_einsum_scan(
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
    """``mamba2_scan``'s contract on the einsum pipeline. With ``cu_seqlens`` each span of the ``batch * length`` tokens
    in row-major order runs as a sequence of its own, one after another."""
    if cu_seqlens is None:
        output, final_state = grouped_chunk_scan(
            hidden_states, dt, A, B, C, _CHUNK_SIZE, D, dt_bias, initial_states, dt_softplus, dt_limit
        )
        return output, (final_state if return_final_states else None)
    flat = [tensor.reshape(1, -1, *tensor.shape[2:]) for tensor in (hidden_states, dt, B, C)]
    tokens = hidden_states.shape[0] * hidden_states.shape[1]
    offsets = checked_offsets((cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens).tolist(), tokens)
    outputs, finals = [], []
    for index, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        x, step, keys, queries = (tensor[:, start:stop] for tensor in flat)
        start_state = None if initial_states is None else initial_states[index : index + 1]
        output, final_state = grouped_chunk_scan(
            x, step, A, keys, queries, _CHUNK_SIZE, D, dt_bias, start_state, dt_softplus, dt_limit
        )
        outputs.append(output)
        finals.append(final_state)
    output = torch.cat(outputs, dim=1).reshape(hidden_states.shape)
    return output, (torch.cat(finals) if return_final_states else None)
