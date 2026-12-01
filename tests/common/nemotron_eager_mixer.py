"""Nemotron-H's Mamba mixer as it ran before the fused pointwise kernels: upstream's forward with its eager skip, gate and
norm ops, over a scan wrapper whose input ops ahead of FLA's kernel are eager. The baseline the fused path is timed and
held against."""

import contextlib

import torch
import torch.nn.functional as F
from fla.ops.simple_gla import chunk_simple_gla
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

# Captured at import, before the toolkit's patch replaces it.
STOCK_FORWARD = nemotron_modeling.NemotronHMamba2Mixer.forward


def eager_chunk_scan(
    hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, return_final_states, **_
):
    dt = torch.clamp(F.softplus(dt + dt_bias.to(dt.dtype)), min=dt_limit[0], max=dt_limit[1]).float()
    x = hidden_states.float()
    repeats = hidden_states.shape[2] // B.shape[2]
    q, k = (t.to(hidden_states.dtype).repeat_interleave(repeats, dim=2) for t in (C, B))
    v = (x * dt[..., None]).to(hidden_states.dtype)
    output = chunk_simple_gla(q, k, v, g=A.float() * dt, scale=1.0, state_v_first=True)[0]
    return output.reshape(x.shape).float() + D[..., None] * x


@contextlib.contextmanager
def eager_mixer():
    """Mixers run upstream's forward over the eager scan wrapper inside the block."""
    mixer = nemotron_modeling.NemotronHMamba2Mixer
    patched, scan = mixer.forward, nemotron_modeling.mamba2_chunk_scan
    mixer.forward, nemotron_modeling.mamba2_chunk_scan = STOCK_FORWARD, eager_chunk_scan
    try:
        yield
    finally:
        mixer.forward, nemotron_modeling.mamba2_chunk_scan = patched, scan
