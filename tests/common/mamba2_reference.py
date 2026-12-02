"""Mamba-2's SSD scan in float64, two ways that share no code with the kernel or the chunked einsum: the sequential
recurrence, the definition, and its closed quadratic form, whose per-head memory lets it reach thousands of tokens."""

import torch
from torch.utils.checkpoint import checkpoint


def discretized_dt(dt, dt_bias, dt_softplus, dt_limit):
    """The step the scan takes, with the rounding the shipped path gives it: bias, softplus and clamp in ``dt``'s own
    dtype. Pass float64 inputs for the exact step."""
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = torch.nn.functional.softplus(dt)
    return torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])


def _recurrence(x, dt, A, B, C, state):
    """One sequence ``x`` [t, h, p], ``dt`` [t, h], ``B`` and ``C`` [t, h, n]: h_t = exp(A dt_t) h_{t-1} + dt_t x_t B_t,
    y_t = C_t h_t, with ``state`` [h, p, n]."""
    outputs = []
    for step in range(x.shape[0]):
        decay = torch.exp(A * dt[step])
        state = decay[:, None, None] * state + (dt[step][:, None] * x[step])[:, :, None] * B[step][:, None, :]
        outputs.append(torch.einsum("hpn,hn->hp", state, C[step]))
    return torch.stack(outputs), state


def _head_quadratic(x, dt, A, B, C, state):
    """One head: ``x`` [t, p], ``dt`` [t], ``B`` and ``C`` [t, n], ``state`` [p, n]. Every exponent is a sum of
    non-positive terms, so nothing overflows however long the span."""
    length = x.shape[0]
    cumulative = torch.cumsum(A * dt, 0)
    decay = torch.exp(
        (cumulative[:, None] - cumulative[None, :]).masked_fill(
            ~torch.tril(torch.ones(length, length, dtype=torch.bool, device=x.device)), -torch.inf
        )
    )
    values = x * dt[:, None]
    scores = (C @ B.T) * decay
    output = scores @ values + torch.exp(cumulative)[:, None] * (C @ state.T)
    weights = torch.exp(cumulative[-1] - cumulative)
    final = torch.exp(cumulative[-1]) * state + (values * weights[:, None]).T @ B
    return output, final


def _span(method, x, dt, A, B, C, state):
    heads, groups = x.shape[1], B.shape[1]
    B, C = (tensor.repeat_interleave(heads // groups, dim=1) for tensor in (B, C))
    if method == "recurrence":
        return _recurrence(x, dt, A, B, C, state)
    outputs, finals = zip(
        *(
            checkpoint(_head_quadratic, x[:, h], dt[:, h], A[h], B[:, h], C[:, h], state[h], use_reentrant=False)
            for h in range(heads)
        ),
        strict=True,
    )
    return torch.stack(outputs, dim=1), torch.stack(finals)


def mamba2_reference(hidden_states, dt, A, B, C, D, initial_states=None, cu_seqlens=None, method="quadratic"):
    """Output [batch, length, heads, head_dim] (float64, ``D`` skip included) and the state after each span
    [spans, heads, head_dim, state], for the step ``dt`` (``discretized_dt``). Each row is one span, or ``cu_seqlens``
    (offsets into the ``batch * length`` tokens in row-major order) cuts them into spans that each start from zero, or
    from ``initial_states[span]``. ``method`` is "recurrence" or "quadratic"; autograd flows to every input, the
    quadratic form recomputed per head in the backward."""
    batch, length, heads, head_dim = hidden_states.shape
    x, dt, A, B, C, D = (tensor.double() for tensor in (hidden_states, dt, A, B, C, D))
    if cu_seqlens is None:
        edges = [(row, 0, length) for row in range(batch)]
    else:
        x, dt, B, C = (tensor.reshape(1, -1, *tensor.shape[2:]) for tensor in (x, dt, B, C))
        offsets = cu_seqlens.tolist()
        edges = [(0, start, stop) for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]
    zero = torch.zeros(heads, head_dim, B.shape[-1], dtype=torch.float64, device=x.device)
    outputs, states = [], []
    for index, (row, start, stop) in enumerate(edges):
        state = zero if initial_states is None else initial_states[index].double()
        output, final = _span(
            method, x[row, start:stop], dt[row, start:stop], A, B[row, start:stop], C[row, start:stop], state
        )
        outputs.append(output + D[:, None] * x[row, start:stop])
        states.append(final)
    stacked = torch.cat(outputs) if cu_seqlens is not None else torch.stack(outputs)
    return stacked.reshape(batch, length, heads, head_dim), torch.stack(states)
