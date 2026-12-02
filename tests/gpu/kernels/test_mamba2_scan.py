#!/usr/bin/env python
"""Nemotron-H's fused Mamba scan against float64, per tensor: output, final state and every gradient, at the release's
heads and state size, with Mamba's init ranges and a fast-decay case, a packed row against each document alone, and a
carried state. The einsum oracle it replaces is held to the same bars. The float64 reference takes the shipped path's
own dt rounding, which both paths share, so the bars measure the scan and not that rounding."""

import functools
import math

import torch

from halo.kernels.mamba2_einsum import grouped_chunk_scan
from halo.kernels.mamba2_scan import fla_refuses_gated_backward, mamba2_scan
from tests.common.harness import gpu_test_main, record_check
from tests.common.mamba2_reference import discretized_dt, mamba2_reference
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
# The Lightning release: 64 heads of 64, 8 groups, state 128, chunk 128.
_HEADS, _GROUPS, _HEAD_DIM, _STATE, _CHUNK = 64, 8, 64, 128, 128
_LIMIT = (0.0, float("inf"))
_ACTIVATIONS = ("hidden_states", "dt", "B", "C")
# Fused scan on bf16 inputs measured at output 1.4e-3, state 2.1e-3 and gradients 2e-3 to 7e-3, as every gradient of a
# bf16 leaf carries its own rounding.
_OUTPUT_BAR = 3e-3
_STATE_BAR = 4e-3
_GRAD_BAR = 1.5e-2
# A document in a packed row against the same document alone through the same kernel.
_PACKED_BAR = 3e-3
# The state crossing documents moves the output (measured 2e-2 to 1e-1) by several times the scan's own error.
_CROSSING_MIN = 1e-2
_ROW_TOKENS = 2048
_STRESS_TOKENS = 1024
_PACKED_ROWS = {
    "six_documents": ((700, 333, 1, 64, 1000, 17, 1, 8, 128, 128, 128, 128),),
    "two_rows": ((1000, 1048), (2048,)),
    "short_documents": ((128,) * 16,),
}


def _values(device, tokens: int, a_range, dt_range, dt_noise: float, batch: int = 1) -> dict[str, torch.Tensor]:
    """The mixer's tensors: activations bf16, ``A_log``, ``D`` and ``dt_bias`` fp32, ``dt_bias`` inverting softplus at a
    step drawn log-uniformly from ``dt_range`` as Mamba's init does."""
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def normal(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    log_step = torch.empty(_HEADS, device=device).uniform_(*map(math.log, dt_range), generator=generator)
    step = log_step.exp()
    values = {
        "hidden_states": normal(batch, tokens, _HEADS, _HEAD_DIM),
        "dt": dt_noise * normal(batch, tokens, _HEADS),
        "B": normal(batch, tokens, _GROUPS, _STATE),
        "C": normal(batch, tokens, _GROUPS, _STATE),
        "A_log": torch.empty(_HEADS, device=device).uniform_(*a_range, generator=generator).log(),
        "D": 1 + 0.1 * normal(_HEADS),
        "dt_bias": step + torch.log(-torch.expm1(-step)),
    }
    dtypes = {name: torch.bfloat16 if name in _ACTIVATIONS else torch.float32 for name in values}
    return {name: tensor.to(dtypes[name]) for name, tensor in values.items()}


def _wide(values: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The reference's inputs: the same numbers in float64, but ``dt`` and ``dt_bias`` as shipped, whose rounding the
    scan takes as given."""
    return {name: tensor if name in ("dt", "dt_bias") else tensor.double() for name, tensor in values.items()}


def _kernel(leaves, initial_states=None, **offsets):
    A = -torch.exp(leaves["A_log"].float())
    return mamba2_scan(
        leaves["hidden_states"],
        leaves["dt"],
        A,
        leaves["B"],
        leaves["C"],
        leaves["D"],
        leaves["dt_bias"],
        True,
        _LIMIT,
        initial_states=initial_states,
        return_final_states=True,
        **offsets,
    )


def _oracle(leaves, initial_states=None):
    A = -torch.exp(leaves["A_log"].float())
    return grouped_chunk_scan(
        leaves["hidden_states"],
        leaves["dt"],
        A,
        leaves["B"],
        leaves["C"],
        _CHUNK,
        leaves["D"],
        leaves["dt_bias"],
        initial_states,
        True,
        _LIMIT,
    )


def _reference(leaves, initial_states=None, **offsets):
    step = discretized_dt(leaves["dt"], leaves["dt_bias"], True, _LIMIT)
    A = -torch.exp(leaves["A_log"].double())
    return mamba2_reference(
        leaves["hidden_states"], step, A, leaves["B"], leaves["C"], leaves["D"], initial_states, **offsets
    )


def _evaluate(scan, values, weights, initial_states=None):
    """The scan's output, final state and the gradient per input (and the carried state) of
    ``sum(output * weights[0]) + sum(state * weights[1])``."""
    leaves = {name: tensor.detach().clone().requires_grad_() for name, tensor in values.items()}
    start = None if initial_states is None else initial_states.detach().clone().requires_grad_()
    output, state = scan(leaves, start)
    ((output.double() * weights[0]).sum() + (state.double() * weights[1]).sum()).backward()
    gradients = {name: leaf.grad.double() for name, leaf in leaves.items()}
    if start is not None:
        gradients["initial_states"] = start.grad.double()
    return output.detach().double(), state.detach().double(), gradients


def _errors(got, reference) -> dict[str, float]:
    errors = {"output": fro_rel_err(got[0], reference[0]), "state": fro_rel_err(got[1], reference[1])}
    errors.update({f"d{name}": fro_rel_err(grad, reference[2][name]) for name, grad in got[2].items()})
    return errors


def _bars(errors: dict[str, float]) -> dict[str, float]:
    return {name: _OUTPUT_BAR if name == "output" else _STATE_BAR if name == "state" else _GRAD_BAR for name in errors}


def _assert_within_bars(label: str, got, reference) -> None:
    errors = _errors(got, reference)
    log(f"  {label}: " + ", ".join(f"{name} {error:.1e}" for name, error in errors.items()))
    over = [name for name, bar in _bars(errors).items() if not errors[name] <= bar]
    assert not over, f"{label} exceeds its bar on {over}"


def _weights(device, values, spans: int):
    batch, tokens = values["hidden_states"].shape[:2]
    return (
        torch.randn(batch, tokens, _HEADS, _HEAD_DIM, device=device, dtype=torch.float64),
        torch.randn(spans, _HEADS, _HEAD_DIM, _STATE, device=device, dtype=torch.float64),
    )


def _check_against_float64(device, tokens: int, a_range, dt_range, dt_noise: float) -> None:
    values = _values(device, tokens, a_range, dt_range, dt_noise)
    weights = _weights(device, values, 1)
    reference = _evaluate(lambda leaves, _: _reference(leaves), _wide(values), weights)
    for label, scan in (("fused scan", _kernel), ("einsum oracle", _oracle)):
        _assert_within_bars(
            label, _evaluate(lambda leaves, start, scan=scan: scan(leaves), values, weights), reference
        )


def _offsets(device, rows) -> dict[str, torch.Tensor]:
    edges = [0]
    for lengths in rows:
        for length in lengths:
            edges.append(edges[-1] + length)
    return {"cu_seqlens": torch.tensor(edges, device=device), "cu_seqlens_cpu": torch.tensor(edges)}


def _documents_alone(leaves, rows):
    """The kernel on each document as a row of its own, back in the packed layout."""
    A = -torch.exp(leaves["A_log"].float())
    pieces = []
    for row, lengths in enumerate(rows):
        start = 0
        for length in lengths:
            stop = start + length
            part = {name: leaves[name][row : row + 1, start:stop] for name in _ACTIVATIONS}
            output, _ = mamba2_scan(
                part["hidden_states"],
                part["dt"],
                A,
                part["B"],
                part["C"],
                leaves["D"],
                leaves["dt_bias"],
                True,
                _LIMIT,
            )
            pieces.append(output)
            start = stop
    return torch.cat(pieces, dim=1).reshape(leaves["hidden_states"].shape)


def _check_packed_row(device, rows) -> None:
    values = _values(device, sum(rows[0]), (1, 16), (1e-3, 1e-1), 0.1, batch=len(rows))
    offsets = _offsets(device, rows)
    documents = len(offsets["cu_seqlens"]) - 1
    weights = _weights(device, values, documents)
    reference = _evaluate(
        lambda leaves, _: _reference(leaves, **{"cu_seqlens": offsets["cu_seqlens"]}), _wide(values), weights
    )
    packed = _evaluate(lambda leaves, _: _kernel(leaves, **offsets), values, weights)
    _assert_within_bars("packed row against float64 documents alone", packed, reference)
    with torch.no_grad():
        leaves = {name: tensor.clone() for name, tensor in values.items()}
        alone = _documents_alone(leaves, rows).double()
        crossing = _kernel(leaves)[0].double()
    apart = fro_rel_err(packed[0], alone)
    crossed = fro_rel_err(crossing, alone)
    log(f"  packed against each document alone {apart:.1e}, the whole row without offsets {crossed:.1e}")
    assert apart <= _PACKED_BAR, f"a document moved by {apart:.2e} inside its row"
    if len(rows[0]) > 1:
        assert crossed >= _CROSSING_MIN, f"the whole row moved only {crossed:.2e}, so the row tests nothing"


def _check_carried_state(device) -> None:
    values = _values(device, _STRESS_TOKENS, (1, 16), (1e-3, 1e-1), 0.1, batch=2)
    start = 0.5 * torch.randn(2, _HEADS, _HEAD_DIM, _STATE, device=device)
    weights = _weights(device, values, 2)
    reference = _evaluate(lambda leaves, state: _reference(leaves, state), _wide(values), weights, start.double())
    for label, scan in (("fused scan", _kernel), ("einsum oracle", _oracle)):
        got = _evaluate(lambda leaves, state, scan=scan: scan(leaves, state), values, weights, start)
        _assert_within_bars(f"{label} carrying a state", got, reference)


@gpu_test_main(exact_world_size=1, prefix="mamba2_scan")
def run(ctx):
    device = ctx.device
    log(f"  the fused scan runs on {'the einsum pipeline' if fla_refuses_gated_backward(device) else 'FLA'} here")
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "matches_float64[init_ranges]",
        functools.partial(_check_against_float64, device, _ROW_TOKENS, (1, 16), (1e-3, 1e-1), 0.1),
    )
    record_check(
        checks,
        "matches_float64[fast_decay]",
        functools.partial(_check_against_float64, device, _STRESS_TOKENS, (16, 16), (0.1, 0.1), 0.0),
    )
    for name, rows in _PACKED_ROWS.items():
        record_check(
            checks, f"packed_row_equals_documents_alone[{name}]", functools.partial(_check_packed_row, device, rows)
        )
    record_check(checks, "carries_a_state", functools.partial(_check_carried_state, device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
