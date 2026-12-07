#!/usr/bin/env python
"""Inkling 2's backbone CUDA graph on the tiny Inkling-2-Mini (the looped decoder), called as the kit's trainer calls
it: the embeddings computed outside the backbone, an all-ones mask and TRL's two loss flags. The eager dry run passes
under the host-read error mode and the backbone captures; three rows of fresh token values replay with hidden states
and every parameter gradient equal bit for bit to the eager backbone's (an eager repeat sets what bit equal can mean on
this device); a row of another shape drops the entry and its pool; a call that reads the host fails in the dry run with
no capture made. The pool a capture that raises leaves behind is measured, not required. The tiny model has no 50 GiB
pool and no FlashAttention-3, so this gates the plumbing and stands in for no point of the kit row.

``HALO_GRAPH_TEST_SMOKE=1`` runs the same checks on the CPU with the CUDA calls replaced by stand-ins: it reads control
flow only, never a capture."""

import contextlib
import importlib
import json
import logging
import os
import time

import torch

from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_graph as graph
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import apply_call_policy
from halo.models.introspection.loops import layer_passes
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.reporting import emit_result
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

SMOKE = os.environ.get("HALO_GRAPH_TEST_SMOKE") == "1"
DEV = "cpu" if SMOKE else "cuda"
# The kit runs bf16: its fused kernels and the grouped GEMM of the experts have no fp32 path.
DTYPE = torch.float32 if SMOKE else torch.bfloat16
SWITCH = "HALO_INKLING2_BACKBONE_GRAPH"
CPU_FLEX_TEST = "tests.cpu.models.test_inkling2_relative_flex"
# Past the tiny config's 16-token window and relative extent; a second shape to drop the entry on.
LENGTH, OTHER_LENGTH, ROWS = 48, 64, 3
TRAINER_KWARGS = {"return_token_accuracy": True, "use_token_scaling": False}
GIB = 2**30


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    model.config._attn_implementation = INKLING2_RELATIVE_FLEX
    text = model.to(DEV, DTYPE).model
    calls = sum(layer_passes(model.config))
    apply_call_policy(text, calls, calls)
    return model, text


def _step(model, text, length: int, seed: int, weights):
    """The backbone's hidden states and parameter gradients for one row, called as the kit's trainer calls it, the
    gradients left unset as the trainer does."""
    ids = torch.randint(3, model.config.vocab_size, (1, length), generator=torch.Generator().manual_seed(seed)).to(DEV)
    embeds = model.get_input_embeddings()(ids)
    mask = torch.ones_like(ids)
    hidden = text(inputs_embeds=embeds, attention_mask=mask, use_cache=False, cache=None, **TRAINER_KWARGS)
    (hidden.last_hidden_state.float() * weights[length]).sum().backward()
    grads = {name: p.grad.detach().clone() for name, p in text.named_parameters() if p.grad is not None}
    out = hidden.last_hidden_state.detach().clone()
    for parameter in text.parameters():
        parameter.grad = None
    return out, grads


def _gap(a: dict, b: dict) -> float:
    """The largest relative difference between two gradient sets, 0 when every one is equal bit for bit."""
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    worst = 0.0
    for name in a:
        if not torch.equal(a[name], b[name]):
            worst = max(worst, ((a[name] - b[name]).abs().max() / b[name].abs().max().clamp(min=1e-30)).item())
    return worst


def _smoke_cuda(stack: contextlib.ExitStack) -> None:
    """CPU stand-ins for the CUDA calls the graph makes, and its device test."""
    mode = ["default"]
    patches = {
        "make_graphed_callables": lambda module, sample_args, **_: module,
        "synchronize": lambda *_: None,
        "empty_cache": lambda: None,
        "memory_reserved": lambda *_: 0,
        "get_sync_debug_mode": lambda: mode[-1],
        "set_sync_debug_mode": lambda value: mode.append(value),
    }
    for name, stand_in in patches.items():
        original = getattr(torch.cuda, name)
        setattr(torch.cuda, name, stand_in)
        stack.callback(setattr, torch.cuda, name, original)
    original = graph._hopper
    graph._hopper = lambda _: True
    stack.callback(setattr, graph, "_hopper", original)
    stack.enter_context(importlib.import_module(CPU_FLEX_TEST).kernel_on_cpu())


def _expect(condition, detail) -> None:
    assert condition, detail


def run_checks(checks: dict[str, bool]) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    model, text = _model()
    weights = {
        length: torch.randn(1, length, model.config.hidden_size, generator=torch.Generator().manual_seed(5)).to(DEV)
        for length in (LENGTH, OTHER_LENGTH)
    }
    os.environ[SWITCH] = "0"
    eager = [_step(model, text, LENGTH, seed, weights) for seed in range(ROWS)]
    eager_other = _step(model, text, OTHER_LENGTH, 99, weights)
    repeat = _step(model, text, LENGTH, 0, weights)
    floor = _gap(repeat[1], eager[0][1])
    metrics = {
        "eager_repeat_gradient_gap": floor,
        "eager_repeat_hidden_equal": float(torch.equal(repeat[0], eager[0][0])),
    }
    os.environ[SWITCH] = "1"
    setattr(text, graph._GRAPH_ATTR, None)  # the eager rows ran with the switch off, which a refusal makes final
    entry = graph.graph_of(text)
    started = time.perf_counter()
    graphed = [_step(model, text, LENGTH, 0, weights)]
    metrics["first_row_s"] = round(time.perf_counter() - started, 2)
    record_check(
        checks,
        "the_kit_call_captures_once_with_the_dry_run_before",
        lambda: _expect(entry.graphed is not None and entry.off is None, f"no capture, off: {entry.off}"),
    )
    first = entry.graphed
    graphed += [_step(model, text, LENGTH, seed, weights) for seed in range(1, ROWS)]
    record_check(
        checks, "three_rows_replay_with_one_capture", lambda: _expect(entry.graphed is first is not None, entry.off)
    )
    hidden_equal = [torch.equal(g[0], e[0]) for g, e in zip(graphed, eager, strict=True)]
    gaps = [_gap(g[1], e[1]) for g, e in zip(graphed, eager, strict=True)]
    metrics |= {"graph_hidden_equal_rows": sum(hidden_equal), "graph_gradient_gap_max": max(gaps)}
    record_check(checks, "hidden_states_bit_equal_to_eager", lambda: _expect(all(hidden_equal), hidden_equal))
    record_check(checks, "gradients_bit_equal_to_eager", lambda: _expect(max(gaps) <= floor, f"{gaps}, floor {floor}"))
    record_check(checks, "gradients_within_1e-5_of_eager", lambda: _expect(max(gaps) < 1e-5, gaps))
    moved = _step(model, text, OTHER_LENGTH, 99, weights)
    record_check(
        checks,
        "a_second_shape_drops_the_entry_and_runs_eager_for_good",
        lambda: _expect(
            entry.graphed is None and "another shape" in (entry.off or "") and torch.equal(moved[0], eager_other[0]),
            entry.off,
        ),
    )
    probe = graph.BackboneGraph()
    weight = next(p for p in text.parameters() if p.requires_grad)

    def reads_the_host(tensor):
        if SMOKE and torch.cuda.get_sync_debug_mode() == "error":
            raise RuntimeError("called a synchronizing CUDA operation")
        return (weight.sum() * tensor.float()).unsqueeze(-1) * weight.sum().item()

    embeds = torch.zeros(1, LENGTH, model.config.hidden_size, device=DEV, dtype=DTYPE, requires_grad=True)
    probe.run(text, reads_the_host, embeds, TRAINER_KWARGS)
    record_check(
        checks,
        "a_host_read_fails_the_dry_run_before_any_capture",
        lambda: _expect(probe.graphed is None and "synchronizing" in (probe.off or ""), probe.off),
    )
    print(f"GRAPH_TEST_REASONS {json.dumps({'kit_call': entry.off, 'host_read': probe.off})}", flush=True)
    if not SMOKE:
        metrics["reserved_after_all_gib"] = round(torch.cuda.memory_reserved() / GIB, 3)
    return metrics


@gpu_test_main(exact_world_size=1, prefix="inkling2_graph", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    return {"metrics": run_checks(checks), "checks": checks}


def _smoke() -> int:
    logging.basicConfig(level=logging.INFO)
    checks: dict[str, bool] = {}
    with contextlib.ExitStack() as stack:
        _smoke_cuda(stack)
        metrics = run_checks(checks)
    print(f"GRAPH_TEST_SMOKE {checks} {metrics}", flush=True)
    emit_result("pass" if all(checks.values()) else "fail", checks=checks, metrics=metrics)
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(_smoke() if SMOKE else run())
