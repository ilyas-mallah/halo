"""CUDA graph replay of a layer's forward and backward, for the short rows where launching its kernels from Python costs
more than running them.

A graph keeps the addresses it was captured at, so the parameters are graph inputs, copied in on every replay. A
parameter that moves between steps (an FSDP2 unshard, an optimizer that swaps tensors) is then read where it is now. One
graph is captured on the first call with each tensor shape, outside backward, and at most ``max_shapes`` are kept, none
for more than ``max_tokens`` tokens (a graph holds its activations for good). Every other call runs the layer eagerly:
a shape past those limits, a failed capture, a call with no rows, and a layer whose previous graph still waits for its
backward. Each reason is counted and logged once per layer method; :func:`graph_decision` holds the rules.
A graph's saved activations and its output are static storage, so a second graphed forward before the first one's
backward, or while a tensor the caller kept from the last replay is still alive, would corrupt what it holds; both
turn that forward eager. A dtype in the key keeps a graph captured outside autocast from answering inside it.

The graphed methods hold no collective, so ranks that decide differently (a capture that failed on one card) only
differ in speed, never in what they send."""

from __future__ import annotations

import logging
import weakref
from collections import Counter
from collections.abc import Callable

import torch
from torch.func import functional_call

logger = logging.getLogger(__name__)

_PLAIN = (type(None), bool, int, float, str, torch.dtype)
# (layer method, reason) pairs already logged: one line per pair for the run, then only the counts.
_LOGGED: set[tuple[str, str]] = set()

REPLAY = "replay"
CAPTURE = "capture"
EAGER_NOT_CUDA = "eager: input is not on a CUDA device"
EAGER_ARGUMENTS = "eager: an argument is not a tensor or a plain value"
EAGER_EMPTY = "eager: the layer sees no rows"
EAGER_TOO_MANY_TOKENS = "eager: more tokens than the graph limit"
EAGER_SHAPE_BUDGET = "eager: the layer already holds its graphs for other shapes"
EAGER_IN_BACKWARD = "eager: first sight of this shape is inside a backward"
EAGER_CAPTURE_FAILED = "eager: capture failed for this shape"
EAGER_BACKWARD_PENDING = "eager: the previous graphed forward still waits for its backward"
EAGER_OUTPUT_HELD = "eager: the caller still holds the previous replay's output"


def graph_decision(
    *,
    on_cuda: bool,
    plain_arguments: bool,
    rows: int,
    shape_known: bool,
    failed: bool,
    graphs_held: int,
    max_shapes: int,
    max_rows: int,
    in_backward: bool,
    pending: bool,
    held: bool,
) -> str:
    """The path one call of a graphed layer takes: ``replay``, ``capture`` or an ``eager: ...`` reason. ``rows`` is the
    activation's element count over its width (the tokens), ``failed`` that an earlier capture for this shape raised."""
    if not on_cuda:
        return EAGER_NOT_CUDA
    if not plain_arguments:
        return EAGER_ARGUMENTS
    if pending:
        return EAGER_BACKWARD_PENDING
    if held:
        return EAGER_OUTPUT_HELD
    if rows <= 0:
        return EAGER_EMPTY
    if shape_known:
        return EAGER_CAPTURE_FAILED if failed else REPLAY
    if rows > max_rows:
        return EAGER_TOO_MANY_TOKENS
    if graphs_held >= max_shapes:
        return EAGER_SHAPE_BUDGET
    if in_backward:
        return EAGER_IN_BACKWARD
    return CAPTURE


class _Call(torch.nn.Module):
    """``owner``'s method as a module, so ``functional_call`` can swap the owner's parameters under it."""

    def __init__(self, owner: torch.nn.Module, call: Callable):
        super().__init__()
        self.owner, self.call = owner, call

    def forward(self, *args, **kwargs):
        return self.call(*args, **kwargs)


def graph_forward(
    module: torch.nn.Module, method: str = "forward", max_shapes: int = 4, max_tokens: int = 4096
) -> None:
    """Replace ``module.<method>`` by lazily captured graphs. The first tensor argument is the activation and always
    carries a gradient; other tensors, such as a mask, are graph inputs with the gradient they arrive with. The method
    returns a tensor or a tuple of tensors, and may read a buffer that is updated in place."""
    original = getattr(module, method)
    owner = _Call(module, original)
    names = [name for name, _ in owner.named_parameters()]
    graphs: dict[tuple, Callable | None] = {}
    state: dict = {"pending": False, "held": [], "replays": 0, "eager": 0, "reasons": Counter()}
    mib: dict[tuple, float] = {}
    label = f"{type(module).__name__}.{method}"

    def capture(positional, keyword, kwargs):
        def run(*flat):
            split = len(positional) + len(keyword)
            args = tuple(flat[: len(positional)])
            extra = dict(zip(keyword, flat[len(positional) : split], strict=True))
            params = dict(zip(names, flat[split:], strict=True))
            return functional_call(owner, params, args, {**kwargs, **extra})

        tensors = (*positional, *keyword.values())
        samples = [t.detach().clone().requires_grad_(i == 0 or t.requires_grad) for i, t in enumerate(tensors)]
        params = [p.detach().clone().requires_grad_(p.requires_grad) for p in owner.parameters()]
        with torch.enable_grad():
            # A method uses a subset of its owner's parameters (the routed compute never reads the router), and
            # make_graphed_callables refuses an input its warm-up left unused.
            return torch.cuda.make_graphed_callables(run, (*samples, *params), allow_unused_input=True)

    def run_eager(reason, x, rest, kwargs):
        state["eager"] += 1
        if (label, reason) not in _LOGGED:
            _LOGGED.add((label, reason))
            logger.warning(f"{label}: runs eagerly ({reason}); later calls for the same reason are only counted")
        state["reasons"][reason] += 1
        return original(x, *rest, **kwargs)

    def call(x, *rest, **kwargs):
        tensor_kwargs = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
        plain = {k: v for k, v in kwargs.items() if k not in tensor_kwargs}
        # A replay writes the graph's own storage: an output the caller still holds from the last one would change
        # under it, so the call runs eagerly until every held tensor is dead.
        state["held"] = [held for held in state["held"] if held() is not None]
        autocast = (torch.is_autocast_enabled(x.device.type), torch.get_autocast_dtype(x.device.type))
        positional = (x, *rest)
        plain_values = all(isinstance(v, _PLAIN) for v in plain.values())
        shapes = tuple(
            (tuple(t.shape), t.dtype) for t in (*positional, *tensor_kwargs.values()) if isinstance(t, torch.Tensor)
        )
        key = (shapes, tuple(tensor_kwargs), tuple(sorted(plain.items())) if plain_values else (), autocast)
        rows = x.numel() // x.shape[-1] if x.dim() and x.shape[-1] else 0
        decision = graph_decision(
            on_cuda=x.is_cuda,
            plain_arguments=all(isinstance(t, torch.Tensor) for t in rest) and plain_values,
            rows=rows,
            shape_known=key in graphs,
            failed=graphs.get(key) is None,
            graphs_held=len(graphs),
            max_shapes=max_shapes,
            max_rows=max_tokens,
            in_backward=x.is_cuda and torch._C._current_graph_task_id() != -1,
            pending=state["pending"],
            held=bool(state["held"]),
        )
        if decision == CAPTURE:
            before = torch.cuda.memory_allocated()
            try:
                graphs[key] = capture(positional, tensor_kwargs, plain)
            except Exception as error:
                logger.warning(f"{label}: no graph for {key[0]}: {error}")
                graphs[key] = None
            mib[key] = (torch.cuda.memory_allocated() - before) / 2**20
            decision = REPLAY if graphs[key] is not None else EAGER_CAPTURE_FAILED
        if decision != REPLAY:
            return run_eager(decision, x, rest, kwargs)
        out = graphs[key](*positional, *tensor_kwargs.values(), *owner.parameters())
        state["replays"] += 1
        outputs = out if isinstance(out, tuple) else (out,)
        state["held"] = [weakref.ref(o) for o in outputs if isinstance(o, torch.Tensor)]
        if torch.is_grad_enabled():
            first = next((o for o in outputs if o.requires_grad), None)
            if first is not None:
                state["pending"] = True
                first.register_hook(lambda grad: state.__setitem__("pending", False))
        return out

    setattr(module, method, call)
    vars(module)["graph_pool_mib"] = mib
    vars(module)["graph_replays"] = state
