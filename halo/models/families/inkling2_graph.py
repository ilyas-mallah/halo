"""A CUDA graph of Inkling 2's text backbone, forward and backward, for the short rows whose step the host bounds. The
backbone takes the graph only where :func:`refusal` finds nothing in it that needs the host, and a refusal is final for
the run. One entry is kept: another row shape drops it and its memory pool. The capture follows an eager forward and
backward with every host read an error, so a read fails there, before a pool exists. Its input is the token ids or the
embeddings the trainer computed outside the backbone. ``HALO_INKLING2_BACKBONE_GRAPH=0`` keeps the eager backbone."""

from __future__ import annotations

import functools
import gc
import logging
import time
from collections.abc import Callable

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.models.introspection.loops import layer_passes
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

# The graph's pool holds the whole backbone's activations beside the allocator's own (+14 GiB at 1,024 tokens and +29 GiB
# at 2,048 on an H200), so the graph is for the rows whose step the host bounds, not for the ones the card does.
MAX_GRAPH_TOKENS = 2048
# The checkpoint plan reads the first step's memory and sets the unchecked calls from the second, so the first forwards
# find every call checkpointed. That refusal alone is not final until this many forwards have run.
_PLAN_PENDING = "a layer call is checkpointed"
PLAN_WAIT_FORWARDS = 3
MAX_REASON_CHARS = 300
_GRAPH_ATTR = "_inkling2_backbone_graph"
# The trainer's loss flags, which the trainer hands the backbone through ``**kwargs`` and no layer reads.
_INERT_KWARGS = ("return_token_accuracy", "use_token_scaling")
# The input-gradient hook transformers puts on the embedding does nothing a replay would lose: its ``requires_grad_`` is
# in the captured autograd graph. The checkpoint plan's counter reset is the other, which the graph's call makes itself.
_INPUT_GRADIENT_HOOK = "make_inputs_require_grads"
_HOOKS = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")


def refusal(model: nn.Module, inputs: torch.Tensor, kwargs: dict) -> str | None:
    """Every reason this training forward cannot take the graph, joined, or None. ``inputs`` is the backbone's one
    tensor (ids, or the embeddings Mini's trainer hands it); ``kwargs`` its other arguments, only the trainer's loss
    flags among them. Everything but the device is read here, so a CPU test reads it."""
    tail = getattr(model, "_call_tail", None)
    unchecked = len(tail.unchecked) if tail is not None else 0
    calls = sum(layer_passes(model.config))
    beyond = [k for k, v in kwargs.items() if v is not None and v is not False and k not in _INERT_KWARGS]
    reasons = [
        text
        for refused, text in (
            (not env_flag("HALO_INKLING2_BACKBONE_GRAPH", True), "HALO_INKLING2_BACKBONE_GRAPH is off"),
            (not 0 < inputs.shape[0] * inputs.shape[1] <= MAX_GRAPH_TOKENS, f"{tuple(inputs.shape[:2])} tokens"),
            (bool(beyond), f"an argument beyond the input ids or embeddings: {', '.join(beyond)}"),
            (get_global_world_size() != 1, "more than one rank"),
            (
                unchecked < calls and any(m.gradient_checkpointing for m in model.layers),
                _PLAN_PENDING,
            ),
            (any(p.grad is not None for p in model.parameters()), "a gradient is waiting in the parameters"),
            (any(getattr(m, "balancing_biases", None) is not None for m in model.modules()), "a balancing bias is on"),
            (_has_hooks(model), "a hook is registered"),
            (not _hopper(inputs), "not an SM90 device"),
        )
        if refused
    ]
    return "; ".join(reasons) or None


def _hopper(inputs: torch.Tensor) -> bool:
    return inputs.is_cuda and torch.cuda.get_device_capability(inputs.device)[0] >= 9


def _has_hooks(model: nn.Module) -> bool:
    counter_reset = getattr(getattr(model, "_call_tail", None), "reset", None)
    return any(
        hook != counter_reset and getattr(hook, "__name__", "") != _INPUT_GRADIENT_HOOK
        for module in model.modules()
        for name in _HOOKS
        for hook in getattr(module, name).values()
    )


class _Backbone(nn.Module):
    """What ``make_graphed_callables`` takes: a module whose parameters are the backbone's."""

    def __init__(self, model: nn.Module, call: Callable[[torch.Tensor], torch.Tensor]):
        super().__init__()
        self.model, self.call = model, call
        self.train(model.training)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.call(inputs)


class BackboneGraph:
    """The one captured backbone of a model. ``off`` holds the reason once the run is eager for good: a refused
    training forward, a capture that raised or a row of another shape."""

    def __init__(self):
        self.key: tuple | None = None
        self.graphed: Callable[[torch.Tensor], torch.Tensor] | None = None
        self.trainable: list[nn.Parameter] = []
        self.off: str | None = None
        self.waited = 0

    def run(self, model: nn.Module, call: Callable, inputs: torch.Tensor, kwargs: dict) -> torch.Tensor | None:
        """The backbone's hidden states for ``inputs``, replayed or, on the first row, captured; None where the
        caller runs the backbone eager."""
        if self.off is not None or not (model.training and torch.is_grad_enabled()):
            return None
        flags = tuple(
            sorted((k, v if v is None or isinstance(v, bool) else type(v).__name__) for k, v in kwargs.items())
        )
        key = (tuple(inputs.shape), inputs.dtype, inputs.requires_grad, flags)
        if self.graphed is None:
            self.off = refusal(model, inputs, kwargs)
            if self.off == _PLAN_PENDING and self.waited < PLAN_WAIT_FORWARDS:
                self.off, self.waited = None, self.waited + 1
                return None
            if self.off is None:
                self._capture(model, call, inputs, key)
        elif key != self.key:
            self._drop(f"a row of another shape {key[0]}")
        elif any(p.grad is not None for p in self.trainable):
            self._drop("a gradient is waiting in the parameters")
        if self.off is not None:
            _say_once(self.off)
            return None
        return self.graphed(inputs)

    def _drop(self, reason: str) -> None:
        """Eager for good, and the pool of the capture back: a row longer than it was captured for would not fit beside
        it."""
        self.key = self.graphed = None
        self.off = reason
        _free_memory()

    def _capture(self, model, call, inputs, key) -> None:
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        started, autocast = time.perf_counter(), torch.is_autocast_enabled("cuda")
        _free_memory()
        reserved = torch.cuda.memory_reserved()
        try:
            dtype = torch.get_autocast_dtype("cuda") if autocast else None
            with torch.amp.autocast("cuda", enabled=autocast, dtype=dtype, cache_enabled=False):
                _dry_run(call, _static(inputs))
                self.graphed = torch.cuda.make_graphed_callables(
                    _Backbone(model, call), (_static(inputs),), num_warmup_iters=1, allow_unused_input=True
                )
                differing = replay_differs(call, self.graphed, inputs, self.trainable)
                if differing:
                    raise RuntimeError(f"a replay differs from the eager backbone in {differing}")
            self.key = key
            logger.info(
                f"Inkling 2 backbone graph captured for {key[0]} in {time.perf_counter() - started:.1f} s; "
                f"reserved {reserved / 2**30:.2f} -> {torch.cuda.memory_reserved() / 2**30:.2f} GiB."
            )
        except Exception as error:
            self.graphed = None
            self.off = f"capture refused, {type(error).__name__}: {' '.join(str(error).split())[:MAX_REASON_CHARS]}"
        finally:
            for parameter in self.trainable:
                parameter.grad = None
            _free_memory()


@functools.cache
def _say_once(reason: str) -> None:
    logger.info(f"Inkling 2 backbone graph is off: {reason}.")


def _static(inputs: torch.Tensor) -> torch.Tensor:
    """A fresh tensor of ``inputs``' shape, dtype and ``requires_grad``, cut from the caller's autograd graph: the
    capture's static input, and what the dry run may run a backward through without touching the caller's."""
    return inputs.detach().clone().requires_grad_(inputs.requires_grad)


def _free_memory() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _dry_run(call: Callable[[torch.Tensor], torch.Tensor], inputs: torch.Tensor) -> None:
    """Two forwards and backwards. The first compiles and tunes what is lazy (a first call may wait on the host); the
    second has every host read an error, so a read fails here in eager, with its traceback, and before the capture's
    memory pool exists. Both leave the block masks filled for the capture."""
    call(inputs).float().sum().backward()
    mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        call(inputs).float().sum().backward()
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    torch.cuda.synchronize()


def replay_differs(
    call: Callable[[torch.Tensor], torch.Tensor],
    graphed: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    parameters: list[nn.Parameter],
) -> str:
    """What differs, bit for bit, between the eager backbone and one replay of its graph on the same input and the same
    loss weights: the hidden states, the input's gradient and every trainable parameter's gradient. A second eager run
    sets what bit equal can mean on this device: a gradient the eager backbone does not repeat is not held against the
    replay. Empty where nothing differs, which is the one condition for keeping the capture. No gradient is left behind."""
    weights: list[torch.Tensor] = []

    def forward_backward(function):
        static = _static(inputs)
        hidden = function(static)
        if not weights:
            generator = torch.Generator(device=hidden.device).manual_seed(0)
            weights.append(torch.randn(hidden.shape, generator=generator, device=hidden.device))
        (hidden.float() * weights[0]).sum().backward()
        grads = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
        for parameter in parameters:
            parameter.grad = None
        return hidden.detach().clone(), None if static.grad is None else static.grad.clone(), grads

    eager, repeat, replay = forward_backward(call), forward_backward(call), forward_backward(graphed)
    names = ["the hidden states"] * (not torch.equal(eager[0], replay[0]))
    names += ["the input gradient"] * (not _same(eager[1], repeat[1]) or not _same(eager[1], replay[1]))
    wrong = sum(_same(a, b) and not _same(a, c) for a, b, c in zip(eager[2], repeat[2], replay[2], strict=True))
    names += [f"{wrong} of {len(parameters)} parameter gradients"] * bool(wrong)
    return ", ".join(names)


def _same(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    return a is None and b is None or a is not None and b is not None and torch.equal(a, b)


def graph_of(model: nn.Module) -> BackboneGraph:
    if (graph := getattr(model, _GRAPH_ATTR, None)) is None:
        graph = BackboneGraph()
        setattr(model, _GRAPH_ATTR, graph)
    return graph
