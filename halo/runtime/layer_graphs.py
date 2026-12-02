"""CUDA graph replay of a layer's forward and backward, for the short rows where launching its kernels from Python costs
more than running them.

A graph keeps the addresses it was captured at, so the parameters are graph inputs, copied in on every replay. A
parameter that moves between steps (an FSDP2 unshard, an optimizer that swaps tensors) is then read where it is now. One
graph is captured on the first call with each tensor shape, outside backward, and at most ``max_shapes`` are kept, none for
more than ``max_tokens`` tokens (a graph holds its activations for good); every other call, a failed capture and a layer whose previous graph still waits for its backward run the layer eagerly.
A graph's saved activations are static, so a second graphed forward before the first one's backward would corrupt the
first; the ``pending`` flag turns that second forward eager."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
from torch.func import functional_call

logger = logging.getLogger(__name__)

_PLAIN = (type(None), bool, int, float, str)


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
    state = {"pending": False}
    mib: dict[tuple, float] = {}

    def capture(tensors, kwargs, order):
        def run(*flat):
            args = dict(zip(order, flat[: len(order)], strict=True))
            params = dict(zip(names, flat[len(order) :], strict=True))
            return functional_call(owner, params, (args[0],), {**kwargs, **{k: v for k, v in args.items() if k != 0}})

        samples = [t.detach().clone().requires_grad_(i == 0 or t.requires_grad) for i, t in enumerate(tensors)]
        params = [p.detach().clone().requires_grad_(p.requires_grad) for p in owner.parameters()]
        with torch.enable_grad():
            return torch.cuda.make_graphed_callables(run, (*samples, *params))

    def call(x, *rest, **kwargs):
        tensor_kwargs = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
        plain = {k: v for k, v in kwargs.items() if k not in tensor_kwargs}
        if rest or not x.is_cuda or not all(isinstance(v, _PLAIN) for v in plain.values()) or state["pending"]:
            return original(x, *rest, **kwargs)
        order = (0, *tensor_kwargs)
        tensors = [x, *tensor_kwargs.values()]
        # The autocast context is part of the key: a graph captured outside autocast answers in fp32
        # where the eager layer under autocast rounds to bf16, so the two must never share a graph.
        autocast = (
            torch.is_autocast_enabled(),
            torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None,
        )
        key = (
            tuple((tuple(t.shape), t.dtype) for t in tensors), tuple(order), tuple(sorted(plain.items())),
            autocast,
        )
        if key not in graphs:
            if (
                len(graphs) >= max_shapes
                or x.numel() > max_tokens * x.shape[-1]
                or torch._C._current_graph_task_id() != -1
            ):
                return original(x, *rest, **kwargs)
            before = torch.cuda.memory_allocated()
            try:
                graphs[key] = capture(tensors, plain, order)
            except Exception as error:
                logger.warning(f"{type(module).__name__}.{method}: no graph for {key[0]}: {error}")
                graphs[key] = None
            mib[key] = (torch.cuda.memory_allocated() - before) / 2**20
        graphed = graphs[key]
        if graphed is None:
            return original(x, *rest, **kwargs)
        out = graphed(*tensors, *owner.parameters())
        if torch.is_grad_enabled():
            first = next((o for o in (out if isinstance(out, tuple) else (out,)) if o.requires_grad), None)
            if first is not None:
                state["pending"] = True
                first.register_hook(lambda grad: state.__setitem__("pending", False))
        return out

    setattr(module, method, call)
    vars(module)["graph_pool_mib"] = mib
