"""CUDA graph replay of a layer's forward and backward, for the short rows where launching kernels from Python costs
more than running them: the parameters the layer reads are graph inputs copied in on every replay, at most
``max_shapes`` graphs are kept per layer and none past ``max_tokens`` tokens, a checkpointed layer, every other call
and a failed capture run the layer eagerly, and ``pending`` keeps a second forward off a graph's static activations."""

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
    names: list[str] = []
    graphs: dict[tuple, Callable | None] = {}
    state = {"pending": False}
    mib: dict[tuple, float] = {}
    replays = [0]  # successful graph replays, read by the callback at train end

    def capture(tensors, kwargs, order):
        def run(*flat):
            args = dict(zip(order, flat[: len(order)], strict=True))
            params = dict(zip(names, flat[len(order) :], strict=True))
            return functional_call(owner, params, (args[0],), {**kwargs, **{k: v for k, v in args.items() if k != 0}})

        samples = [t.detach().clone().requires_grad_(i == 0 or t.requires_grad) for i, t in enumerate(tensors)]
        with torch.enable_grad():
            if not names:
                # One eager backward names the trainable parameters the method reads; the others stay out of the graph.
                named = dict(owner.named_parameters())
                trainable = [n for n, p in named.items() if p.requires_grad]
                out = original(samples[0], **kwargs, **dict(zip(order[1:], samples[1:], strict=True)))
                outs = [o for o in (out if isinstance(out, tuple) else (out,)) if o.requires_grad]
                ones = [torch.ones_like(o) for o in outs]
                grads = torch.autograd.grad(outs, [named[n] for n in trainable], ones, allow_unused=True)
                unread = {n for n, g in zip(trainable, grads, strict=True) if g is None}
                names.extend(n for n in named if n not in unread)
                # The probe's graph holds the samples' accumulate nodes on this stream: the capture must not meet them.
                del out, outs, grads
            params = [p.detach().clone().requires_grad_(p.requires_grad) for p in read()]
            return torch.cuda.make_graphed_callables(run, (*samples, *params))

    def read():
        return [p for n, p in owner.named_parameters() if n in names]

    def call(x, *rest, **kwargs):
        tensor_kwargs = {k: v for k, v in kwargs.items() if isinstance(v, torch.Tensor)}
        plain = {k: v for k, v in kwargs.items() if k not in tensor_kwargs}
        if (
            rest
            or not x.is_cuda
            or not all(isinstance(v, _PLAIN) for v in plain.values())
            or state["pending"]
            or getattr(module, "gradient_checkpointing", False)
        ):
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
            tuple((tuple(t.shape), t.dtype, t.requires_grad) for t in tensors),
            tuple(order),
            tuple(sorted(plain.items())),
            module.training,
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
                mib[key] = (torch.cuda.memory_allocated() - before) / 2**20
            except Exception as error:
                logger.warning(f"{type(module).__name__}.{method}: no graph for {key[0]}: {error}")
                graphs[key] = None
        graphed = graphs[key]
        if graphed is None:
            return original(x, *rest, **kwargs)
        out = graphed(*tensors, *read())
        replays[0] += 1
        if torch.is_grad_enabled():
            first = next((o for o in (out if isinstance(out, tuple) else (out,)) if o.requires_grad), None)
            if first is not None:
                state["pending"] = True
                first.register_hook(lambda grad: state.__setitem__("pending", False))
        # A replay overwrites the graph's output storage, even after its backward has run.
        return tuple(t.clone() for t in out) if isinstance(out, tuple) else out.clone()

    setattr(module, method, call)
    vars(module)["graph_pool_mib"] = mib
    vars(module)["graph_replays"] = replays
