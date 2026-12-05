"""A Triton runtime without a GPU: a driver, a backend that parses options and a compile step that hands out recording
kernels, so a launch runs ``JITFunction.run`` end to end on CPU tensors and every call into the C launcher is kept."""

from collections import defaultdict
from types import SimpleNamespace
from typing import Any

import torch
from triton.backends.compiler import BaseBackend, GPUTarget
from triton.backends.nvidia.driver import CudaLauncher
from triton.compiler.compiler import CompiledKernel
from triton.knobs import HookChain
from triton.runtime.jit import JITFunction, create_function_from_signature

from halo.kernels.triton_launch import CachedLaunchKernel

STREAM = 4242


class _Backend:
    get_int_specialization = staticmethod(BaseBackend.get_int_specialization)
    get_tensor_specialization = staticmethod(BaseBackend.get_tensor_specialization)
    parse_attr = staticmethod(BaseBackend.parse_attr)
    parse_options = staticmethod(lambda options: SimpleNamespace(**options))


class FakeDriver:
    def __init__(self) -> None:
        self.device = 0

    def get_current_device(self) -> int:
        return self.device

    def get_current_stream(self, device: int) -> int:
        return STREAM + device


class _Launcher(CudaLauncher):
    """The real ``CudaLauncher.__call__`` (its scratch allocation) over a ``launch`` that records its arguments."""

    def __init__(self, calls: list[tuple[Any, ...]], scratch: int) -> None:
        self.num_ctas = 1
        self.global_scratch_size, self.global_scratch_align = scratch, 1
        self.profile_scratch_size, self.profile_scratch_align = 0, 1
        self.launch_cooperative_grid, self.launch_pdl = False, False
        self.launch = lambda *args: self._record(calls, args)

    @staticmethod
    def _record(calls: list[tuple[Any, ...]], args: tuple[Any, ...]) -> None:
        """What the C launcher does around the kernel: the enter hook, then the launch, then the exit hook."""
        metadata, enter_hook, exit_hook = args[10:13]
        if enter_hook is not None:
            enter_hook(metadata)
        calls.append(args)
        if exit_hook is not None:
            exit_hook(metadata)


class _ForeignLauncher:
    """A launcher with no ``launch`` handle, as another backend's would be."""

    def __init__(self, calls: list[tuple[Any, ...]]) -> None:
        self.calls = calls

    def __call__(self, *args: Any) -> None:
        self.calls.append(args)


class Recorder:
    """What ``JITFunction.run`` does on some kernels while this is entered: ``calls`` are the arguments of each C
    launcher call in order, ``compiled`` the kernels it compiled, whose ``function`` names the cache key. ``cached``
    puts each kernel on the cached launch path (True) or the stock one (False) for the duration."""

    def __init__(self, *kernels: JITFunction, cached: bool, scratch: int = 0, foreign: bool = False) -> None:
        self.kernels, self.cached, self.scratch, self.foreign = kernels, cached, scratch, foreign
        self.calls: list[tuple[Any, ...]] = []
        self.compiled: list[CompiledKernel] = []

    def __enter__(self) -> "Recorder":
        target = GPUTarget("cuda", 90, 32)
        self._saved = [
            (
                kernel,
                type(kernel),
                kernel.device_caches,
                getattr(kernel, "_launch_entries", None),
                getattr(kernel, "_launch_binders", None),
            )
            for kernel in self.kernels
        ]
        for kernel in self.kernels:
            binder = create_function_from_signature(kernel.signature, kernel.params, _Backend)
            kernel.device_caches = defaultdict(lambda binder=binder: ({}, {}, target, _Backend, binder))
            kernel._do_compile = lambda *args, kernel=kernel: self._compile(kernel, *args)
            kernel.__class__ = CachedLaunchKernel if self.cached else JITFunction
            kernel._launch_entries, kernel._launch_binders = {}, {}
        return self

    def __exit__(self, *_: object) -> None:
        for kernel, kind, caches, entries, binders in self._saved:
            kernel.__class__, kernel.device_caches = kind, caches
            if entries is not None:
                kernel._launch_entries, kernel._launch_binders = entries, binders
            del kernel._do_compile

    def _compile(self, kernel, key, signature, device, constexprs, options, attrs, warmup) -> CompiledKernel:
        compiled = CompiledKernel.__new__(CompiledKernel)
        compiled.module, compiled.src = object(), None
        compiled.function = f"{kernel.__name__}:{key}"
        compiled.packed_metadata = (getattr(options, "num_warps", 4), 1, 0)
        compiled.name = "recorded"
        compiled._run = _ForeignLauncher(self.calls) if self.foreign else _Launcher(self.calls, self.scratch)
        kernel.device_caches[device][0][key] = compiled
        self.compiled.append(compiled)
        return compiled


def comparable(call: tuple[Any, ...], *, enter: HookChain, leave: HookChain) -> tuple[Any, ...]:
    """A launcher call without its launch metadata and hooks, which are all ``None`` on the cached path and the stock
    ones elsewhere; a tensor argument is its dtype, shape, strides and whether its address is 16 aligned."""
    head, scratch, (metadata, enter_hook, exit_hook), arguments = call[:7], call[7:9], call[10:13], call[13:]
    assert (enter_hook, exit_hook) in ((None, None), (enter, leave))
    assert (metadata is None) == (enter_hook is None)
    return (
        *head,
        *("scratch" if slot is not None else None for slot in scratch),
        call[9],
        *(
            ("tensor", a.dtype, tuple(a.shape), a.stride(), a.data_ptr() % 16 == 0)
            if isinstance(a, torch.Tensor)
            else a
            for a in arguments
        ),
    )
