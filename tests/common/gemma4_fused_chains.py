"""fp64 references of Gemma 4's norm and add chains, and what a comparison against them reports.

The reference is upstream's own arithmetic: a chain is replayed here with the ``Gemma4RMSNorm`` modules the layer
carries, in the plane's dtype, and again in fp64 with no intermediate rounding as the truth both are measured against.
A candidate holds when it is as close to the fp64 form as the eager chain is, within ``STOCK_ERROR_RATIO``, and inside
``FLOORS`` for the dtype.
"""

import math
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from unittest import mock

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers import Gemma4TextConfig

from halo.kernels import rms_norm_add
from halo.kernels.rms_norm_add import norm_add, norm_dual_add, router_split
from halo.models.families import gemma4
from halo.models.families.gemma4 import apply_gemma4_patches, router_from_normed

# A candidate's error against fp64 holds under this, and under ``STOCK_ERROR_RATIO`` times what the eager chain loses.
FLOORS = {torch.float32: 2e-6, torch.bfloat16: 2e-3, torch.float16: 5e-4}
STOCK_ERROR_RATIO = 1.5
# What a deliberately wrong chain (a dropped weight, a dropped residual) must miss the same bound by.
CONTROL_MARGIN = 10.0
# Rows and widths: two rows of an off-tile width, and one row of a width one past a power of two.
SHAPES = ((2, 300), (3, 129))


@contextmanager
def recorded_grids(kernels: Sequence) -> Iterator[list[tuple]]:
    """Collects the launch grid of every launch of ``kernels`` while active, so a test reads the parallelism a kernel
    was entered with rather than the one its body assumes."""
    grids: list[tuple] = []
    with ExitStack() as stack:
        for kernel in kernels:
            stack.enter_context(mock.patch.object(kernel, "run", _recording_run(kernel, grids)))
        yield grids


def _recording_run(kernel, grids: list[tuple]):
    run = kernel.run

    def record(*args, grid, warmup, **kwargs):
        grids.append(tuple(grid))
        return run(*args, grid=grid, warmup=warmup, **kwargs)

    return record


def launch_grid_findings(rows: int, hidden: int = 32, eps: float = 1e-6) -> str:
    """Every chain entered once per row, forward and backward. The Inkling block residual's first version ran a single
    program over every position and measured seven times the stock time."""
    kernels = (
        rms_norm_add._single_fwd_kernel,
        rms_norm_add._single_bwd_kernel,
        rms_norm_add._dual_fwd_kernel,
        rms_norm_add._dual_bwd_kernel,
        rms_norm_add._router_split_fwd_kernel,
        rms_norm_add._router_split_bwd_kernel,
    )
    expected = [(rows,), (rows,)]
    findings = []
    for name, chain in _CHAINS.items():
        with recorded_grids(kernels) as grids:
            out = chain(_leaves(rows, hidden), hidden, eps)
            out.sum().backward()
        if grids != expected:
            findings.append(f"{name}: launched {grids}, not {expected}")
    return "|".join(findings)


def _leaves(rows: int, hidden: int) -> dict[str, torch.Tensor]:
    """The planes and weights one chain takes, as leaves, one generator so every chain starts from the same values."""
    generator = torch.Generator().manual_seed(0)
    leaves = {name: torch.randn(rows, hidden, generator=generator) for name in ("residual", "branch", "second")}
    leaves |= {name: torch.randn(hidden, generator=generator) for name in ("weight", "pre_weight")}
    return {name: tensor.requires_grad_(True) for name, tensor in leaves.items()} | {"scale": torch.tensor([0.5])}


def _single(leaves: dict[str, torch.Tensor], hidden: int, eps: float) -> torch.Tensor:
    return norm_add(leaves["residual"], leaves["branch"], leaves["weight"], eps, leaves["scale"])


def _dual(leaves: dict[str, torch.Tensor], hidden: int, eps: float) -> torch.Tensor:
    weight = leaves["weight"]
    return norm_dual_add(
        leaves["residual"], leaves["branch"], leaves["second"], weight, weight, weight, eps, leaves["scale"]
    )


def _router(leaves: dict[str, torch.Tensor], hidden: int, eps: float) -> torch.Tensor:
    router, pre = router_split(leaves["residual"], leaves["weight"], leaves["pre_weight"], hidden**-0.5, eps)
    return router + pre


_CHAINS = {"single chain": _single, "dual chain": _dual, "router split": _router}


def seeded(rows: int, hidden: int, dtype: torch.dtype, seed: int = 0) -> list[torch.Tensor]:
    """``[residual, first, second]`` planes and the three norm weights, one generator so every fixture matches."""
    generator = torch.Generator().manual_seed(seed)
    planes = [torch.randn(rows, hidden, generator=generator) for _ in range(3)]
    planes[0][0, 0] = 0.0  # a row of zeros, as an all-padding position's hidden states
    weights = [torch.randn(hidden, generator=generator) for _ in range(3)]
    return [plane.to(dtype) for plane in planes] + [weight.to(dtype) for weight in weights]


def norms(hidden: int, eps: float, weights: list[torch.Tensor]) -> list[torch.nn.Module]:
    """Upstream's ``Gemma4RMSNorm`` per weight, which is the module a fused chain replaces."""
    modules = []
    for weight in weights:
        module = gemma4_modeling.Gemma4RMSNorm(hidden, eps=eps)
        with torch.no_grad():
            module.weight.copy_(weight)
        modules.append(module)
    return modules


def norm_with(hidden: int, eps: float, weight: torch.Tensor) -> torch.nn.Module:
    """Upstream's ``Gemma4RMSNorm`` carrying a parameter of its own, seeded from ``weight``, so its gradient is the
    one the comparison reads."""
    module = gemma4_modeling.Gemma4RMSNorm(hidden, eps=eps)
    module.weight = torch.nn.Parameter(weight.detach().clone())
    return module


def single_chain(residual, branch, norm, scale=None) -> torch.Tensor:
    """``hidden = post_attention_layernorm(attn); hidden = residual + hidden`` and then the layer scalar."""
    out = residual + norm(branch)
    return out if scale is None else out * scale


def dual_chain(residual, first, second, norm1, norm2, norm3, scale=None) -> torch.Tensor:
    """The five lines the decoder layer closes on, in upstream's order and dtypes."""
    summed = norm1(first) + norm2(second)
    out = residual + norm3(summed)
    return out if scale is None else out * scale


def fp64_inputs(*tensors: torch.Tensor) -> list[torch.Tensor]:
    """The same values in fp64, as leaves the reference's gradients are taken against."""
    return [tensor.detach().double().requires_grad_(True) for tensor in tensors]


def _rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.pow(x.pow(2).mean(-1, keepdim=True) + eps, -0.5) * weight


def single_chain_fp64(residual: torch.Tensor, branch, weight, eps, scale=None) -> torch.Tensor:
    out = residual + _rms(branch, weight, eps)
    return out if scale is None else out * scale


def dual_chain_fp64(residual, first, second, weights, eps, scale=None) -> torch.Tensor:
    weight1, weight2, weight3 = weights
    summed = _rms(first, weight1, eps) + _rms(second, weight2, eps)
    out = residual + _rms(summed, weight3, eps)
    return out if scale is None else out * scale


def router_split_fp64(flat, scale, pre_weight, root_size, eps) -> tuple[torch.Tensor, torch.Tensor]:
    as_float = flat.double()
    normalised = as_float * torch.pow(as_float.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    return normalised * scale.double() * root_size, normalised * pre_weight.double()


def relative(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """``||actual - reference|| / ||reference||`` with the reference in fp64, and no error where both are empty: an
    expert no token routed to takes no gradient upstream either."""
    reference = reference.double()
    difference = (actual.double() - reference).norm().item()
    norm = reference.norm().item()
    if not (math.isfinite(difference) and math.isfinite(norm)):
        return float("inf")
    if norm == 0.0:
        return 0.0 if difference == 0.0 else float("inf")
    return difference / norm


def _verdict(name: str, candidate: torch.Tensor, stock: torch.Tensor, reference: torch.Tensor, dtype) -> str | None:
    """A finding when ``candidate`` sits further from fp64 than ``FLOORS`` allows or than ``stock`` does."""
    error, stock_error = relative(candidate, reference), relative(stock, reference)
    allowed = max(FLOORS[dtype], STOCK_ERROR_RATIO * stock_error)
    if error > allowed:
        return f"{name}: {error:.3e} from fp64, over the {allowed:.3e} allowed ({stock_error:.3e} stock)"
    return None


def _failures(findings: list[str | None]) -> str:
    return "|".join(finding for finding in findings if finding)


def single_chain_findings(rows: int, hidden: int, dtype: torch.dtype, eps: float = 1e-6) -> str:
    """``norm_add`` against upstream's module chain and fp64: output, both input gradients and the weight gradient."""
    residual, branch, _, weight, _, _ = seeded(rows, hidden, dtype)
    scale = torch.tensor([0.5], dtype=dtype)
    for_fused = [t.detach().clone().requires_grad_(True) for t in (residual, branch)]
    fused_weight = weight.detach().clone().requires_grad_(True)
    fused = norm_add(for_fused[0], for_fused[1], fused_weight, eps, scale)

    for_stock = [t.detach().clone().requires_grad_(True) for t in (residual, branch)]
    stock_norm = norm_with(hidden, eps, weight)
    stock = single_chain(for_stock[0], for_stock[1], stock_norm, scale)

    cotangent = torch.randn(fused.shape, generator=torch.Generator().manual_seed(7)).to(dtype)
    fused.backward(cotangent)
    stock.backward(cotangent)
    reference_residual, reference_branch, reference_weight_tensor = fp64_inputs(residual, branch, weight)
    reference_scale = scale.double()
    reference = single_chain_fp64(reference_residual, reference_branch, reference_weight_tensor, eps, reference_scale)
    reference_dx = torch.autograd.grad(
        reference, (reference_residual, reference_branch), cotangent.double(), retain_graph=True
    )
    reference_weight = torch.autograd.grad(reference, reference_weight_tensor, cotangent.double())[0]

    return _failures(
        [
            _verdict("single output", fused, stock, reference, dtype),
            _verdict("single d residual", for_fused[0].grad, for_stock[0].grad, reference_dx[0], dtype),
            _verdict("single d branch", for_fused[1].grad, for_stock[1].grad, reference_dx[1], dtype),
            _verdict("single d weight", fused_weight.grad, stock_norm.weight.grad, reference_weight, dtype),
            # The control: a chain that dropped its residual must miss the same bound by a margin.
            _control("single", fused, reference, reference - reference_residual, dtype),
        ]
    )


def _control(name: str, fused: torch.Tensor, reference: torch.Tensor, wrong: torch.Tensor, dtype) -> str | None:
    """A finding unless dropping a term of the chain lands outside the bound the fused one holds."""
    if relative(fused, reference) * CONTROL_MARGIN < relative(wrong, reference):
        return None
    return f"{name} control: a chain missing a term is inside the {CONTROL_MARGIN}x margin"


def dual_chain_findings(rows: int, hidden: int, dtype: torch.dtype, eps: float = 1e-6) -> str:
    """``norm_dual_add`` against upstream's three modules and fp64: output, three input gradients, three weights."""
    residual, first, second, weight1, weight2, weight3 = seeded(rows, hidden, dtype)
    scale = torch.tensor([0.5], dtype=dtype)
    weights = [weight1, weight2, weight3]

    fused_inputs = [t.detach().clone().requires_grad_(True) for t in (residual, first, second)]
    fused_weights = [w.detach().clone().requires_grad_(True) for w in weights]
    fused = norm_dual_add(fused_inputs[0], fused_inputs[1], fused_inputs[2], *fused_weights, eps, scale)

    stock_inputs = [t.detach().clone().requires_grad_(True) for t in (residual, first, second)]
    stock_norms = [norm_with(hidden, eps, w) for w in weights]
    stock = dual_chain(stock_inputs[0], stock_inputs[1], stock_inputs[2], *stock_norms, scale)

    cotangent = torch.randn(fused.shape, generator=torch.Generator().manual_seed(7)).to(dtype)
    fused.backward(cotangent)
    stock.backward(cotangent)

    reference_inputs = fp64_inputs(residual, first, second)
    reference_weights = fp64_inputs(*weights)
    reference = dual_chain_fp64(*reference_inputs, reference_weights, eps, scale.double())
    reference_dx = torch.autograd.grad(reference, reference_inputs, cotangent.double(), retain_graph=True)
    reference_dw = torch.autograd.grad(reference, reference_weights, cotangent.double())

    findings = [
        _verdict("dual output", fused, stock, reference, dtype),
        _verdict("dual d residual", fused_inputs[0].grad, stock_inputs[0].grad, reference_dx[0], dtype),
        _verdict("dual d first", fused_inputs[1].grad, stock_inputs[1].grad, reference_dx[1], dtype),
        _verdict("dual d second", fused_inputs[2].grad, stock_inputs[2].grad, reference_dx[2], dtype),
        _control("dual", fused, reference, reference - reference_inputs[0], dtype),
    ]
    for index in range(3):
        findings.append(
            _verdict(
                f"dual d weight {index + 1}",
                fused_weights[index].grad,
                stock_norms[index].weight.grad,
                reference_dw[index],
                dtype,
            )
        )
    return _failures(findings)


def router_split_findings(rows: int, hidden: int, dtype: torch.dtype, experts: int = 8, top_k: int = 2) -> str:
    """The router's norm and its two scale folds sharing one mean square with the second pre-feedforward norm,
    against ``Gemma4TextRouter`` itself and fp64, forward and backward."""
    eps = 1e-6
    config = Gemma4TextConfig(hidden_size=hidden, num_experts=experts, top_k_experts=top_k, rms_norm_eps=eps)
    generator = torch.Generator().manual_seed(3)
    router = gemma4_modeling.Gemma4TextRouter(config)
    with torch.no_grad():
        router.scale.copy_(torch.randn(hidden, generator=generator))
        router.per_expert_scale.copy_(torch.randn(experts, generator=generator) + 2.0)
        router.proj.weight.copy_(torch.randn(experts, hidden, generator=generator) * 0.1)
    router = router.to(dtype)
    flat = torch.randn(rows, hidden, generator=generator).to(dtype)
    pre_norm = norms(hidden, eps, [torch.randn(hidden, generator=generator).to(dtype)])[0]
    cotangent = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(11)).to(dtype)

    shaped = flat.detach().clone().requires_grad_(True)
    fused_scale = router.scale.detach().clone().requires_grad_(True)
    fused_pre = pre_norm.weight.detach().clone().requires_grad_(True)
    router_input, pre = router_split(shaped, fused_scale, fused_pre, router.scalar_root_size, eps)
    _, weights, indices = router_from_normed(router, router_input)
    ((router_input * cotangent).sum() + (pre * cotangent).sum()).backward()
    fused_grads = (shaped.grad, fused_scale.grad, fused_pre.grad)

    eager = flat.detach().clone().requires_grad_(True)
    eager_scale = router.scale.detach().clone().requires_grad_(True)
    eager_pre_norm = norm_with(hidden, eps, pre_norm.weight)
    eager_input = router.norm(eager) * eager_scale * router.scalar_root_size
    eager_pre_out = eager_pre_norm(eager)
    ((eager_input * cotangent).sum() + (eager_pre_out * cotangent).sum()).backward()
    eager_grads = (eager.grad, eager_scale.grad, eager_pre_norm.weight.grad)
    with torch.no_grad():
        _, stock_weights, stock_indices = router(flat)

    reference_input, reference_pre = router_split_fp64(
        flat, router.scale, pre_norm.weight, router.scalar_root_size, eps
    )
    reference_weights = _top_k_fp64(router, reference_input, indices)
    reference_flat, reference_scale_leaf, reference_pre_leaf = fp64_inputs(flat, router.scale, pre_norm.weight)
    reference_scale_input, reference_pre_out = router_split_fp64(
        reference_flat, reference_scale_leaf, reference_pre_leaf, router.scalar_root_size, eps
    )
    reference_input_grad, reference_scale_grad, reference_pre_grad = torch.autograd.grad(
        (reference_scale_input * cotangent.double()).sum() + (reference_pre_out * cotangent.double()).sum(),
        (reference_flat, reference_scale_leaf, reference_pre_leaf),
    )

    findings: list[str | None] = []
    if not torch.equal(indices, stock_indices):
        findings.append(f"router indices: {int((indices != stock_indices).sum())} of {indices.numel()} differ")
    findings += [
        _verdict("router input", router_input, eager_input, reference_input, dtype),
        _verdict("pre-feedforward output", pre, eager_pre_out, reference_pre, dtype),
        _verdict("router top-k weights", weights, stock_weights, reference_weights, dtype),
        _verdict("d router input", fused_grads[0], eager_grads[0], reference_input_grad, dtype),
        _verdict("d router scale", fused_grads[1], eager_grads[1], reference_scale_grad, dtype),
        _verdict("d pre-feedforward weight", fused_grads[2], eager_grads[2], reference_pre_grad, dtype),
    ]
    return _failures(findings)


def _top_k_fp64(router, reference_input: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """The router's top-k weights in fp64, gathered at the indices the fused path chose, so the comparison holds only
    if those indices are the ones the fp64 scores would pick."""
    scores = torch.nn.functional.linear(reference_input, router.proj.weight.double())
    selected = torch.topk(scores.softmax(-1), indices.shape[-1], dim=-1)
    if not torch.equal(selected.indices, indices):
        raise AssertionError("the fp64 router picks different experts, so the fixtures are not comparable")
    weights = selected.values
    return weights / weights.sum(-1, keepdim=True) * router.per_expert_scale.double()[indices]


# A one layer decoder small enough to run its whole chain on the CPU: two heads of width sixteen and four experts.
_TINY = {
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 16,
    "num_experts": 4,
    "top_k_experts": 2,
    "moe_intermediate_size": 16,
}
# What the fused layer may sit from upstream's own forward: the mean square takes ``tl.rsqrt`` where upstream takes
# ``torch.pow(mean_squared, -0.5)``, a last bit of fp32 per chain.
LAYER_TOLERANCE = 1e-5


class _StubAttention(torch.nn.Module):
    """The layer's attention, replaced: a differentiable pass through so the chain around it carries the comparison."""

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, None]:
        return hidden_states * 0.5, None


def tiny_layer(moe: bool = True, ple: int = 0, **overrides) -> torch.nn.Module:
    """A one layer Gemma 4 text decoder on the CPU, patched and with its attention replaced."""
    apply_gemma4_patches()
    config = Gemma4TextConfig(**(_TINY | {"enable_moe_block": moe, "hidden_size_per_layer_input": ple} | overrides))
    torch.manual_seed(0)
    layer = gemma4_modeling.Gemma4TextDecoderLayer(config, 0)
    with torch.no_grad():
        # Upstream leaves the expert weights uninitialized, a checkpoint's job: a fixture that kept them would route
        # tokens to an expert built of whatever the allocator handed over, zeros or a NaN.
        generator = torch.Generator().manual_seed(1)
        for weight in (layer.experts.gate_up_proj, layer.experts.down_proj) if moe else ():
            weight.copy_(torch.randn(weight.shape, generator=generator) * 0.1)
    layer.self_attn = _StubAttention()
    return layer


def upstream_layer_forward():
    """Upstream's own decoder forward. The patched class forward is four functions: the checkpoint wrapper transformers
    puts on a layer, the cache name wrapper, the fused forward, and transformers' forward at the bottom of that chain.
    The marks and the copied ``__module__`` belong to all of them, so the bottom is found by where its code is."""
    forward = gemma4_modeling.Gemma4TextDecoderLayer.forward
    for _ in range(8):
        if forward.__code__.co_filename.endswith("gemma4/modeling_gemma4.py"):
            return forward
        forward = forward.__wrapped__
    raise RuntimeError("the patched decoder forward does not reach transformers' own")


def layer_control_findings(moe: bool = True, ple: int = 0) -> str:
    """A layer whose post-attention chain drops the residual it adds must be reported as off upstream's arithmetic.
    Findings otherwise: a comparison that cannot fail holds nothing."""
    caught = [finding for finding in layer_forward_findings(moe, ple, broken="residual").split("|") if finding]
    return "" if caught else "a dropped residual went unnoticed"


def _without_residual(norm):
    def dropped(residual: torch.Tensor, *args, **kwargs):
        return norm(residual * 0, *args, **kwargs)

    return dropped


def layer_forward_findings(
    moe: bool, ple: int, dtype: torch.dtype = torch.float32, rows: int = 2, positions: int = 5, broken: str = ""
) -> str:
    """The patched layer against upstream's forward: output, the gradient into the layer and every parameter's
    gradient, forward and backward, with the kernels running under the interpreter."""
    layer = tiny_layer(moe=moe, ple=ple).to(dtype)
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(rows, positions, layer.hidden_size, generator=generator).to(dtype)
    per_layer_input = torch.randn(rows, positions, ple, generator=generator).to(dtype) if ple else None
    cotangent = torch.randn(hidden.shape, generator=generator).to(dtype)
    upstream = upstream_layer_forward()
    ran = {}
    patches = [mock.patch.object(gemma4, "is_fused_chain_fusable", lambda *_: True)]
    if broken == "residual":
        patches += [
            mock.patch.object(gemma4, "norm_add", _without_residual(gemma4.norm_add)),
            mock.patch.object(gemma4, "norm_dual_add", _without_residual(gemma4.norm_dual_add)),
        ]
    with ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        for name, run in (("stock", upstream), ("fused", type(layer).forward)):
            layer.zero_grad(set_to_none=True)
            state = hidden.detach().clone().requires_grad_(True)
            out = run(layer, state, per_layer_input)
            out.mul(cotangent).sum().backward()
            ran[name] = (
                out.detach(),
                state.grad,
                {n: p.grad.clone() for n, p in layer.named_parameters() if p.grad is not None},
            )
    stock_output, stock_hidden, stock_parameters = ran["stock"]
    fused_output, fused_hidden, fused_parameters = ran["fused"]
    findings = []
    for name, fused, stock in (
        ("output", fused_output, stock_output),
        ("d hidden states", fused_hidden, stock_hidden),
    ):
        if relative(fused, stock) > LAYER_TOLERANCE:
            findings.append(f"{name}: {relative(fused, stock):.3e} from upstream")
    missing = sorted(set(stock_parameters) - set(fused_parameters))
    if missing:
        findings.append(f"no gradient on {', '.join(missing)}")
    for name, stock in stock_parameters.items():
        fused = fused_parameters.get(name)
        if fused is not None and relative(fused, stock) > LAYER_TOLERANCE:
            findings.append(f"d {name}: {relative(fused, stock):.3e} from upstream")
    return "|".join(findings)
