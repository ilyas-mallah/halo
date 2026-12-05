#!/usr/bin/env python
"""Lightning's Mamba block with its pointwise ops fused (FLA inputs, epilogue) against the unfused forward upstream
runs under the same patches, both measured against the unfused block in fp32: output and the gradient of the input
and of every parameter, at the release's width, on one and two rows."""

import contextlib
import math

import torch
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels.fla_launch import apply_fla_launch_options
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.nemotron_eager_mixer import eager_mixer
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err
from tests.common.rank_log import log

_SEED = 1234
_AS_GOOD = 1.25
_BAR = 2e-2  # a rounding apart: the kernels sum in another order and round once where eager rounds twice
_TOKENS = (1024, 3000)


def _block(device, dtype):
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**nemotron_h_lightning_config())
    config._attn_implementation = "sdpa"
    index = next(i for i, kind in enumerate(config.layers_block_type) if kind == "linear_attention")
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=index)
    with torch.no_grad():
        # Stock init leaves the mixer's output below bf16 rounding of its input.
        block.mixer.in_proj.weight.mul_(20.0)
        block.mixer.norm.weight.mul_(1 + 0.1 * torch.randn_like(block.mixer.norm.weight))
        block.mixer.D.copy_(1 + 0.1 * torch.randn_like(block.mixer.D))
    return block.to(device=device, dtype=dtype).train()


def _evaluate(block, hidden, weights, fused):
    block.zero_grad(set_to_none=True)
    leaf = hidden.detach().clone().requires_grad_()
    with contextlib.nullcontext() if fused else eager_mixer():
        out = block(leaf)
    (out.double() * weights).sum().backward()
    grads = {name: p.grad.double().clone() for name, p in block.named_parameters() if p.grad is not None}
    grads["input"] = leaf.grad.double()
    return out.detach().double(), grads


def _errors(got, reference):
    errors = {"output": fro_rel_err(got[0], reference[0])}
    for name, grad in got[1].items():
        errors[name] = fro_rel_err(grad, reference[1][name]) if reference[1][name].norm() > 0 else float("nan")
    return errors


def _check(device, tokens, batch):
    fp32 = _block(device, torch.float32)
    bf16 = _block(device, torch.bfloat16)
    bf16.load_state_dict(fp32.state_dict())
    generator = torch.Generator(device=device).manual_seed(_SEED + 1)
    hidden = torch.randn(batch, tokens, fp32.mixer.hidden_size, generator=generator, device=device)
    weights = torch.randn(
        batch, tokens, fp32.mixer.hidden_size, generator=generator, device=device, dtype=torch.float64
    )
    reference = _evaluate(fp32, hidden, weights, fused=False)
    eager = _evaluate(bf16, hidden.bfloat16(), weights, fused=False)
    fused = _evaluate(bf16, hidden.bfloat16(), weights, fused=True)
    against_eager = _errors(fused, eager)
    log(f"  {batch}x{tokens} fused against eager bf16: " + ", ".join(f"{n} {e:.1e}" for n, e in against_eager.items()))
    for name, error in against_eager.items():
        assert math.isfinite(error), f"{name} is not finite"
        assert error <= _BAR, f"{name} {error:.2e} over {_BAR}"
    # Against fp32, where the bf16 gradients of the step-size parameters are noise, only the activations are held.
    fused_error, eager_error = _errors(fused, reference), _errors(eager, reference)
    for name in ("output", "input"):
        log(f"  {name} against fp32: fused {fused_error[name]:.2e}, eager {eager_error[name]:.2e}")
        assert fused_error[name] <= _AS_GOOD * eager_error[name] + 1e-4, f"{name} worse than the eager block"


def _check_packed(device):
    """A document inside a packed row against the same document alone, through the fused block."""
    lengths = (700, 333, 1, 64, 1000, 17, 1, 8, 128, 128, 128, 128, 3, 505)
    block = _block(device, torch.bfloat16)
    generator = torch.Generator(device=device).manual_seed(_SEED + 2)
    hidden = torch.randn(1, sum(lengths), block.mixer.hidden_size, generator=generator, device=device).bfloat16()
    seq_idx = torch.cat([torch.full((n,), i, device=device) for i, n in enumerate(lengths)]).int()[None]
    with torch.no_grad():
        packed = block(hidden, seq_idx=seq_idx).double()
        whole = block(hidden).double()
        edges = [0, *torch.tensor(lengths).cumsum(0).tolist()]
        alone = torch.cat([block(hidden[:, a:b]).double() for a, b in zip(edges[:-1], edges[1:], strict=True)], dim=1)
    apart, crossed = fro_rel_err(packed, alone), fro_rel_err(whole, alone)
    log(f"  packed against each document alone {apart:.1e}, the row without seq_idx {crossed:.1e}")
    assert apart <= 1e-2, f"a document moved by {apart:.2e} inside its row"
    assert crossed >= 5 * apart, "the whole row moved no more, so the row tests nothing"


@gpu_test_main(exact_world_size=1, prefix="mamba_fused_block")
def run(ctx):
    apply_nemotron_h_patches()
    apply_fla_launch_options()  # as model loading does, before the first FLA launch (finalization.py)
    checks: dict[str, bool] = {}
    for tokens in _TOKENS:
        for batch in (1, 2):
            record_check(
                checks, f"matches_unfused[{batch}x{tokens}]", lambda t=tokens, b=batch: _check(ctx.device, t, b)
            )
    record_check(checks, "packed_documents_equal_themselves_alone", lambda: _check_packed(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
