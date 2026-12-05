"""The exact rotary kernel against upstream's ``apply_rotary_pos_emb``, forward and backward, shared by the CPU probe
(the Triton interpreter runs the kernel itself) and the GPU test (the compiled kernel). Equality is on bits, signs of
zero included; a NaN matches any NaN."""

import math
from collections.abc import Callable

import torch
import transformers.models.gemma4.modeling_gemma4 as gemma4_modeling
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

from halo.kernels.rotary_exact import rotary_exact, unfusable_reason
from halo.models.attention.sdpa_flex_sliding import _matmul_global_attention

# (batch, seq, heads, head dim, tables per batch): both Gemma 4 head dims, odd head counts and a batched table.
SHAPES = (
    (1, 7, 3, 8, False),
    (2, 5, 9, 16, True),
    (2, 6, 2, 32, False),
    (1, 24, 16, 256, False),
    (1, 12, 2, 512, False),
    (3, 4, 5, 128, True),
)
LAYOUTS = ("contiguous", "wide_slice", "transposed")
VALUES = ("normal", "wide_range", "special")
_SPECIAL = (0.0, -0.0, math.inf, -math.inf, math.nan, 3.3e38, -3.3e38, 1.0, -1.0)
# bf16 subnormals: Triton's interpreter widens them wrongly (1e-39 reads back as 4.4e-39), so only the GPU run has them.
_SUBNORMAL = (1e-39, -1e-39, 2.75e-40)


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    both_nan = a.isnan() & b.isnan()
    return bool(((a.view(torch.int16) == b.view(torch.int16)) | both_nan).all())


def _first_difference(expected: torch.Tensor, got: torch.Tensor) -> str:
    differing = (expected.view(torch.int16) != got.view(torch.int16)) & ~(expected.isnan() & got.isnan())
    if not differing.any():
        return "same shape, dtype and values"
    index = tuple(differing.nonzero()[0].tolist())
    return f"at {index} upstream {expected[index].item()!r} against kernel {got[index].item()!r}"


def tables(batch: int, seq: int, head_dim: int, *, per_batch: bool, proportional: bool, device: str):
    """bf16 ``cos`` and ``sin`` as the model's rotary module writes them: fp32 angles, cosine and sine, one cast. A
    proportional layer rotates a quarter of the width and holds the rest at cos 1 and sin 0."""
    angles = head_dim // 8 if proportional else head_dim // 2
    inv_freq = torch.zeros(head_dim // 2)
    inv_freq[:angles] = 1.0 / (1_000_000.0 ** (torch.arange(angles, dtype=torch.float) * 2 / head_dim))
    batches = batch if per_batch else 1
    position = torch.arange(seq, dtype=torch.float)[None].expand(batches, seq) + torch.arange(batches)[:, None] * 3
    freqs = position[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().bfloat16().to(device), emb.sin().bfloat16().to(device)


def _values(
    kind: str, shape: tuple[int, ...], generator: torch.Generator, device: str, *, subnormals: bool = False
) -> torch.Tensor:
    x = torch.randn(shape, generator=generator)
    if kind == "wide_range":
        x = x * torch.exp2(torch.randint(-30, 30, shape, generator=generator).float())
    elif kind == "special":
        flat = x.view(-1)
        picks = torch.randint(0, flat.numel(), (max(1, flat.numel() // 5),), generator=generator)
        pool = torch.tensor(_SPECIAL + (_SUBNORMAL if subnormals else ()))
        flat[picks] = pool[torch.randint(0, len(pool), picks.shape, generator=generator)]
    return x.bfloat16().to(device)


def _layout(kind: str, shape: tuple[int, ...], make: Callable[[tuple[int, ...]], torch.Tensor]) -> torch.Tensor:
    """A tensor of ``shape`` laid out as ``kind``: dense, a slice of a plane twice as wide, or the transpose of a
    heads first plane (how the attention backward hands the gradient back), or, for a gradient only, with the head
    dimension as the fastest one: what a matmul attention hands back for a key, the transpose of ``k^T``'s gradient."""
    batch, seq, heads, head_dim = shape
    if kind == "strided_last":
        return make((batch, heads, head_dim, seq)).permute(0, 3, 1, 2)
    if kind == "wide_slice":
        return make((batch, seq, heads, 2 * head_dim))[..., :head_dim]
    if kind == "transposed":
        return make((batch, heads, seq, head_dim)).transpose(1, 2)
    return make(shape)


def rotary_mismatches(device: str, *, subnormals: bool, seed: int = 0) -> list[str]:
    """Every shape, value kind and layout through the kernel and upstream, forward and the gradient of ``x``."""
    generator = torch.Generator().manual_seed(seed)
    upstream = gemma4_modeling.apply_rotary_pos_emb
    findings = []
    for batch, seq, heads, head_dim, per_batch in SHAPES:
        for proportional in (False, True) if head_dim >= 128 else (False,):
            cos, sin = tables(batch, seq, head_dim, per_batch=per_batch, proportional=proportional, device=device)
            for kind in VALUES:
                for layout in LAYOUTS:
                    shape = (batch, seq, heads, head_dim)
                    x = _layout(layout, shape, lambda s: _values(kind, s, generator, device, subnormals=subnormals))
                    reason = unfusable_reason(x, cos, sin, 2)
                    if reason is not None:
                        findings.append(f"{shape} {kind} {layout}: not fusable ({reason})")
                        continue
                    grad_layouts = (
                        (layout, "strided_last") if (kind, layout) == ("normal", "contiguous") else (layout,)
                    )
                    for grad_layout in grad_layouts:
                        label = f"{shape} proportional={proportional} {kind} x {layout} grad {grad_layout}"
                        grad = _layout(
                            grad_layout, shape, lambda s: _values(kind, s, generator, device, subnormals=subnormals)
                        )
                        x_eager = x.clone().requires_grad_(True)
                        x_fused = x.clone().requires_grad_(True)
                        expected = upstream(x_eager, cos, sin, unsqueeze_dim=2)
                        got = rotary_exact(x_fused, cos, sin)
                        if not _same_bits(expected, got):
                            findings.append(f"{label}: forward differs, {_first_difference(expected, got)}")
                        (expected_grad,) = torch.autograd.grad(expected, x_eager, grad)
                        (got_grad,) = torch.autograd.grad(got, x_fused, grad)
                        if not _same_bits(expected_grad, got_grad):
                            findings.append(f"{label}: backward differs, {_first_difference(expected_grad, got_grad)}")
    return findings


def blindness_findings(device: str) -> list[str]:
    """Findings when the comparison could not tell a wrong result from a right one: a table moved by one bf16 step
    must change the rotated plane."""
    generator = torch.Generator().manual_seed(5)
    x = _values("normal", (1, 6, 4, 32), generator, device)
    cos, sin = tables(1, 6, 32, per_batch=False, proportional=False, device=device)
    nudged = (cos.float() * (1 + 2.0**-6)).bfloat16()
    if _same_bits(rotary_exact(x, cos, sin), rotary_exact(x, nudged, sin)):
        return ["a nudged cos table left the rotated plane unchanged: the comparison is blind"]
    return []


def matmul_global_attention_mismatches(device: str) -> list[str]:
    """The key gradient of the repo's matmul attention for a global layer (``_matmul_global_attention``): it reaches the
    rotary with the head dimension as the fastest one, as the transpose of the ``k^T`` gradient. Output and the two
    input gradients, rotary stock against the kernel."""
    generator = torch.Generator().manual_seed(3)
    upstream = gemma4_modeling.apply_rotary_pos_emb
    findings = []
    for batch, seq, heads, kv_heads, head_dim in ((1, 24, 4, 2, 16), (2, 20, 4, 1, 32)):
        cos, sin = tables(batch, seq, head_dim, per_batch=batch > 1, proportional=True, device=device)
        xq = _values("normal", (batch, seq, heads, head_dim), generator, device).requires_grad_()
        xk = _values("normal", (batch, seq, kv_heads, head_dim), generator, device).requires_grad_()
        value = _values("normal", (batch, seq, kv_heads, head_dim), generator, device).transpose(1, 2)
        weights = _values("normal", (batch, seq, heads * head_dim), generator, device)
        runs = []
        for rope in (lambda x: upstream(x, cos, sin, unsqueeze_dim=2), lambda x: rotary_exact(x, cos, sin)):
            query, key = rope(xq).transpose(1, 2), rope(xk).transpose(1, 2)
            out = _matmul_global_attention(query, key, value, None, 1.0, True).reshape(batch, seq, -1)
            grads = torch.autograd.grad((out.float() * weights.float()).sum(), (xq, xk))
            runs.append((out.detach(), *grads))
        for name, expected, got in zip(("output", "query gradient", "key gradient"), *runs, strict=True):
            if not _same_bits(expected, got):
                findings.append(f"matmul global attention {(batch, seq, heads, kv_heads, head_dim)}: {name} differs")
    return findings


def attention_config(attn_implementation: str = "sdpa") -> Gemma4TextConfig:
    """A tiny Gemma 4 text model with one sliding and one proportional full attention layer."""
    fields = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attention_k_eq_v": True,
        "hidden_size": 64,
        "hidden_size_per_layer_input": 16,
        "intermediate_size": 64,
        "layer_types": ["sliding_attention", "full_attention"],
        "max_position_embeddings": 128,
        "moe_intermediate_size": 16,
        "num_attention_heads": 4,
        "num_experts": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "num_kv_shared_layers": 0,
        "per_layer_config": {"0": {"head_dim": 32}, "1": {"head_dim": 64, "num_key_value_heads": 1}},
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
        "sliding_window": 16,
        "top_k_experts": 2,
        "vocab_size": 128,
        "vocab_size_per_layer_input": 128,
        "enable_moe_block": True,
        "head_dim": 32,
    }
    config = Gemma4TextConfig(**fields)
    config._attn_implementation = attn_implementation
    return config


def attention_mismatches(device: str, fused: Callable[[bool], None], attn_implementation: str = "sdpa") -> list[str]:
    """``Gemma4TextAttention`` of both layer types, forward and every parameter and input gradient, with the dispatcher
    off and on. ``fused(flag)`` sets the switch. ``eager`` attention is the matmul one, whose key gradient arrives with
    the head dimension as the fastest one."""
    config = attention_config(attn_implementation)
    rotary = gemma4_modeling.Gemma4TextRotaryEmbedding(config)
    findings = []
    for layer_index, layer_type in enumerate(config.layer_types):
        torch.manual_seed(layer_index)
        layer = gemma4_modeling.Gemma4TextAttention(config, layer_index).bfloat16().to(device)
        hidden = torch.randn(2, 9, config.hidden_size).bfloat16().to(device)
        positions = torch.arange(9)[None].expand(2, 9).to(device)
        cos, sin = rotary(hidden, positions, layer_type)
        runs = []
        for flag in (False, True):
            fused(flag)
            x = hidden.clone().requires_grad_(True)
            layer.zero_grad(set_to_none=True)
            out, _ = layer(x, (cos, sin), None, {})
            out.float().pow(2).sum().backward()
            runs.append((out.detach(), x.grad, {n: p.grad.clone() for n, p in layer.named_parameters()}))
        fused(False)
        (out_off, dx_off, grads_off), (out_on, dx_on, grads_on) = runs
        if not _same_bits(out_off, out_on):
            findings.append(f"{layer_type} on {attn_implementation}: attention output differs")
        if not _same_bits(dx_off, dx_on):
            findings.append(f"{layer_type} on {attn_implementation}: input gradient differs")
        findings += [
            f"{layer_type}: {n} gradient differs" for n in grads_off if not _same_bits(grads_off[n], grads_on[n])
        ]
    return findings
