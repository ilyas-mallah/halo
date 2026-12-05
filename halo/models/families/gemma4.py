"""What a Gemma 4 load installs: the rotary dispatcher of ``gemma4_attention``, which reads ``HALO_GEMMA4_FUSED_QKV``
per call. With the knob off no patch changes behavior, so the decoder layer, its parameters and the kernel warm-ups are
transformers' own.
"""

from __future__ import annotations

from halo.models.families.gemma4_attention import apply_gemma4_attention_patches


def apply_gemma4_family_patches() -> None:
    """Idempotent through the rotary patch's own guard. With ``HALO_GEMMA4_FUSED_QKV`` off the dispatcher is installed
    but falls back to upstream's function on every call, and the kernel warm-up registers only with the switch on at
    load, so a load without it leaves the warm-up registry as it was."""
    apply_gemma4_attention_patches()
