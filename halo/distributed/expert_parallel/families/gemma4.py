"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels.deferred_wgrad import deferral_refusal, deferred_grouped_mm, deferred_wgrad_enabled, note_fused
from halo.models.moe.family_specs import GEMMA4


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    # True while the kernel warm-up runs: its ``autograd.grad`` asks for the weight gradient and must get it.
    _deferred_wgrad_paused = False

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """The fused backward warms the weight gradient kernels, so the warm-up never defers."""
        self._deferred_wgrad_paused = True
        try:
            super()._warm_expert_gemm(device, dtype, hidden)
        finally:
            self._deferred_wgrad_paused = False

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """Behind ``HALO_GEMMA_DEFERRED_WGRAD`` the weight gradient of the bf16 expert GEMM runs on a side stream under
        the dispatch backward's combine (``halo/kernels/deferred_wgrad.py``); every other case is the fused backward."""
        if not deferred_wgrad_enabled():
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        param = getattr(self, weight_attr)
        lowp = self._lowp is not None and self._lowp.enabled
        reason = deferral_refusal(param, x, out_dtype, lowp=lowp, paused=self._deferred_wgrad_paused)
        if reason is None and self.ep_config.experts_fsdp_managed:
            reason = "FSDP2 manages the experts"
        if reason is not None:
            if reason not in ("kernel warm-up", "no grad"):
                note_fused(reason)
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        return deferred_grouped_mm(x, param, offs=offs)

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )
