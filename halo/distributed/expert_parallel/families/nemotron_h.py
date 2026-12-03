"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ReLUSquaredActivation

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.gateless_expert_ffn import HOPPER_TILES, gateless_expert_ffn
from halo.kernels.nemotron_gate_weights import nemotron_gate_weights, warm_nemotron_gate_weights
from halo.kernels.relu_squared import FusedReLUSquared
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True
    _gate_weights_warmed = False
    _fused_act_fn = None
    # Rows per local expert from which the Triton FFN beats torch's GEMMs around the fused relu2 on an H100.
    # The gate is the rank's mean over its local experts (its sorted row count over experts_per_rank), so a
    # skewed rank can take the Triton path below the balanced cutoff: a speed cost only, as the kernel handles
    # skewed and empty groups exactly. A per-expert minimum would read the device group ends back per call.
    FUSED_FFN_MIN_ROWS = 6144

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        # The container's own activation stays on the layer, as the checkpoint declared it: the fused relu2
        # is a compute path for exactly that activation, not a replacement. The stock kernels arm (the memory
        # story) leaves both activations on the container's eager operators.
        if not env_flag("HALO_NEMOTRON_STOCK_KERNELS"):
            self._fused_act_fn = FusedReLUSquared() if type(self.act_fn) is ReLUSquaredActivation else None
            shared = getattr(self, self._shared_expert_attr)
            if type(getattr(shared, "act_fn", None)) is ReLUSquaredActivation:
                shared.act_fn = FusedReLUSquared(warm_backward=True)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        rows = self._expert_container_rows(weights_already_sharded)
        up = experts.up_proj.data[rows]  # [E, M, L]
        down = experts.down_proj.data[rows]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """The container's own activation, autocast off: its relu2 squares, which autocast returns in fp32, and
        ``grouped_mm`` casts nothing back. Where that activation is exactly the stock relu2 on CUDA, the fused
        kernel computes it without replacing the object the checkpoint declared."""
        if tokens.is_cuda and type(self.act_fn) is ReLUSquaredActivation and self._fused_act_fn is not None:
            return self._fused_act_fn(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _grouped_expert_ffn(
        self, sorted_tokens: torch.Tensor, offs: torch.Tensor, sorted_expert_ids: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """relu2 in the GEMM epilogues (:mod:`halo.kernels.gateless_expert_ffn`) for plain bf16 weights on SM90 at the
        sizes where it wins; the host-side row count decides, so nothing is read back."""
        up, down = self.up_proj, self.down_proj
        if (
            sorted_tokens.is_cuda
            and not env_flag("HALO_NEMOTRON_STOCK_KERNELS")
            and sorted_tokens.shape[0] >= self.FUSED_FFN_MIN_ROWS * self.experts_per_rank
            and type(self.act_fn) is ReLUSquaredActivation
            and sorted_tokens.shape[1] % HOPPER_TILES.up.block_k == 0
            and up.shape[2] % 8 == 0
            and up.is_contiguous()
            and down.is_contiguous()
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and self._lowp is None
            and sorted_tokens.dtype == up.dtype == down.dtype == out_dtype == torch.bfloat16
            and torch.cuda.get_device_capability(sorted_tokens.device)[0] == 9
        ):
            return gateless_expert_ffn(sorted_tokens, up, down, offs, HOPPER_TILES)
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, out_dtype)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), self.gate.weight.float())

    def _group_limited_topk_weights(self, gate_scores: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
        """The fused gather, renormalization and scaling on fp32 CUDA scores. Its kernel returns the gradient to the
        scores it read, so the router trains through these weights as it does on the shared body."""
        if (
            env_flag("HALO_NEMOTRON_STOCK_KERNELS")
            or not gate_scores.is_cuda
            or gate_scores.dtype != torch.float32
            or not gate_scores.numel()
        ):
            return super()._group_limited_topk_weights(gate_scores, topk_indices)

        scale, epsilon, normalize = self.routed_scaling_factor, self._TOPK_WEIGHT_NORM_EPS, self.norm_topk_prob
        if not self._gate_weights_warmed:
            warm_nemotron_gate_weights(gate_scores, self.top_k, scale, epsilon, normalize)
            self._gate_weights_warmed = True
        return nemotron_gate_weights(gate_scores, topk_indices, scale, epsilon, normalize)

    @property
    def combined_output_unread(self) -> bool:
        """Without a latent ``fc2_latent_proj`` is the identity, so the combine feeds the shared expert's add only."""
        return isinstance(self.fc2_latent_proj, nn.Identity)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
