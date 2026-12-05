"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.placement import ENV_RECOMPUTE_EXPERT_ACT, recompute_expert_act_mode
from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.kernels.quack_expert import (
    ENV_QUACK_GEMM,
    ENV_QUACK_RECOMPUTE,
    hopper_reason,
    installation_reason,
    quack_expert_ffn,
    quack_gemm_mode,
    quack_recompute_enabled,
    unsupported_reason,
    warm_quack_expert,
)
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS
from halo.runtime.consensus import rank_consensus, reject_divergent_settings
from halo.runtime.ranks import get_global_rank, is_global_main_process, is_local_main_process

logger = logging.getLogger(__name__)

# ``HALO_EP_RECOMPUTE_EXPERT_ACT=1`` saves the expert GLU's two halves and not its output for backward, which runs the
# GLU again where the down projection's weight gradient reads it: bit for bit the same step, 0.527 GiB less held per
# 1,024 tokens a rank over 24 layers, one extra GLU pass per layer. ``auto`` (default) leaves it to the placement gate,
# which turns it on at the placement step only where it needs the credit (``_finish_expert_placement_warmup``).
_announced: set[str] = set()


def _announce_once(key: str, message: str) -> None:
    """Rank 0 logs ``message`` once per process and ``key``: a lever that changes what the step holds is never silent."""
    if key not in _announced:
        _announced.add(key)
        if is_global_main_process():
            logger.warning(message)


# Quack outcomes already logged: every layer reaches the same one, so one line per run says it.
_logged_quack_outcomes: set[str] = set()

# The rule between the two memory levers. By default the hybrid layer runs with the recompute: it drops the GLU output
# after the down GEMM and recomputes it from the saved preactivation in backward (``quack_expert._GateUpGluDownRecompute``).
# ``HALO_EP_QUACK_RECOMPUTE=0`` keeps the older rule, where the recompute keeps the layer and the hybrid path stays off.
_QUACK_SUPERSEDED = (
    "HALO_EP_RECOMPUTE_EXPERT_ACT is on and HALO_EP_QUACK_RECOMPUTE=0, so the expert activation recompute takes "
    "precedence over quack"
)


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _recompute_expert_act = False

    _ROUTER_ATTR = "router"

    # ``HALO_EP_QUACK_GEMM`` read when the layer is built; active once the first warm-up agreed on every rank.
    _quack_gemm_mode = "off"
    _quack_active = False
    _quack_warm_error: str | None = None
    # Set by the first quack launch that raised in training: the layer then runs the default GEMMs on this rank.
    _quack_runtime_error: str | None = None
    _quack_active_before_recompute = False
    # ``HALO_EP_QUACK_RECOMPUTE`` read at layer build: the hybrid layer may run with the recompute.
    _quack_recompute = True

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)
        self._fold_expert_bias = env_flag("HALO_EP_FOLD_EXPERT_BIAS", False)
        # Only an explicit 1 builds the layer recomputing; under ``auto`` the placement step turns it on when needed.
        self._recompute_expert_act = recompute_expert_act_mode() == "on"
        self._quack_gemm_mode = quack_gemm_mode()
        self._quack_recompute = quack_recompute_enabled()

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. Grouped GEMM and ETP store it de-interleaved, because
        stride-2 slicing on grouped_mm outputs gives NaN backward gradients. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)
        rows = slice(start, end)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, rows)
            return

        local_gate_up = experts.gate_up_proj.data[rows]
        if self._use_grouped_mm:
            gate, up = split_interleaved_gate_up(local_gate_up)
            self.gate_proj_gmm = nn.Parameter(gate.contiguous())
            self.up_proj_gmm = nn.Parameter(up.contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[rows])
                self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[rows].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[rows].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[rows].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, rows):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[rows])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[rows])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[rows]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[rows].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Three grouped GEMM calls (gate, up, down) with de-interleaved weights, each plus its expert bias, which a
        folded bias (:meth:`_folded_expert_bias`) leaves to the GLU kernel or the weighted unpermute."""
        if self._quack_active:
            try:
                return self._quack_grouped_expert_ffn(
                    sorted_tokens, offs, sorted_expert_ids, output_dtype, recompute=self._quack_recomputes()
                )
            except Exception as exc:  # a launch the warm-up never saw must cost a slower call, not the run
                self._decline_quack(exc)
        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate_bias = self._folded_expert_bias(gate_attr, output_dtype)
        up_bias = self._folded_expert_bias(up_attr, output_dtype)
        if self._recompute_expert_act and self._recompute_expert_act_applies():
            return self._grouped_expert_ffn_recompute_act(
                sorted_tokens, offs, sorted_expert_ids, output_dtype, gate_attr, up_attr, gate_bias, up_bias
            )
        if gate_bias is not None and up_bias is not None:
            gated = self._gptoss_glu.with_expert_bias(
                self._expert_proj(sorted_tokens, gate_attr, offs, output_dtype),
                self._expert_proj(sorted_tokens, up_attr, offs, output_dtype),
                gate_bias,
                up_bias,
                sorted_expert_ids,
            )
        else:
            gated = self._gptoss_glu(
                self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids),
                self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids),
            )
        if self._unpermute_bias(output_dtype) is not None:
            return self._expert_proj(gated.to(output_dtype), "down_proj", offs, output_dtype)
        return self._grouped_proj_with_bias(gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids)

    def expert_act_recompute_blocker(self) -> str | None:
        """Why the recompute cannot wrap this layer's down projection, or None when it can: it is the plain bf16 grouped
        GEMM only, since a low precision compute, an adapter on ``down_proj`` or a frozen quantized bank each add their
        own saved tensors."""
        lowp = self._lowp
        if lowp is not None and lowp.enabled:
            return "a low precision expert compute"
        if self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs:
            return "an expert adapter on down_proj"
        if self.frozen_expert_banks():
            return "frozen quantized expert banks"
        return None

    def enable_expert_act_recompute(self) -> None:
        """Turn the recompute on for the next forward, which warms the expert kernels again through the new path. An
        active hybrid path keeps the layer and runs with the recompute (its re-warm covers the recompute kernel and
        agrees on every rank, a failure there leaves the default recompute path). Under ``HALO_EP_QUACK_RECOMPUTE=0``
        the recompute takes precedence instead and the hybrid path is off from here."""
        self._recompute_expert_act = True
        self._quack_active_before_recompute = self._quack_active
        if not self._quack_recompute:
            self._quack_active = False
        self._expert_kernels_warmed = False

    def disable_expert_act_recompute(self) -> None:
        """Undo :meth:`enable_expert_act_recompute` before any forward has used it. The kernels warm again at the next
        forward, which agrees on the quack hybrid path again."""
        self._recompute_expert_act = False
        self._quack_active = self._quack_active_before_recompute

    def _quack_recomputes(self) -> bool:
        """Whether the hybrid path runs with the recompute: it is on, the layer can take it and the switch allows it."""
        return self._quack_recompute and self._recompute_expert_act and self.expert_act_recompute_blocker() is None

    def expert_act_recompute_effective(self) -> bool:
        """Whether this layer really drops the GLU output from its saved set: the recompute is on and applies, and an
        active hybrid layer runs it too. The placement gate takes the recompute's credit only where this is true."""
        if not self._recompute_expert_act or self.expert_act_recompute_blocker() is not None:
            return False
        return not self._quack_active or self._quack_recompute

    def _recompute_expert_act_applies(self) -> bool:
        """Whether this layer runs the recompute, with one rank 0 line saying so or why it does not."""
        reason = self.expert_act_recompute_blocker()
        if reason is not None:
            _announce_once(
                f"off:{reason}", f"{ENV_RECOMPUTE_EXPERT_ACT} is on but has no effect on this layer: it runs {reason}."
            )
            return False
        _announce_once(
            "on",
            f"{ENV_RECOMPUTE_EXPERT_ACT} is on: the expert GLU output is recomputed in backward, not saved "
            f"(bit for bit the same step, one extra GLU pass per layer).",
        )
        return True

    def _grouped_expert_ffn_recompute_act(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
        gate_attr: str,
        up_attr: str,
        gate_bias: torch.Tensor | None,
        up_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        """:meth:`_grouped_expert_ffn` with the GLU and the down projection one Function that saves the GLU's halves,
        the biases added where the stock path adds them."""
        gate = self._expert_proj(sorted_tokens, gate_attr, offs, output_dtype)
        up = self._expert_proj(sorted_tokens, up_attr, offs, output_dtype)
        folded = ()
        if gate_bias is not None and up_bias is not None:
            folded = (gate_bias, up_bias, sorted_expert_ids)
        else:
            gate = self._add_expert_bias(gate, gate_attr, sorted_expert_ids)
            up = self._add_expert_bias(up, up_attr, sorted_expert_ids)
        down = self._gptoss_glu.then_grouped_mm(gate, up, self.down_proj.to(output_dtype), offs, *folded)
        if self._unpermute_bias(output_dtype) is not None:
            return down
        return self._add_expert_bias(down, "down_proj", sorted_expert_ids)

    def _quack_grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        dtype: torch.dtype,
        *,
        recompute: bool = False,
    ) -> torch.Tensor:
        """The grouped FFN on quack: gate and up with their biases and the GLU in one GEMM, a plain GEMM for down. The
        down bias is added as on the default path, or left to the weighted unpermute when folded. ``recompute`` drops
        the GLU output after the down GEMM and recomputes it in backward."""
        out = quack_expert_ffn(
            sorted_tokens,
            self.gate_proj_gmm.to(dtype),
            self.up_proj_gmm.to(dtype),
            self.down_proj.to(dtype),
            self.gate_proj_gmm_bias.to(dtype),
            self.up_proj_gmm_bias.to(dtype),
            offs,
            sorted_expert_ids,
            self._gptoss_glu,
            recompute=recompute,
        )
        bias = getattr(self, "down_proj_bias", None)
        if bias is None or self._unpermute_bias(dtype) is not None:
            return out
        return out + MoEExpertBiasGather.apply(bias, sorted_expert_ids)

    def _quack_unsupported(self, device: torch.device, dtype: torch.dtype, hidden: int) -> tuple[str | None, bool]:
        """``(why, fault)``: why this layer cannot take the quack path (a fact of its configuration, alike on every
        rank), or None. ``fault`` is true where ``auto`` expected it to run and it cannot: quack missing or not the
        validated version on a Hopper device, a launch that raised in training, or this check itself raising (a rank
        local raise would strand the peers in the consensus that follows)."""
        try:
            return self._quack_unsupported_reason(device, dtype, hidden)
        except Exception as exc:
            return f"checking the quack path raised {type(exc).__name__}: {str(exc)[:300]}", True

    def _quack_unsupported_reason(
        self, device: torch.device, dtype: torch.dtype, hidden: int
    ) -> tuple[str | None, bool]:
        auto = self._quack_gemm_mode == "auto"
        if auto and (reason := hopper_reason(device)) is not None:
            return reason, False
        if self._quack_runtime_error is not None:
            return f"a quack launch raised in training: {self._quack_runtime_error}", True
        if self.expert_tp_size > 1 or not hasattr(self, "gate_proj_gmm"):
            return "it needs the grouped layout at expert_tp_size 1", False
        if not self._quack_recompute and self._recompute_expert_act and self.expert_act_recompute_blocker() is None:
            return _QUACK_SUPERSEDED, False
        lowp = getattr(self, "_lowp", None)
        if lowp is not None and lowp.enabled:
            return "expert low precision is on", False
        if getattr(self, "_expert_lora_attrs", None):
            return "expert adapters are on", False
        if getattr(self, "gate_proj_gmm_bias", None) is None or getattr(self, "up_proj_gmm_bias", None) is None:
            return "the gate and up biases are absent", False
        if auto and (reason := installation_reason()) is not None:
            return reason, True
        reason = unsupported_reason(
            hidden=hidden,
            width=self._expert_intermediate_width(),
            dtype=dtype,
            param_dtype=self.gate_proj_gmm.dtype,
            combine=self._gptoss_glu,
        )
        return reason, False

    def expert_quack_saved_bytes(self) -> int:
        """What the active hybrid path holds for backward on top of the default path: this layer's interleaved weight
        copy ``[E, hidden, 2 x width]``, kept to the backward (132.7 MB a layer, 3.19 GB over 24 at 4 experts a rank).
        0 while the path is off, since the weight is then never built. The placement gate adds it to its head line."""
        if not self._quack_active:
            return 0
        gate = self.gate_proj_gmm
        return 2 * gate.numel() * gate.element_size()

    def _prepare_expert_backend(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """COLLECTIVE (a settings check, then a few all-reduces, once per layer) when ``HALO_EP_QUACK_GEMM`` is not
        ``off``. The first rank of each node compiles every quack kernel the layer launches, the others then load the
        compile cache: eight ranks compiling alike would queue on quack's 60 s cache lock. A rank that cannot makes every
        rank keep the default path, so the ranks never mix GEMM backends. ``auto`` off a CUDA device returns before any
        collective: the device kind is the same on every rank."""
        # Ranks that read different values would reach different collectives below, which is a hang, not a slow step.
        reject_divergent_settings(
            {ENV_QUACK_GEMM: self._quack_gemm_mode, ENV_QUACK_RECOMPUTE: self._quack_recompute},
            "The quack expert GEMM settings",
            f"{ENV_QUACK_GEMM} and {ENV_QUACK_RECOMPUTE} pick the collectives the first forward runs.",
        )
        if self._quack_gemm_mode == "off":
            return
        if self._quack_gemm_mode == "auto" and device.type != "cuda" and (why := hopper_reason(device)) is not None:
            logger.info("%s=auto: %s, so the layer runs the default expert GEMMs", ENV_QUACK_GEMM, why)
            return
        group = self.ep_config.dispatch_ep_group if self.ep_size > 1 else None
        reason, fault = self._quack_unsupported(device, dtype, hidden)
        ok = rank_consensus(reason is None, group).all_ok
        if ok:
            first = is_local_main_process()
            ok = rank_consensus(not first or self._try_quack_warm(device, dtype, hidden), group).all_ok
            ok = rank_consensus(ok and (first or self._try_quack_warm(device, dtype, hidden)), group).all_ok
        self._quack_active = ok
        self._log_quack_outcome(ok, reason, fault)

    def _decline_quack(self, exc: Exception) -> None:
        """A quack launch raised in training, which the warm-up did not see: this call and every later one on this rank
        run the default GEMMs (the expert GEMMs hold no collective, so peers still on quack do not wait on this rank). The
        next agreed warm-up, if one runs, then keeps every rank on the default path."""
        self._quack_runtime_error = f"{type(exc).__name__}: {str(exc)[:300]}"
        self._quack_active = False
        logger.error(
            "RANK %d: %s=%s FELL BACK to the default expert GEMMs: a quack launch raised in training (%s); this rank "
            "runs the default GEMMs from this call on",
            get_global_rank(),
            ENV_QUACK_GEMM,
            self._quack_gemm_mode,
            self._quack_runtime_error,
            exc_info=exc,
        )

    def _try_quack_warm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> bool:
        try:
            warm_quack_expert(
                device,
                dtype,
                hidden,
                self._expert_intermediate_width(),
                self.experts_per_rank,
                self._gptoss_glu,
                recompute=self._quack_recomputes(),
            )
        except Exception as exc:
            self._quack_warm_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.exception(
                "%s: a quack kernel failed to compile or run on this rank: %s", ENV_QUACK_GEMM, self._quack_warm_error
            )
            return False
        return True

    def _log_quack_outcome(self, active: bool, reason: str | None, fault: bool = False) -> None:
        mode = f"{ENV_QUACK_GEMM}={self._quack_gemm_mode}"
        if active:
            level = logging.WARNING
            outcome = f"{mode}: expert GEMMs run on quack (fused gate+up epilogue, plain varlen backward)"
            if self._quack_recomputes():
                outcome += (
                    f" with the expert activation recompute: the GLU output is dropped after the down GEMM and "
                    f"recomputed from the saved preactivation in backward ({ENV_QUACK_RECOMPUTE}=0 gives the recompute "
                    f"the layer instead)"
                )
        elif reason == _QUACK_SUPERSEDED or (self._quack_gemm_mode == "auto" and reason is not None and not fault):
            level, outcome = logging.WARNING, f"{mode} keeps the default expert GEMMs: {reason}"
        else:
            why = reason or (
                f"a quack kernel failed on this rank: {self._quack_warm_error}"
                if self._quack_warm_error
                else "a quack kernel failed on another rank, see that rank's log"
            )
            level, outcome = logging.ERROR, f"{mode} FELL BACK to the default expert GEMMs: {why}"
            if self._quack_recomputes():
                outcome += " (the expert activation recompute stays on, on the default GEMMs)"
        if is_global_main_process() and outcome not in _logged_quack_outcomes:
            _logged_quack_outcomes.add(outcome)
            logger.log(level, outcome)

    def _folded_expert_bias(self, weight_attr: str, dtype: torch.dtype) -> torch.Tensor | None:
        """The bias of ``weight_attr`` under ``HALO_EP_FOLD_EXPERT_BIAS`` when it has the projection's ``dtype``, the
        one the kernels round the sum to; else None, and the projection adds its bias itself."""
        bias = getattr(self, f"{weight_attr}_bias", None)
        return bias if self._fold_expert_bias and bias is not None and bias.dtype == dtype else None

    def _unpermute_bias(self, dtype: torch.dtype) -> torch.Tensor | None:
        return self._folded_expert_bias("down_proj", dtype)

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        return self._add_expert_bias(self._expert_proj(x, weight_attr, offs, out_dtype), weight_attr, eids)

    def _add_expert_bias(self, out: torch.Tensor, weight_attr: str, eids: torch.Tensor) -> torch.Tensor:
        bias = getattr(self, f"{weight_attr}_bias", None)
        # MoEExpertBiasGather's backward is an atomic-free GEMM: index_add's value, no bf16 atomic.
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Every path runs the same Triton kernel and differs only in how the halves reach it: grouped-GEMM and ETP
        store them contiguous, the per-expert loop splits one interleaved output."""
        if self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
