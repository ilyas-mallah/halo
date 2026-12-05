# Copyright 2024 White Circle
#
# Licensed under the Halo License (the "License"): the Apache License, Version 2.0
# (a copy is provided in APACHE-2.0.txt), as modified by, and subject to, the
# Supplemental Terms in the LICENSE file at the root of this repository.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Memory keyed checkpoint relief for one training step on one device: before each training forward, the decoder layers
whose saved activations fit in the free device memory (net of a fixed margin and the bytes the step still has to
allocate) run unchecked and the rest keep the configured checkpointing. The choice reads only bytes: the free memory,
and the activation bytes a layer of the input in hand would save, estimated from the model config. It never reads a
row count, a token count or a time. When the memory or the estimate cannot be read, every layer stays checkpointed."""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.loop.step_graph import PEAK_SHARE

logger = logging.getLogger(__name__)

# "0" keeps the configured checkpointing on every layer, for an A/B against the relief.
RELIEF_ENV = "HALO_CKPT_RELIEF"
# Free device bytes the relief never spends, after its own estimate: allocator fragmentation, kernel workspaces, the
# backward's recompute window and anything the estimate misses.
MARGIN_BYTES = 20 * 2**30
# Adam keeps two fp32 moments per trainable parameter at the first optimizer step, which is not allocated before it.
MOMENT_BYTES_PER_PARAM = 8
# Bytes of one fp32 element, which the norms' casts and the head's tiles hold whatever the model's dtype.
FP32_BYTES = 4
# The packages whose wrappers hold a model's weights in a low precision the per layer estimate does not describe.
LOW_PRECISION_PACKAGES = frozenset({"bitsandbytes", "quanto", "torchao"})


def step_graph_margin_bytes(total_bytes: int) -> int:
    """``MARGIN_BYTES`` plus the share of the device the step graph's capture guard leaves unspent: a kept layer raises
    the eager peak that guard reads (``PEAK_SHARE`` of the card), so the relief may only spend below it."""
    return MARGIN_BYTES + int((1 - PEAK_SHARE) * total_bytes)


@dataclass(frozen=True)
class LayerGeometry:
    """The widths a dense gated decoder layer saves activations at: ``q_width`` and ``kv_width`` are heads times head
    dimension."""

    hidden: int
    q_width: int
    kv_width: int
    intermediate: int
    vocab: int
    num_layers: int


def layer_bytes_per_token(geometry: LayerGeometry, itemsize: int) -> int:
    """An upper bound on what one unchecked layer saves for backward, per token. Counted in model dtype: the residual
    stream and the projections' inputs and outputs (6 hidden), q, its norm, the rotary copies and the attention output
    (7 q), the same for k and v (7 kv) and the gated MLP's gate, up, activation and product (4 intermediate); in
    fp32: the casts of two RMSNorms over the hidden width (4 hidden) and the q and k norms (2 q, 2 kv)."""
    low = 6 * geometry.hidden + 7 * geometry.q_width + 7 * geometry.kv_width + 4 * geometry.intermediate
    high = 4 * geometry.hidden + 2 * geometry.q_width + 2 * geometry.kv_width
    return itemsize * low + FP32_BYTES * high


def head_bytes_per_token(geometry: LayerGeometry, itemsize: int) -> int:
    """An upper bound on the scorer's logits per token: model dtype logits plus two fp32 planes (the cast and its
    gradient). The chunked scorer holds far less."""
    return geometry.vocab * (itemsize + 2 * FP32_BYTES)


def _scaled(per_token: int, input_bytes: int, geometry: LayerGeometry, itemsize: int) -> int:
    """``per_token`` bytes for as many tokens as ``input_bytes`` of hidden states hold, rounded up."""
    return -(-per_token * input_bytes // (geometry.hidden * itemsize))


def unchecked_count(
    geometry: LayerGeometry,
    *,
    itemsize: int,
    input_bytes: int,
    available_bytes: int,
    pending_bytes: int,
    margin_bytes: int = MARGIN_BYTES,
) -> int:
    """How many layers may run unchecked: the most whose saved bytes, plus the inputs the checkpointed rest keep, the
    scorer's logits and the bytes the step has yet to allocate, leave ``margin_bytes`` of ``available_bytes`` free. Zero
    keeps every layer checkpointed."""
    layer = _scaled(layer_bytes_per_token(geometry, itemsize), input_bytes, geometry, itemsize)
    head = _scaled(head_bytes_per_token(geometry, itemsize), input_bytes, geometry, itemsize)
    fixed = pending_bytes + head + margin_bytes + geometry.num_layers * input_bytes
    gain = layer - input_bytes
    if gain <= 0:
        return 0
    return max(0, min(geometry.num_layers, (available_bytes - fixed) // gain))


def spread_unchecked(num_layers: int, count: int) -> frozenset[int]:
    """``count`` layer indices spread evenly over ``num_layers``, the policy of a stride that the budget picked."""
    if not 0 <= count <= num_layers:
        raise ValueError(f"count={count} is outside the 0 to {num_layers} layers.")
    return frozenset(i for i in range(num_layers) if (i + 1) * count // num_layers > i * count // num_layers)


def cuda_available_bytes(device: torch.device) -> int:
    """Free device bytes plus what the allocator holds cached, which a new tensor reuses."""
    free, _ = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def layer_geometry(model: torch.nn.Module, layers: list[GradientCheckpointingLayer]) -> LayerGeometry:
    """The geometry of ``model``'s text decoder, or ``ValueError`` naming what is missing: a dense gated MLP and
    attention projections on every layer, and the config's widths."""
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    for layer in layers:
        attention, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
        if not hasattr(attention, "q_proj") or not all(
            hasattr(mlp, name) for name in ("gate_proj", "up_proj", "down_proj")
        ):
            raise ValueError(f"{type(layer).__name__} is not a dense layer with q_proj and a gated MLP")
    if any(getattr(config, name, None) for name in ("num_experts", "n_routed_experts", "num_local_experts")):
        raise ValueError("a mixture of experts layer saves routed activations the estimate does not count")
    try:
        heads = config.num_attention_heads
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
        kv_heads = getattr(config, "num_key_value_heads", None) or heads
        return LayerGeometry(
            hidden=config.hidden_size,
            q_width=heads * head_dim,
            kv_width=kv_heads * head_dim,
            intermediate=config.intermediate_size,
            vocab=config.vocab_size,
            num_layers=len(layers),
        )
    except AttributeError as error:
        raise ValueError(f"the config lacks a width the estimate needs ({error})") from error


def low_precision_weights(model: torch.nn.Module) -> str | None:
    """What holds ``model``'s weights in a low precision the estimate does not describe, or ``None`` when they are all
    model dtype: a quantized wrapper changes the set a layer saves, where a dense adapter saves a full run's set."""
    quantized = getattr(getattr(model, "config", None), "quantization_config", None)
    if quantized is not None:
        method = quantized.get("quant_method") if isinstance(quantized, dict) else None
        return method or getattr(quantized, "quant_method", None) or type(quantized).__name__
    wrappers = sorted(
        {type(module).__module__.split(".", 1)[0] for module in model.modules()} & LOW_PRECISION_PACKAGES
    )
    return wrappers[0] if wrappers else None


def relief_refusal(args, model: torch.nn.Module, *, parallelism_config=None, peft: bool = False) -> str | None:
    """Why this run keeps its configured checkpointing, or ``None`` when the relief may run."""
    kwargs = getattr(args, "gradient_checkpointing_kwargs", None) or {}
    if not env_flag(RELIEF_ENV, True):
        return f"{RELIEF_ENV} is off"
    if not getattr(args, "gradient_checkpointing", False):
        return "gradient_checkpointing is off, so there is no recompute to relax"
    if "every_n_layers" in kwargs or kwargs.get("offload"):
        return "gradient_checkpointing_kwargs sets every_n_layers or offload: an explicit policy is never overridden"
    if kwargs.get("use_reentrant"):
        return "a reentrant recompute replays inside no_grad, so an unchecked layer would keep no graph"
    if getattr(args, "gradient_checkpointing_plan", "off") != "off":
        return "gradient_checkpointing_plan owns the policy"
    if getattr(args, "torch_compile", False):
        return "torch_compile: flipping a layer's checkpointing retraces its graph"
    if peft and (low_precision := low_precision_weights(model)) is not None:
        return (
            f"a PEFT run over low precision weights ({low_precision}) saves a different set than the estimate counts"
        )
    if parallelism_config is not None and (parallelism_config.is_pp_mode or parallelism_config.is_cp_mode):
        return "pipeline and context parallelism own the layers' execution"
    if get_global_world_size() > 1:
        return "more than one rank: each reads its own free memory, and FSDP needs one policy on every rank"
    if not torch.cuda.is_available():
        return "no CUDA device to read free memory from"
    return None


class CheckpointRelief:
    """The pre-forward hook of the first decoder layer, which sets every layer's checkpoint flag from the free memory
    before the stack runs. A forward without gradients, or a model not in training mode, is left as it is."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        read_available: Callable[[torch.device], int] = cuda_available_bytes,
        margin_bytes: int = MARGIN_BYTES,
    ):
        self.layers = plan_layers(model)
        if not self.layers:
            raise ValueError(f"{type(model).__name__} has no text decoder GradientCheckpointingLayer")
        self.geometry = layer_geometry(model, self.layers)
        self.read_available = read_available
        self.margin_bytes = margin_bytes
        self.parameters = [p for p in model.parameters() if p.requires_grad]
        self.grad_bytes = sum(p.numel() * p.element_size() for p in self.parameters)
        self.moment_bytes = sum(p.numel() for p in self.parameters) * MOMENT_BYTES_PER_PARAM
        self.optimizer_stepped = False
        self.unchecked: frozenset[int] | None = None
        self.refused: str | None = None
        self._handles = [
            self.layers[0].register_forward_pre_hook(self._before_stack, with_kwargs=True),
            register_optimizer_step_post_hook(self._after_optimizer_step),
        ]

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()

    def _after_optimizer_step(self, optimizer, args, kwargs) -> None:
        self.optimizer_stepped = True

    def pending_bytes(self) -> int:
        """What the step will still allocate: the gradients while they are absent, and Adam's moments until a step ran."""
        grads = self.grad_bytes if any(p.grad is None for p in self.parameters) else 0
        return grads + (0 if self.optimizer_stepped else self.moment_bytes)

    def decide(self, hidden: torch.Tensor) -> frozenset[int]:
        """The layers to run unchecked for an input ``hidden``, none when the memory cannot be read."""
        available = self.read_available(hidden.device)
        count = unchecked_count(
            self.geometry,
            itemsize=hidden.element_size(),
            input_bytes=hidden.numel() * hidden.element_size(),
            available_bytes=available,
            pending_bytes=self.pending_bytes(),
            margin_bytes=self.margin_bytes,
        )
        unchecked = spread_unchecked(self.geometry.num_layers, count)
        if unchecked != self.unchecked and is_global_main_process():
            logger.info(
                f"Checkpoint relief: {count} of {self.geometry.num_layers} layers unchecked with "
                f"{available / 2**30:.2f} GiB available, {self.pending_bytes() / 2**30:.2f} GiB still to allocate and "
                f"a {self.margin_bytes / 2**30:.0f} GiB margin."
            )
        return unchecked

    def _before_stack(self, module, args, kwargs) -> None:
        if not (module.training and torch.is_grad_enabled()):
            return
        if any(getattr(layer, "_gradient_checkpointing_func", None) is None for layer in self.layers):
            return
        hidden = args[0] if args else kwargs.get("hidden_states")
        try:
            if not isinstance(hidden, torch.Tensor):
                raise ValueError("the first layer's hidden states are not a tensor argument")
            unchecked = self.decide(hidden)
        except Exception as error:
            unchecked = frozenset()
            if self.refused is None:
                self.refused = f"{type(error).__name__}: {error}"
                logger.error(
                    f"Checkpoint relief cannot read its budget ({self.refused}); every layer stays checkpointed."
                )
        self.unchecked = unchecked
        for index, layer in enumerate(self.layers):
            layer.gradient_checkpointing = index not in unchecked


def install_checkpoint_relief(
    args, model: torch.nn.Module, *, parallelism_config=None, peft: bool = False, step_graph: bool = False
) -> CheckpointRelief | None:
    """The relief for a run that may take it, else ``None`` with the reason logged and the configured checkpointing kept.
    ``step_graph`` reserves the share the step graph's capture guard leaves, so a kept layer cannot cost the graph."""
    reason = relief_refusal(args, model, parallelism_config=parallelism_config, peft=peft)
    relief = None
    if reason is None:
        margin = MARGIN_BYTES
        if step_graph:
            margin = step_graph_margin_bytes(
                torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
            )
        try:
            relief = CheckpointRelief(model, margin_bytes=margin)
        except ValueError as error:
            reason = str(error)
    if relief is None and is_global_main_process():
        logger.info(f"Checkpoint relief stays off: {reason}.")
    return relief
