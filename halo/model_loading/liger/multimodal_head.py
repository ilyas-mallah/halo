"""The fused loss on a multimodal wrapper's own head: installed on the built wrapper, serving labeled training forwards
only, and recorded on the applied config only once it is installed."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn as nn

from halo.kernels.logprobs import next_token_targets
from halo.model_loading.liger.flce_head import flce_ce_scores, kernel_serves
from halo.model_loading.liger.softcap_head import resolve_chunk_mem_const, softcapped_ce_scores
from halo.models.head_transform import HeadTransform, resolve_head_transform
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The wrapper model_type this run carries the fused loss to, stamped run-scoped on the config the model carries.
LIGER_WRAPPER_HEAD_ATTR = "_halo_liger_wrapper_head"
# The stock forward, the route and the verified head transform the installed forward reads off the instance.
_STOCK_FORWARD_ATTR = "_halo_wrapper_stock_forward"
_ROUTE_ATTR = "_halo_wrapper_head_route"
_TRANSFORM_ATTR = "_halo_wrapper_head_transform"
# The SFT trainer reads this off the output where the fused head returns no logits to take the entropy from.
ENTROPY_SUM_ATTR = "fused_entropy_sum"
# Forward arguments the fused head consumes itself: the labels it scores, its denominator, and the flags a Liger
# forward takes that steer a kernel and never reach the backbone.
_FUSED_LOSS_ARGS = frozenset(
    {"labels", "num_items_in_batch", "skip_logits", "return_token_accuracy", "use_token_scaling"}
)


@dataclass(frozen=True)
class WrapperHeadRoute:
    """What a wrapper's own head needs: the attribute holding its backbone, the output class the loss-only forward
    assembles and the family module that declares it, and the inputs whose forwards keep the stock head."""

    backbone: str
    output_class: str
    # The module the wrapper's class is defined in, which is where `output_class` is looked up: a run that shards the
    # model builds it in a class of FSDP's own, so the built instance's module is not the family's.
    family_module: str
    media_inputs: tuple[str, ...] = ("pixel_values", "pixel_values_videos", "input_features", "input_features_mask")


@dataclass(frozen=True)
class HeadTerms:
    """A fused head's answer: the scalar loss, the token accuracy TRL reads, and the detached entropy moment, which
    only the torch chunk loop reduces: the fused kernel builds no softmax to take it from, so its metric is absent."""

    loss: torch.Tensor
    token_accuracy: torch.Tensor
    entropy_sum: torch.Tensor | None


# A wrapper that projects `lm_head` itself after its backbone, so the text tower's fused loss never reaches the head.
WRAPPER_FUSED_HEAD_ROUTES: dict[str, WrapperHeadRoute] = {
    # Gemma 4 caps its logits at `final_logit_softcapping` in the logit dtype, so its rounded cap chain is the mode.
    "gemma4": WrapperHeadRoute(
        backbone="model",
        output_class="Gemma4CausalLMOutputWithPast",
        family_module="transformers.models.gemma4.modeling_gemma4",
    ),
}


def wrapper_head_route(model_type: str | None) -> WrapperHeadRoute | None:
    """The route for ``model_type``'s own head, ``None`` when its head is not one the toolkit can score."""
    return WRAPPER_FUSED_HEAD_ROUTES.get(model_type) if model_type else None


def wrapper_head_installed(model: nn.Module) -> bool:
    """Whether this instance's forward is the fused head, rather than the wrapper's own stock forward."""
    return getattr(model, _ROUTE_ATTR, None) is not None


def _nonzero_count(count: torch.Tensor | int | float) -> torch.Tensor | int | float:
    """``count`` with a zero read as 1. A window that supervises no row sums to 0, and 0 / 0 is the NaN the stock
    head returns where 0 / 1 is the 0.0 this one scores; any other count passes through unchanged."""
    return torch.where(count == 0, torch.ones_like(count), count) if torch.is_tensor(count) else count or 1


def wrapper_head_loss(
    head: nn.Linear,
    transform: HeadTransform,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_items_in_batch: torch.Tensor | int | float | None = None,
    chunk_mem_const: int | None = None,
    fused_kernel: bool | None = None,
) -> HeadTerms:
    """``labels`` over ``hidden_states`` scored through ``head``'s projection, cap and cross-entropy, shifted once as the
    stock causal loss shifts and divided by ``num_items_in_batch`` when the caller has the world's count, else the mean
    over the supervised rows of this rank. CUDA rows go through Liger's fused kernel (fp32 cap), others, and a call the
    kernel cannot serve, through the torch chunk loop in the rounded cap mode; ``fused_kernel`` forces either."""
    length = labels.size(1) - 1
    hidden = hidden_states[:, :length].reshape(-1, hidden_states.size(-1))
    targets = next_token_targets(labels, 0, length).reshape(-1)
    weight, _ = transform.kept_rows(head.weight, None)
    scaled = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        scaled = scaled * transform.logit_scale
    use_kernel = kernel_serves(scaled, weight) if fused_kernel is None else fused_kernel
    if use_kernel:
        flce = flce_ce_scores(scaled, weight, targets, cap=transform.softcap, chunk_mem_const=chunk_mem_const)
        loss_sum, hits, scored, entropy_sum = flce.loss_sum, flce.hits, flce.scored, None
    else:
        budget = chunk_mem_const or resolve_chunk_mem_const(hidden.size(0), hidden.size(-1), head.out_features)
        scores = softcapped_ce_scores(scaled, weight, targets, cap=transform.softcap, chunk_mem_const=budget)
        loss_sum, hits, scored, entropy_sum = scores.loss_sum, scores.hits, scores.scored, scores.entropy_sum
    denominator = _nonzero_count(scored if num_items_in_batch is None else num_items_in_batch)
    return HeadTerms(
        loss=loss_sum / denominator,
        token_accuracy=(hits / scored.clamp(min=1)).to(loss_sum.dtype),
        entropy_sum=entropy_sum,
    )


def _keeps_the_stock_head(route: WrapperHeadRoute, kwargs: dict) -> bool:
    """Whether this forward needs the logits the fused head never builds: a logits request, a tuple return, an
    embeddings call, or media whose features replace the sequence the labels were shifted against."""
    # `logits_to_keep` slices the rows the logits are taken from, as an int or as a tensor of positions.
    logits_to_keep = kwargs.get("logits_to_keep")
    if torch.is_tensor(logits_to_keep) or logits_to_keep:
        return True
    if kwargs.get("return_dict") is False:
        return True
    if kwargs.get("inputs_embeds") is not None:
        return True
    return any(kwargs.get(name) is not None for name in route.media_inputs)


def _output_class(route: WrapperHeadRoute) -> Callable[..., object]:
    """The wrapper's own output class, which keeps the fields its callers read, from the module the family declares."""
    module = importlib.import_module(route.family_module)
    output_class = getattr(module, route.output_class, None)
    if not isinstance(output_class, type):
        raise TypeError(
            f"Liger fused loss: {route.family_module} declares no {route.output_class}, the output class its "
            f"loss-only forward assembles. The family's WrapperHeadRoute is stale."
        )
    return output_class


def _loss_output(route: WrapperHeadRoute, outputs, terms: HeadTerms):
    """The wrapper's output object for a forward that scored no logits: every field the backbone returned, the loss,
    the accuracy and the entropy moment."""
    output_class = _output_class(route)
    output = output_class(**{name: getattr(outputs, name, None) for name in output_class.__dataclass_fields__})
    output.loss = terms.loss
    output.logits = None
    output.token_accuracy = terms.token_accuracy
    setattr(output, ENTROPY_SUM_ATTR, terms.entropy_sum)
    return output


def wrapper_head_forward(self, *args, **kwargs):
    """The fused loss for a labeled CUDA training forward, the stock head for every other: generation, eval, a logits
    request, media, and any call the route cannot serve."""
    labels = kwargs.get("labels")
    route = getattr(self, _ROUTE_ATTR)
    if labels is None or not self.training or _keeps_the_stock_head(route, kwargs):
        return getattr(self, _STOCK_FORWARD_ATTR)(*args, **kwargs)
    backbone_kwargs = {key: value for key, value in kwargs.items() if key not in _FUSED_LOSS_ARGS}
    outputs = getattr(self, route.backbone)(*args, **backbone_kwargs)
    terms = wrapper_head_loss(
        self.get_output_embeddings(),
        getattr(self, _TRANSFORM_ATTR),
        outputs.last_hidden_state,
        labels,
        num_items_in_batch=kwargs.get("num_items_in_batch"),
    )
    return _loss_output(route, outputs, terms)


def _install_refusal(model: nn.Module, carried: str | None, sharded_axes: tuple[str, ...]) -> str | None:
    """Why the fused head must not be installed on ``model``, ``None`` when it may be."""
    route = wrapper_head_route(carried)
    if route is None:
        return f"{carried} declares no WrapperHeadRoute, so nothing knows how its head path is called"
    if sharded_axes:
        return (
            f"the run shards the model ({', '.join(sharded_axes)}), and the fused head scores the whole vocabulary "
            f"in one rank"
        )
    head = model.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        return f"its output embedding is a {type(head).__name__}, not a plain nn.Linear"
    if head.bias is not None:
        return "its output embedding carries a bias, which the fused row chunk does not apply"
    if any(getattr(module, "base_layer", None) is head for module in model.modules()):
        return "a PEFT tuner wraps its output embedding, whose delta the fused projection would drop"
    if getattr(model, route.backbone, None) is None:
        return f"it carries no {route.backbone!r} backbone to call for the hidden states"
    if not torch.cuda.is_available():
        return "CUDA is not available, and the fused head is gated to CUDA rows"
    return None


def install_wrapper_head_loss(
    model: nn.Module, applied_config: dict | None = None, sharded_axes: tuple[str, ...] = ()
) -> bool:
    """Install the fused head on the built wrapper this run carried the request to, and record it on
    ``applied_config``; returns whether it did. ``sharded_axes`` names the model-parallel axes the run splits the
    model over. A refusal leaves the config as stamped and warns, so the run keeps the scoped cross-entropy it was
    patched with."""
    carried = getattr(model.config, LIGER_WRAPPER_HEAD_ATTR, None)
    if carried is None:
        return False
    if getattr(model, _ROUTE_ATTR, None) is not None:
        return True
    reason = _install_refusal(model, carried, sharded_axes)
    transform = None
    if reason is None:
        try:
            transform = resolve_head_transform(model)
        except (TypeError, ValueError) as error:
            reason = str(error)
    if reason is not None:
        if is_global_main_process():
            logger.warning(
                f"Liger fused loss stayed off {type(model).__name__}'s own head: {reason}. Keeping the scoped "
                f"cross-entropy, which holds the full logits plane."
            )
        return False

    setattr(model, _STOCK_FORWARD_ATTR, model.forward)
    setattr(model, _ROUTE_ATTR, wrapper_head_route(carried))
    setattr(model, _TRANSFORM_ATTR, transform)
    model.forward = MethodType(wrapper_head_forward, model)
    if applied_config is not None:
        # Recorded only now: the fused loss fuses the head CE otherwise serves, so the claim waits for the install.
        applied_config["cross_entropy"] = False
        applied_config["fused_linear_cross_entropy"] = True
    if is_global_main_process():
        logger.info(
            f"Liger fused loss installed on {type(model).__name__}'s own head over {transform}, a row chunk at a time."
        )
    return True
