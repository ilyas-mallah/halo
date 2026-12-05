"""Gemma 4 expert placement through the real trainer boundary on two Gloo ranks.

The dispatch is a stand in that keeps DeepEP's shape: a token goes once to every rank that holds one of its experts,
carrying its ids local to that rank (``-1`` elsewhere), each rank sums its own experts' outputs for the token, and the
combine adds the ranks' partial sums at the sender. So a placement changes which experts share a partial sum here as it
does on the card."""

from __future__ import annotations

import copy
import logging
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from safetensors.torch import load_file, save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor
from torch.multiprocessing.spawn import spawn

from halo.checkpoint.format import EP_SHARD_KEY_INFIX
from halo.checkpoint.parallel.ep import _rank_shard
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.moe_layer import layer as layer_module
from halo.distributed.expert_parallel.placement import MemoryReading
from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.runtime.collectives import all_gather_cat
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from tests.cpu.parallelism.test_ep_vs_reference_equivalence_cpu import E, H, K, _gemma4_experts

WORLD = 2


def _reversed_row(loads, ep_size) -> tuple[int, ...]:
    """The ids in reverse: a fit that keeps no expert's local row, the negative control the row keeping claim needs."""
    return tuple(reversed(range(len(loads))))


WARMUP = 4
TOKENS = 6
GIB = 1024**3
# A few experts carry most of the routes, as the census reads Gemma's routers: contiguous, rank 0 holds the hot ones.
_HOT = torch.tensor([0.9, 0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0])
_FP32 = {"rtol": 4e-5, "atol": 1e-6}


class _DeepEPShape:
    """A token's route per destination rank, local ids with ``-1`` padding, partial sums added at the sender."""

    def __init__(self, _config, _experts, _hidden):
        pass

    def dispatch(self, x, ids, weights, *, owner):
        per_rank, rank = owner.experts_per_rank, dist.get_rank()
        # One gather of x and the weights together: two would run their backward collectives in an order that can
        # differ between ranks.
        gathered = torch.cat(dist_nn.all_gather(torch.cat((x, weights), dim=-1)))
        all_x, all_w = gathered[:, : x.shape[-1]].to(x.dtype), gathered[:, x.shape[-1] :]
        all_ids = _gather(ids)
        mine = (all_ids >= 0) & (all_ids // per_rank == rank)
        rows = torch.where(mine.any(1))[0]
        local = torch.where(mine, all_ids - rank * per_rank, torch.full_like(all_ids, -1))[rows]
        recv_w = torch.where(mine, all_w, torch.zeros_like(all_w))[rows]
        counts = tuple(torch.bincount(local[local >= 0], minlength=per_rank).tolist())
        return all_x[rows], local, recv_w, (rows, x.shape[0]), counts

    def combine(self, out, recv_w, handle, *, owner):
        rows, tokens = handle
        out = out + recv_w.sum().to(out.dtype) * 0
        full = out.new_zeros((tokens * WORLD, out.shape[-1])).index_copy(0, rows, out)
        return dist_nn.all_reduce(full)[dist.get_rank() * tokens : (dist.get_rank() + 1) * tokens]


def _gather(tensor):
    return all_gather_cat(tensor.detach(), 0, dist.group.WORLD, WORLD)


def _cpu_grouped_mm(_self, x, weights, *, offs, lowp=True):
    ends = offs.tolist()
    starts = [0, *ends[:-1]]
    return torch.cat([x[start:end] @ weight for start, end, weight in zip(starts, ends, weights, strict=True)])


class _Backward:
    def training_step(self, model, inputs, num_items_in_batch=None):
        output = model(inputs["hidden"], inputs["ids"], inputs["weights"])
        loss = output.float().square().mean()
        loss.backward()
        return loss.detach()


class _Trainer(DistributedTrainerMixin, _Backward):
    def __init__(self, layer, *, card_gib=141, dtype=torch.float32):
        self.layer = layer
        self.model = layer
        self._ep_config = layer.ep_config
        self.optimizer = AdamWBF16(
            [{"params": list(layer.parameters()), "param_names": list(dict(layer.named_parameters()))}],
            lr=0.01,
            use_triton=False,
        )
        self.state = SimpleNamespace(global_step=0)
        self.accelerator = SimpleNamespace(sync_gradients=False)
        self._pp_runner = None
        self._accumulate_unmasked_output_tokens = lambda local_count: None
        self._extract_output_token_count = lambda inputs: 0
        self._accumulate_attention_flops = lambda inputs: None
        self._warn_once_on_thin_memory_margin = lambda: None
        self._set_window_end = lambda is_last: None
        self._finish_fsdp2_backward = lambda model: None
        self.card_gib = card_gib
        self.dtype = dtype

    def _ep_layers(self):
        return [self.layer]

    def compute_loss(self, model, inputs):
        return model(inputs["hidden"], inputs["ids"], inputs["weights"]).float().square().mean()

    def _declared_forward_tokens(self):
        return TOKENS

    def _expert_placement_reading(self, layers):
        return MemoryReading(
            total=self.card_gib * GIB,
            peak_reserved=34 * GIB,
            external=GIB,
            static=10 * GIB,
            exchange=4 * max(p.nbytes for _, p in self.layer.expert_named_params()),
            tokens_seen=self._ep_placement_tokens_seen,
            tokens_declared=self._declared_forward_tokens(),
        )

    def routes(self, step, micro, tokens=TOKENS, hot=True):
        generator = torch.Generator().manual_seed(100 * step + 10 * dist.get_rank() + micro)
        scores = torch.rand(tokens, E, generator=generator) + (_HOT if hot else 0.0)
        weights, ids = scores.topk(K, dim=-1)
        return ids, (weights / weights.sum(-1, keepdim=True)).to(self.dtype)

    def step(self, step, micro, *, tokens=TOKENS, ids=None, hot=True):
        self.state.global_step = step
        rng = torch.Generator().manual_seed(7 * step + 3 * dist.get_rank() + micro)
        routed, weights = self.routes(step, micro, tokens, hot)
        x = torch.randn(tokens, H, generator=rng, dtype=self.dtype).requires_grad_()
        weights = weights.requires_grad_()
        inputs = {
            "input_ids": torch.zeros(1, tokens, dtype=torch.long),
            "hidden": x,
            "ids": routed if ids is None else ids.expand(tokens, K).contiguous(),
            "weights": weights,
        }
        loss = self.training_step(self.layer, inputs)
        return loss, x.grad, weights.grad

    def update(self):
        self.optimizer.step()
        self.optimizer.zero_grad()


def _layer(experts, warmup, *, lazy=False):
    cfg = EPConfig(ep_size=WORLD, stage_world_size=WORLD, nvlink_domain_size=WORLD, experts_fsdp_managed=False)
    cfg.finalize_expert_assignment(E)
    cfg.warmup_placement_steps = warmup
    with (
        patch("halo.distributed.expert_parallel.moe_layer.layer.DeepEPDispatcher", _DeepEPShape),
        patch("halo.distributed.expert_parallel.config.supports_grouped_mm", return_value=True),
        patch.object(EPGemma4MoELayer, "_install_gradient_sync_hooks"),
    ):
        return EPGemma4MoELayer(experts, cfg, weights_already_sharded=lazy)


def _experts(dtype):
    torch.manual_seed(21)
    experts = _gemma4_experts().to(dtype)
    for parameter in experts.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return experts


def _pair(dtype=torch.float32, *, card_gib=141, placed_warmup=WARMUP):
    """A contiguous trainer that never places and one that fits after the warm-up, off the same drawn weights."""
    experts = _experts(dtype)
    base = _Trainer(_layer(copy.deepcopy(experts), 0), dtype=dtype)
    base._ep_placement_finalized = True
    return base, _Trainer(_layer(experts, placed_warmup), card_gib=card_gib, dtype=dtype)


def _canonical(trainer, tensor):
    """The gathered tensor with expert ``i`` at row ``i``, whatever the layout it sits in."""
    gathered = _gather(tensor)
    placement = trainer.layer._placement
    return gathered if placement is None else gathered[placement.canonical_order()]


def _assert_experts_match(base, placed, *, grads=False, state=False, exact=False):
    rtol, atol = (0, 0) if exact else (_FP32["rtol"], _FP32["atol"])
    for (name, p), (_, q) in zip(base.layer.expert_named_params(), placed.layer.expert_named_params(), strict=True):
        if state:
            for key, value in base.optimizer.state[p].items():
                other = placed.optimizer.state[q][key]
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(
                        _gather(value), _canonical(placed, other), rtol=rtol, atol=atol, msg=f"{name}.{key}"
                    )
                else:
                    assert value == other, (name, key)
        elif grads:
            # A rank that received nothing leaves a bank without a gradient, which is a zero one.
            def grad_of(tensor):
                return torch.zeros_like(tensor) if tensor.grad is None else tensor.grad

            torch.testing.assert_close(
                _gather(grad_of(p)), _canonical(placed, grad_of(q)), rtol=rtol, atol=atol, msg=name
            )
        else:
            torch.testing.assert_close(_gather(p), _canonical(placed, q), rtol=rtol, atol=atol, msg=name)


def _both(base, placed, step, micro, **kw):
    expected, dx, dw = base.step(step, micro, **kw)
    actual, dy, dv = placed.step(step, micro, **kw)
    torch.testing.assert_close(actual, expected, **_FP32, msg=f"loss at step {step + 1}")
    torch.testing.assert_close(dy, dx, **_FP32)
    torch.testing.assert_close(dv, dw, **_FP32)


# --- scenarios, each run on both ranks -------------------------------------------------------------------------------


def _training(_directory):
    """Eight steps of two micro batches: through the warm-up the two trainers are the same program, at step 4 one
    fits and moves, and from then on its loss, input and routed weight gradients, expert gradients and, after every
    update, expert weights and AdamW state equal the contiguous run's within the sum order band."""
    base, placed = _pair()
    original = dict(placed.layer.named_parameters())
    for step in range(8):
        if step == WARMUP:
            assert placed.layer._placement is None
        for micro in range(2):
            _both(base, placed, step, micro)
            if step >= WARMUP:
                assert placed.layer._placement is not None, "the fit did not run at the first step past the window"
        _assert_experts_match(base, placed, grads=True)
        base.update()
        placed.update()
        _assert_experts_match(base, placed)
    table = placed.layer._placement
    slots = table.slot_ids(torch.arange(E))
    assert table.row() != tuple(range(E)), "the fit left every expert where it was"
    assert all(slots[expert] % (E // WORLD) == expert % (E // WORLD) for expert in range(E)), "an expert left its row"
    assert placed.layer._placement_loads is None and placed.layer.ep_config.warmup_placement_steps == 0
    assert all(original[name] is p for name, p in placed.layer.named_parameters()), "a parameter changed identity"
    _assert_experts_match(base, placed, state=True)


def _bf16_updates(directory):
    """The one difference that is not a sum order: ``AdamWBF16`` rounds a bf16 weight stochastically with noise keyed by
    the element's offset in its local shard, so a moved expert draws other noise, and the bf16 sums of a different
    grouping hand Adam gradients that differ in their last bit, which flips an update where a gradient is near zero
    (Adam's first steps move an element by about its learning rate, whatever the gradient's size). Measured here as
    the rms gap between the two runs' weights against how far the contiguous run's weights moved."""
    base, placed = _pair(torch.bfloat16)
    start = [p.detach().clone() for _, p in base.layer.expert_named_params()]
    for step in range(WARMUP + 3):
        for micro in range(2):
            base.step(step, micro)
            placed.step(step, micro)
        base.update()
        placed.update()
    assert placed.layer._placement is not None
    gap = moved = count = flips = 0.0
    for first, (_, p), (_, q) in zip(
        start, base.layer.expert_named_params(), placed.layer.expert_named_params(), strict=True
    ):
        first = _gather(first).float()
        want, got = _gather(p).float(), _canonical(placed, q).float()
        gap += ((got - want) ** 2).sum().item()
        moved += ((want - first) ** 2).sum().item()
        count += want.numel()
        flips += ((got - want).abs() > 0.01).sum().item()
    ratio = (gap / moved) ** 0.5
    if dist.get_rank() == 0:
        print(f"PLACEMENT_BF16 rms gap over rms move={ratio:.4f} elements off by over lr={flips / count:.5f}")
    assert ratio < 0.25, f"the placed bf16 weights are {ratio:.3f} of their own move away from the contiguous run's"


def _checkpoint(directory):
    """The saved experts read as the contiguous run's: the gathered export, the per rank shard, the canonical optimizer
    rows (and back), and a resumed run that starts contiguous with the same weights and state."""
    base, placed = _pair(torch.bfloat16)
    for step in range(WARMUP):
        base.step(step, 0)
        placed.step(step, 0)
        base.update()
        placed.update()
    placed.step(WARMUP, 0)
    base.optimizer.zero_grad()
    placed.optimizer.zero_grad()
    assert placed.layer._placement is not None
    expected = base.layer.gather_layer_state_dict("moe")
    saved = placed.layer.gather_layer_state_dict("moe")
    path = Path(directory) / f"model-{dist.get_rank()}.safetensors"
    save_file(saved, path)
    reloaded = load_file(path)
    for key in expected:
        torch.testing.assert_close(reloaded[key], expected[key], rtol=0, atol=0, msg=key)

    rank = dist.get_rank()
    shard = _rank_shard(
        torch.nn.ModuleDict({"moe": placed.layer}), [("moe", placed.layer)], rank, keep_live_dtype=True
    )
    for name, param in base.layer.expert_named_params():
        torch.testing.assert_close(shard[f"moe.{name}{EP_SHARD_KEY_INFIX}{rank}"], param, rtol=0, atol=0)

    _assert_experts_match(base, placed, state=True, exact=True)
    with placed._canonical_expert_optimizer():
        for (_, p), (_, q) in zip(base.layer.expert_named_params(), placed.layer.expert_named_params(), strict=True):
            for key, value in base.optimizer.state[p].items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(placed.optimizer.state[q][key], value, rtol=0, atol=0)
        opt_path = Path(directory) / f"optimizer-{rank}.pt"
        torch.save(placed.optimizer.state_dict(), opt_path)
    _assert_experts_match(base, placed, state=True, exact=True)

    resumed_experts = _experts(torch.bfloat16)
    for key, tensor in reloaded.items():
        setattr(resumed_experts, key.removeprefix("moe."), torch.nn.Parameter(tensor.chunk(WORLD)[rank].clone()))
    resumed = _Trainer(_layer(resumed_experts, WARMUP, lazy=True), dtype=torch.bfloat16)
    resumed.optimizer.load_state_dict(torch.load(opt_path, weights_only=True))
    _assert_experts_match(base, resumed, state=True, exact=True)
    expected_loss, expected_dx, expected_dw = base.step(WARMUP, 0)
    actual_loss, actual_dx, actual_dw = resumed.step(WARMUP, 0)
    assert resumed.layer._placement is None, "a resumed run starts contiguous"
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(actual_dx, expected_dx, rtol=0, atol=0)
    torch.testing.assert_close(actual_dw, expected_dw, rtol=0, atol=0)


def _short_and_odd_inputs(_directory):
    """After the move: a 1 token forward, an odd count, a longer one than the warm-up saw, and routes that all land on
    one expert (a rank that receives nothing), none of which breaks the layer or its gradients. No optimizer step
    follows the move here: a rank that receives no token for a layer leaves that bank without a gradient, and
    AdamWBF16 then skips the whole bank, which holds other experts once they are placed."""
    base, placed = _pair()
    for step in range(WARMUP):
        base.step(step, 0)
        placed.step(step, 0)
        base.update()
        placed.update()
    step = WARMUP
    for tokens in (1, 3, 7, TOKENS, 2 * TOKENS):
        _both(base, placed, step, 0, tokens=tokens)
        assert placed.layer._placement is not None
        _assert_experts_match(base, placed, grads=True)
        base.optimizer.zero_grad()
        placed.optimizer.zero_grad()
        step += 1
    _both(base, placed, step, 0, ids=torch.tensor([0, 0, 0]))
    _assert_experts_match(base, placed, grads=True)


def _empty_receive(_directory):
    """After the move every route goes to expert 0, so one rank receives nothing at all: that rank still joins every
    collective and its gradients equal the contiguous run's (a zero)."""
    base, placed = _pair()
    for step in range(WARMUP):
        base.step(step, 0)
        placed.step(step, 0)
        base.update()
        placed.update()
    for step in range(WARMUP, WARMUP + 3):
        ids = None if step == WARMUP else torch.tensor([0, 0, 0])
        _both(base, placed, step, 0, ids=ids)
        _assert_experts_match(base, placed, grads=True)
        base.optimizer.zero_grad()
        placed.optimizer.zero_grad()
    assert placed.layer._placement is not None


class _Records(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def _one_rank_refuses(_directory):
    """Rank 1's card cannot hold the plan: both ranks keep the contiguous layout, nothing moves, the outputs stay
    bit equal to the contiguous run, and rank 0 logs one warning."""
    base, placed = _pair()
    placed.card_gib = 30 if dist.get_rank() == 1 else 141
    records = _Records()
    logging.getLogger("halo.trainers.parallelism.expert_placement").addHandler(records)
    params = dict(placed.layer.named_parameters())
    for step in range(WARMUP + 3):
        for micro in range(2):
            expected, dx, dw = base.step(step, micro)
            actual, dy, dv = placed.step(step, micro)
            for got, want in ((actual, expected), (dy, dx), (dv, dw)):
                torch.testing.assert_close(got, want, rtol=0, atol=0)
        _assert_experts_match(base, placed, grads=True, exact=True)
        base.update()
        placed.update()
        if step >= WARMUP:
            assert placed.layer._placement is None
            assert placed.layer._placement_loads is None
            assert placed.layer.ep_config.warmup_placement_steps == 0
        else:
            assert placed.layer._placement_loads is not None
    for name, param in placed.layer.named_parameters():
        assert param is params[name]
        torch.testing.assert_close(param, base.layer.get_parameter(name), rtol=0, atol=0)
    _assert_experts_match(base, placed, state=True, exact=True)
    warnings = [r for r in records.records if r.levelno >= logging.WARNING]
    if dist.get_rank() == 0:
        assert len(warnings) == 1 and "refused" in warnings[0].getMessage() and "rank 1" in warnings[0].getMessage()
    else:
        assert not warnings


def _a_held_gradient_refuses(_directory):
    """A gradient still held at the fit step is a rank local blocker: it is named, and nothing moves anywhere."""
    base, placed = _pair()
    records = _Records()
    logging.getLogger("halo.trainers.parallelism.expert_placement").addHandler(records)
    for step in range(WARMUP):
        base.step(step, 0)
        placed.step(step, 0)
        base.update()
        placed.update()
    if dist.get_rank() == 1:
        for _, param in placed.layer.expert_named_params():
            param.grad = torch.zeros_like(param)
    placed.step(WARMUP, 0)
    assert placed.layer._placement is None
    if dist.get_rank() == 0:
        warnings = [r.getMessage() for r in records.records if r.levelno >= logging.WARNING]
        assert len(warnings) == 1 and "holds a gradient" in warnings[0], warnings


def _dtensor_experts_refuse(_directory):
    """Experts an FSDP2 wrap left as DTensors are not plain rows: the layer says so before anything moves."""
    _, placed = _pair()
    mesh = init_device_mesh("cpu", (WORLD,))
    name, param = placed.layer.expert_named_params()[0]
    sharded = torch.nn.Parameter(distribute_tensor(_gather(param), mesh, [Shard(0)]))
    setattr(placed.layer, name, sharded)
    assert "plain tensor" in placed.layer.expert_rows_to_move(None)[2]


def _probe_agrees(_directory):
    """With the probe on, the loss of the fit step's own batch before the move equals the one after to the sum order, and
    rank 0 logs both."""
    base, placed = _pair()
    records = _Records()
    log = logging.getLogger("halo.trainers.parallelism.expert_placement")
    log.addHandler(records)
    log.setLevel(logging.INFO)
    with patch.dict("os.environ", {"HALO_EP_PLACEMENT_PROBE": "1"}):
        for step in range(WARMUP + 1):
            base.step(step, 0)
            placed.step(step, 0)
            base.update()
            placed.update()
    assert placed.layer._placement is not None
    if dist.get_rank() == 0:
        lines = [r.getMessage() for r in records.records if "probe" in r.getMessage()]
        assert len(lines) == 1, lines
        difference = float(lines[0].rsplit("difference ", 1)[1].rstrip("."))
        assert difference < 1e-5, lines


def _probe_agrees_bf16(_directory):
    """The probe on bf16, the dtype the head runs: the move changes only the grouping of a token's expert sum, so
    the fit step's loss before and after differs by the bf16 regroup size (about 1e-4, at most 1e-3), never near
    the 1e-1 a mis mapped row, a dropped row or a wrong optimizer row would read on the spot."""
    base, placed = _pair(torch.bfloat16)
    records = _Records()
    log = logging.getLogger("halo.trainers.parallelism.expert_placement")
    log.addHandler(records)
    log.setLevel(logging.INFO)
    with patch.dict("os.environ", {"HALO_EP_PLACEMENT_PROBE": "1"}):
        for step in range(WARMUP + 1):
            base.step(step, 0)
            placed.step(step, 0)
            base.update()
            placed.update()
    assert placed.layer._placement is not None
    if dist.get_rank() == 0:
        lines = [r.getMessage() for r in records.records if "probe" in r.getMessage()]
        assert len(lines) == 1, lines
        difference = float(lines[0].rsplit("difference ", 1)[1].rstrip("."))
        print(f"PLACEMENT_PROBE_BF16 loss before and after the move, relative difference {difference:.2e}")
        assert difference < 1e-3, lines


def _bf16_first_placed_update(_directory):
    """K4, the stochastic rounding noise the move carries: one bf16 ``AdamWBF16`` step on CPU, contiguous against
    the keeping rows fit and against the reversed fit as the negative control. After the move both trainers step on
    the same canonical gradients, so only the layout differs: the keeping rows fit keeps every expert's noise key
    (the element's offset in its local shard) and moves the optimizer rows with it, so the first placed update is
    the contiguous run's bit for bit; the reversed fit moves the noise, so its weights differ, within the learning
    rate and a few percent of the distance the warm-up moved the weights."""
    for fit_name, fitter in (("keeping rows", layer_module.place_keeping_rows), ("reversed", _reversed_row)):
        base, placed = _pair(torch.bfloat16)
        start = [p.detach().clone() for _, p in base.layer.expert_named_params()]
        for step in range(WARMUP):
            base.step(step, 0)
            placed.step(step, 0)
            base.update()
            placed.update()
        with patch.object(layer_module, "place_keeping_rows", fitter):
            placed.step(WARMUP, 0)
        assert placed.layer._placement is not None
        placement = placed.layer._placement
        assert placement.row() != tuple(range(E)), "the fit left every expert where it was"
        base.optimizer.zero_grad()
        placed.optimizer.zero_grad()
        rank, per = dist.get_rank(), E // WORLD
        for index, ((_name, p), (_, q)) in enumerate(
            zip(base.layer.expert_named_params(), placed.layer.expert_named_params(), strict=True)
        ):
            generator = torch.Generator().manual_seed(100 + index)
            full = torch.randn(E, *p.shape[1:], generator=generator, dtype=p.dtype)
            p.grad = full[rank * per : (rank + 1) * per].clone()
            q.grad = full[torch.tensor(placement.row()[rank * per : (rank + 1) * per])].clone()
        base.update()
        placed.update()
        # Expert indexed, as the fit moves experts across the rank boundary: a rank's placed block can hold an
        # expert the contiguous run keeps on its partner.
        bit_equal, gap, moved, worst = True, 0.0, 0.0, 0.0
        for (_, p), (_, q), first in zip(
            base.layer.expert_named_params(), placed.layer.expert_named_params(), start, strict=True
        ):
            reference, actual = _gather(p), _canonical(placed, q)
            difference = actual.float() - reference.float()
            bit_equal = bit_equal and torch.equal(actual, reference)
            gap += difference.square().sum().item()
            moved += (reference.float() - _gather(first).float()).square().sum().item()
            worst = max(worst, difference.abs().max().item())
        lr = base.optimizer.param_groups[0]["lr"]
        if dist.get_rank() == 0:
            print(
                f"PLACEMENT_FIRST_UPDATE {fit_name} fit: bit equal {bit_equal}, max abs difference {worst:.3e} "
                f"of lr {lr}, rms gap over rms move {(gap / moved) ** 0.5:.4f}"
            )
        if fitter is layer_module.place_keeping_rows:
            assert bit_equal, "the keeping rows fit moved the rounding noise or an optimizer row"
        else:
            assert not bit_equal, "the reversed fit kept every noise key: the negative control is vacuous"
            assert worst <= lr, "a moved noise key changed an element by more than one learning rate step"
            assert (gap / moved) ** 0.5 < 0.25, "the reversed arm's gap is not the known by design size"


def _off_means_off(_directory):
    """The default: no counting, no collective, no table, whatever the trainer does."""
    experts = _experts(torch.float32)
    trainer = _Trainer(_layer(experts, 0))
    for step in range(6):
        trainer.step(step, 0)
        trainer.update()
    assert trainer.layer._placement is None and trainer.layer._placement_loads is None
    assert not trainer._ep_placement_finalized and trainer._ep_placement_fit_at is None


def _worker(rank, rendezvous, scenario):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=WORLD, init_method=f"file://{rendezvous}", timeout=timedelta(seconds=30)
    )
    try:
        with patch.object(EPGemma4MoELayer, "_grouped_mm", _cpu_grouped_mm):
            scenario(rendezvous.parent)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "scenario",
    [
        _training,
        _bf16_updates,
        _checkpoint,
        _short_and_odd_inputs,
        _empty_receive,
        _one_rank_refuses,
        _a_held_gradient_refuses,
        _probe_agrees,
        _probe_agrees_bf16,
        _bf16_first_placed_update,
        _dtensor_experts_refuse,
        _off_means_off,
    ],
    ids=lambda run: run.__name__.strip("_"),
)
def test_gemma_placement_training(tmp_path, scenario):
    spawn(_worker, args=(tmp_path / "rendezvous", scenario), nprocs=WORLD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
