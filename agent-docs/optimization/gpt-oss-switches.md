# gpt-oss lab switches

The branch `gptoss-lab` carries every gpt-oss step time lever as an environment variable, so one pinned commit runs every arm of a
Modal 8x H200 pair by changing the run line's env only. With no variable set it behaves as `gptoss-placement-margin` 6997830c1 plus
the hidden point fixes and the loud log lines. The kit passes the run line's env to both sides and the base commit ignores it.

Every row is read when the code runs, so a value is set on the run line:
`HALO_EP_PLACEMENT_WARMUP=4 HALO_EP_PLACEMENT_FIT=lpt python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 8192x2`.
Each variable's row in the [configuration reference](../reference/configuration-reference.md) is the catalogue entry.

## Switches

| Env | Values | Default | Lever | What an arm sets |
| --- | --- | --- | --- | --- |
| `HALO_EP_PLACEMENT_WARMUP` | `0` or a step count | `0` (off) | expert placement, shipped in the head | `4` on every placement arm, the manifest run line |
| `HALO_EP_PLACEMENT_FIT` | `greedy`, `lpt` | `greedy` here (the head's fit; `lpt` is the default on `gptoss-placement-lpt`) | LPT with the rank load carried across layers | `lpt` |
| `HALO_EP_PLACEMENT_GATE_CREDIT_GIB_PER_1K` | float, GiB per 1,024 tokens a rank | `0` (the gate as shipped) | lets the placement memory gate admit a point once a lever freed memory it cannot price | LPT and recompute arms at 4096x5 only |
| `HALO_EP_RECOMPUTE_EXPERT_ACT` | `0`, `1` | off | GLU plus down projection as one autograd Function, saves the two GLU halves | `1` |
| `HALO_EP_LAYOUT` | `ep8`, `auto`, `ep1`, `ep1z3` | `ep8` (the config's layout) | expert layout chosen per point, experts FSDP sharded at EP1 | `ep1`, `ep1z3`, `auto` |
| `HALO_LOSS_ROWS_GATHER` | `auto`, `0`, `1` | `auto` (the shipped gather, now logged on rank 0) | supervised rows gather before the fused head | `0` for the no gather diagnostic arm, `1` to raise where the gather cannot apply |
| `HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR` | unset, `1` | unset (one tensor a launch on sm_90, the head) | many tensors per AdamW launch on Hopper | `1` |
| `HALO_ADAMW_BF16_MULTI_TENSOR` | unset, `0` | unset | `0` steps one tensor per launch on every GPU, Blackwell too | not used by an arm |
| `HALO_EP_SLOT_TABLE_CACHE` | unset, `0`, `1` | unset (copy on every `slot_ids` call, the head) | copy the placement slot table to each device once | `1` |
| `HALO_EP_FOLD_EXPERT_BIAS` | `0`, `1` | off (in the head) | expert bias folded into the packed GLU and the unpermute | `1` |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | unset | allocator setting on both sides, no code | the allocator arm only |

Notes on the rows.

- `HALO_EP_PLACEMENT_FIT`: on `gptoss-placement-lpt` the default is `lpt`. On the lab branch it is `greedy`, so the control arm is the old head and an arm sets `lpt`.
- `HALO_EP_PLACEMENT_GATE_CREDIT_GIB_PER_1K`: new on the lab branch, 0 unless set. The gate's own LPT constant stays 0.0. An arm sets it only to read what a rank holds at a point the gate refuses (4096x5: margin about 3 to 6.6 GiB short), the placed peak and the loss decide whether the number is real.
- `HALO_EP_LAYOUT=auto` needs no launch of its own: at each point it resolves to a layout another arm ran, and rank 0 logs `EP layout (HALO_EP_LAYOUT=auto): ...`.
- `HALO_EP_LAYOUT=ep1` and `ep1z3` run without placement: placement skips a layer at `ep_size` 1, so `HALO_EP_PLACEMENT_WARMUP=4` stays on the run line for every side as in the layout report.
- Hopper AdamW: the lift is in the code (`(9, 0)` joins the capability set) behind `HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR=1`. A many tensor launch that raises logs a warning and steps single from then on.
- `HALO_EP_SLOT_TABLE_CACHE` and the layer graph decision function come from `gptoss-host-bound`. The layer graph module (`halo/runtime/layer_graphs.py`) is not wired into any layer and has no switch.
- `HALO_LOSS_ROWS_GATHER=auto` is the head's behaviour plus one log line per call site.

## Not in the lab branch

| Branch | Why |
| --- | --- |
| `gptoss-quack-hybrid` | local only (worktree `/gptoss-quack2`), not on origin, no push result |
| `gptoss-hopper-adamw` 497447a2 | the same patch as `5cb6a208` on `gptoss-host-bound`, taken through that merge |
| `gptoss-ep8-copies`, `kh1-gptoss`, `gptoss-producer-pad` | not asked for |
