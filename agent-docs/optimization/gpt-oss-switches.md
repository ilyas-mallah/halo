# gpt-oss switches

The final head candidate carries every gpt-oss step time lever as an environment variable, with the measured winners as the
defaults, so one pinned commit still runs every control arm of a Modal 8x H200 pair by changing the run line's env only. The kit
passes the run line's env to both sides and the base commit ignores it.

Every row is read when the code runs, so a value is set on the run line. The manifest run line sets only the placement window:
`HALO_EP_PLACEMENT_WARMUP=4 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 8192x2`.
A control arm turns one default off, for example `HALO_EP_PLACEMENT_FIT=greedy` or `HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR=0`.
Each variable's row in the [configuration reference](../reference/configuration-reference.md) is the catalogue entry.

## Switches

| Env | Values | Default | Lever | What an arm sets |
| --- | --- | --- | --- | --- |
| `HALO_EP_PLACEMENT_WARMUP` | `0` or a step count | `0` (off) | expert placement, shipped in the head | `4` on every placement arm, the manifest run line |
| `HALO_EP_PLACEMENT_FIT` | `greedy`, `lpt` | `lpt` | LPT with the rank load carried across layers | `greedy` for the control |
| `HALO_EP_PLACEMENT_GATE_CREDIT_GIB_PER_1K` | float, GiB per 1,024 tokens a rank | `0` (extra, on top of the measured credits) | lets the placement memory gate admit a point once a lever freed memory it cannot price | a probe arm only |
| `HALO_EP_RECOMPUTE_EXPERT_ACT` | `auto`, `0`, `1` | `auto` (on at the placement step where the gate needs the credit, off elsewhere) | GLU plus down projection as one autograd Function, saves the two GLU halves | `1` or `0` for a control |
| `HALO_EP_RECOMPUTE_AUTO_MARGIN_GIB` | float, GiB | `5` | the room `auto` asks of the gate before it leaves the recompute off | `0` for the literal refusal rule |
| `HALO_EP_LAYOUT` | `ep8`, `auto`, `ep1`, `ep1z3` | `ep8` (the config's layout) | expert layout chosen per point, experts FSDP sharded at EP1 | `ep1`, `ep1z3`, `auto` |
| `HALO_LOSS_ROWS_GATHER` | `auto`, `0`, `1` | `auto` (the shipped gather, now logged on rank 0) | supervised rows gather before the fused head | `0` for the no gather diagnostic arm, `1` to raise where the gather cannot apply |
| `HALO_ADAMW_BF16_HOPPER_MULTI_TENSOR` | unset, `0`, `1` | unset (many tensors a launch on sm_90) | many tensors per AdamW launch on Hopper | `0` for the control |
| `HALO_ADAMW_BF16_MULTI_TENSOR` | unset, `0` | unset | `0` steps one tensor per launch on every GPU, Blackwell too | not used by an arm |
| `HALO_EP_SLOT_TABLE_CACHE` | unset, `0`, `1` | unset (copy on every `slot_ids` call, the head) | copy the placement slot table to each device once | `1` |
| `HALO_EP_QUACK_GEMM` | `auto`, `hybrid`, `off` | `auto` (quack on Hopper where it imports at 0.6.4 and every rank warms it) | expert FFN on quack 0.6.4 varlen GEMMs, gate and up bias, clamp and GLU fused in the forward epilogue | `off` for the control (the stock expert GEMMs) |
| `HALO_EP_QUACK_RECOMPUTE` | `0`, `1` | `1` | the quack hybrid layer runs with the expert activation recompute where it is on | `0` for the control (recompute takes the layer, quack off) |
| `HALO_EP_FOLD_EXPERT_BIAS` | `0`, `1` | off (in the head) | expert bias folded into the packed GLU and the unpermute | `1` |
| `PYTORCH_CUDA_ALLOC_CONF` | `expandable_segments:True` | unset | allocator setting on both sides, no code | the allocator arm only |

Notes on the rows.

- Gate credits: the gate's line subtracts 0.51 GiB per 1,024 tokens a rank when the fit is `lpt` and 0.405 when the recompute is on, 80 percent of the 8192x2 measurements (93.6, 83.4 and 75.3 GiB peak allocated, Modal pair `20261205-062834-gptoss-lab-pair`). A refusal keeps the stock layout and no recompute.
- `HALO_EP_RECOMPUTE_EXPERT_ACT=auto` needs `HALO_EP_PLACEMENT_WARMUP` above 0: the decision is made at the placement step, rank 0 logs it at WARNING with the reason, and the layers warm their expert kernels again through the new path.
- `HALO_EP_LAYOUT=auto` needs no launch of its own: at each point it resolves to a layout another arm ran, and rank 0 logs `EP layout (HALO_EP_LAYOUT=auto): ...`. The selector is off by default (`ep8`).
- `HALO_EP_LAYOUT=ep1` and `ep1z3` run without placement: placement skips a layer at `ep_size` 1, so `HALO_EP_PLACEMENT_WARMUP=4` stays on the run line for every side as in the layout report.
- Hopper AdamW: `(9, 0)` is in the capability set and the lift is on. A many tensor launch that raises logs a warning and steps single from then on.
- `HALO_EP_SLOT_TABLE_CACHE` and the layer graph decision function come from `gptoss-host-bound`. The layer graph module (`halo/runtime/layer_graphs.py`) is not wired into any layer and has no switch.
- `HALO_EP_QUACK_GEMM=hybrid` and the recompute: the hybrid layer runs with the recompute (`HALO_EP_QUACK_RECOMPUTE`, default 1). It drops the GLU output after the down GEMM, saves the preactivation and recomputes the GLU in backward before the down weight gradient, so the recompute's gate credit holds. `HALO_EP_QUACK_RECOMPUTE=0` is the control arm: the recompute takes the layer and the hybrid path stays off on every rank with a WARNING. The hybrid layer holds its own interleaved weight copy (132.7 MB a layer, 3.19 GB over 24 layers): the placement gate adds it whole to its head line while the path is active and adds nothing when it is off.
- `HALO_EP_QUACK_GEMM=auto` (default) needs a warm quack at the first forward of each layer, which is before the kit's window (it starts at step 6): the first rank of a node compiles under quack's file lock into `QUACK_CACHE_DIR` (about 9 to 10 s cold), the others load the cache, three agreed rounds. Quack missing or another version than 0.6.4 on a Hopper device, or a failed compile on any rank, logs one ERROR (`FELL BACK`) from rank 0 and every rank keeps `F.grouped_mm`. A device that is not Hopper (Blackwell) logs a WARNING and keeps `F.grouped_mm`; the CPU tier logs an INFO. `HALO_EP_QUACK_GEMM=off` turns it off.
- A quack launch that raises in training (a shape the warm-up never ran) logs an ERROR on that rank and runs the default GEMMs for that call and every later one on that rank; the expert GEMMs hold no collective, so the other ranks do not wait. A raise in backward is not caught. Rows equal to the local expert count, or to twice the expert width (5,760 at gpt-oss), take a plain GEMM with the bias in place of the fused epilogue (quack 0.6.4 cannot take the bias operand there).
- Memory with the quack path (measured, HF `h200x8` pair ``): peak allocated +2.17 GiB at 8192x2 and +3.25 GiB at 4096x5 over the twin; the gate line adds 2.97 GiB while the layers are active.
- `HALO_LOSS_ROWS_GATHER=auto` is the head's behaviour plus one log line per call site.

## Not in this branch

| Branch | Why |
| --- | --- |
| `gptoss-hopper-adamw` 497447a2 | the same patch as `5cb6a208` on `gptoss-host-bound`, taken through that merge |
| `gptoss-ep8-copies`, `kh1-gptoss`, `gptoss-producer-pad` | not asked for |
