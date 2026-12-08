# SMPO final1 arms (HF, 2026-12-07): bf16 reduce-scatter, FSDP unit width, rank balance on top of skip + W26 + plan3

An HF Jobs run (h200x8, stage `nemotron-smpo-final1-arms`, attempt 1), COMPLETED, 7 of 7 launches ok, 1,021 s, $12.00 estimate (usage page settles it). Tree `nemo-h6-smpo-final-cand` c4c5c8203, base db5cca3f2, point 4096x4, 100 steps, every arm on the shipping config (`HALO_EP_DEFER_DP_PARAMS=1`, `HALO_SMPO_CHECKPOINT_PLAN=1`), n = 1 per arm, control twice. Digests by the kit driver's compare (all ok, no problems).

| Arm | tokens/s/GPU (kit window, as recorded) | median step s | peak reserved GiB | step 1 loss (gap to ctl) | signals mean gap chosen / rejected |
|---|--:|--:|--:|--:|--|
| ctl | 7,352.4 | 0.4475 | 54.26 | 2.186105 (0) | 0 / 0 |
| ctl-b | 7,384.6 | 0.4459 | 54.26 | 2.186105 (0) | 2.6e-4 / 5.5e-5 |
| bf16 reduce-scatter | 7,353.7 (+0.0%) | 0.4470 | 53.83 | 2.186105 (0) | 1.9e-4 / 2.6e-4 |
| FSDP unit width 4 | 7,400.0 (+0.6%) | 0.4486 | 54.48 | 2.186105 (0) | 1.0e-4 / 1.6e-4 |
| rank balance | 6,181.9 as recorded (-16%) | **0.3412** (-23.8%) | 66.37 | 2.186226 (+1.2e-4) | 7.1e-5 / 1.9e-4 |
| all three | **9,475.2 (+28.9%)** | 0.3387 (-24.3%) | 66.35 | 2.186226 (+1.2e-4) | 6.5e-5 / 1.6e-4 |

Reading:
- bf16 reduce-scatter: no delta (E was 4.3 to 5.2%; the reduce-scatter is hidden behind compute here). Do not ship. FSDP unit width 4: +0.6%, inside the control spread (0.44%): do not ship.
- Rank balance: the median step falls 24% (0.4475 s to 0.3412 s; E was 6 to 12%: the busiest-rank wait was larger than modelled). Digests equal (driver compare), step 1 loss differs by 1.2e-4 (5.5e-5 relative, summation order), signals within the control repeat spread (ctl vs ctl-b 2.6e-4), loss gap max 2.1% of one step against 5.1% for ctl-b vs ctl. The balance-alone rate (-16%) comes from ONE step: step 60 took 22.58 s (control has one 3.78 s step at 92; all3 has a 3.38 s step 60). Excluding that single step, balance alone is 33.1 s against ctl 42.9 s (+30%). Cause: the DeepEP buffer regrow, next section.
- Peak reserved 66.4 GiB with balance (+12 GiB), far from the 131 GiB gate.
- Ship decision: rank balance only (default on in the final head, switch kept for the padded arm of the kit; the bit-identity when off holds by test). A kit-form run of the final head decides the number. n = 1 per arm.

## Cause of the step-60 hitch

The balance arms' run.log shows at step 59/60: "DeepEP arena grew 6912 -> 11520 tokens/rank; the previous arena is retired rather than freed" followed by an ElasticBuffer rebuild (`halo/distributed/expert_parallel/deepep/backends.py` `_ElasticArena.ensure`, sized by `arena_capacity` = needed x `ARENA_HEADROOM` 1.5 in `deepep/capacity.py`). The control arms have the same event later: "grew 10752 -> 16640" at step 91/92 (3.78 s in ctl and ctl-b, a hitch of 8% of the 46.6 s window). Balance alone paid 22.6 s for its rebuild, all-three 3.4 s. A rebuild happens in every process whenever a step needs more tokens/rank than the first build, so the kit's warm-up launch (a separate process) does not cover it and the hitch lands in the judged window on both sides. Not a slow rank, a GC pause or a compile. Fix (built into the final head): size the first arena for the whole run (`HALO_DEEPEP_ARENA_HEADROOM`, SMPO default), bits unchanged (capacity only); E +8% on the control window and the balance arm's 22 s; the final preview shows the step-time series without the spike if it works.
Also from the logs: with rank balance the plan kept 52 of 52 layers (the exact bound fell, so nothing is recomputed), against 16 of 52 without it. The arms do not separate the two effects: no arm ran rank balance with the plan off. The plan's own estimate of the recompute that 52 kept layers remove is at most 67 ms of the 0.341 s step. Peak reserved 66.4 GiB.

## loss_mean exposure

The SMPO row does not judge `loss_mean` (its checks are batch_digests and signals, `rows.yaml:1219-1220`); for the record, with the kit's formula (n = 3, k = 4.55): control launch means 1.39553 and 1.39673 (mean 1.39613), rank-balance arms 1.39526 and 1.39574 (mean 1.39550), gap 0.00063 (0.045%); pooled s about 0.0004 to 0.0005 gives a k s sqrt(2/n) term of 0.0015 to 0.0019, so the 0.5% floor 0.00698 binds: the gap uses 9% of the allowance, P(pass) is about 1 even if it were checked. The signals check (head 100-step mean within the base means widened by max(1.25% of the median, 3x range)): the balance arm's signal mean gaps are 7e-5 and 1.9e-4 relative, 60 to 180 times inside the 1.25% band.
