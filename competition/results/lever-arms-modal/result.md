# Lever arms on Modal: Liger kernels, rank balance with selective checkpoint, forward prefetch

Date: 2026-12-05. Platform: Modal, one app of 8x NVIDIA H200 each. The offline GRPO row `muse-glimmer-30b-offline-grpo-fsdp2` at 4096x8, 100 steps, the kit's measure run once per launch, base `f08583f65e`. The trees are earlier ones than this branch's head; the levers are in the head. These are single launches in one container, not kit blocks.

## `liger-arms-readout.txt`: three launches

Arm A the stock step, arm B the selective checkpoint, arm C the selective checkpoint with the Liger roles. The median step of steps 6 to 100 reads 2.600 s on A, 2.582 s on B and 2.213 s on C: C against A is 2.600 / 2.213 = 1.175, the +17.5 percent of the submission. The selective checkpoint did not run in the measured window of any arm (0 of 95 steps), so B against A reads no effect (rate 0.9948x). A ran first and paid the cold container, so a ratio against it is biased high, as the readout says. Step 1 loss is -0.127398 on A and B and -0.127375 on C; the batch digest is equal on all three. The readout's loss lines compare one launch against one launch (the mean loss over steps 2 to 100 differs by up to 6.8e-03 relative between arms, B against A included, whose step 1 is bit equal); the kit's loss mean check needs several launches a side.

## `rank-balance-prefetch-readout.txt`: four launches

L1 rank balance on and prefetch off (the cold control), L2 rank balance off, L3 forward prefetch on, L4 the control again. Median step 1.703 s (L1), 2.209 s (L2), 1.591 s (L3), 1.704 s (L4). Rank balance: 2.209 / 1.704 = 1.2965, +29.65 percent over the mean of the two controls (1.704 s). Prefetch: 1.704 / 1.591 = 1.0707, +7.07 percent. The controls drift 0.06 percent (L4 over L1). Batch digest and step 1 loss are equal on all four. The checkpoint ran selectively on this tree with the deal on; its own effect is not separable from rank balance's.
