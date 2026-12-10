# Loss mean of the head: inputs, arithmetic and pass probability

The kit's loss mean check (`scripts/benchmarks/reference/judging.py`, `check_loss_mean`) takes each launch's mean loss over steps 2 to the last and compares the two sides' averages: allowed = max(0.005 x |base mean|, k x s x sqrt(2 / n)), with s = sqrt((variance of the base launch means + variance of the head launch means) / 2), k = 4.55 for n = 3 launches a side. The early test has 2 launches a side (a warm-up and a measured launch each, `competition/results/early-test/`), so s comes from two launch means a side and the band for n = 3 is a projection, not a kit run. The per-step losses are in `early-test/steps.json`.

| | Value |
| --- | --: |
| Base launch means (L1, L2) | -0.151427, -0.152898 |
| Head launch means (L0, L3) | -0.148028, -0.150406 |
| Base mean / head mean | -0.152163 / -0.149217 |
| s (2 degrees of freedom) | 0.001398 |
| allowed = 4.55 x s x sqrt(2/3) (the floor 0.005 x 0.152163 = 0.000761 is smaller) | 0.005194 |
| gap | 0.002946 |
| margin, gap divided by allowed | 0.567 |

## Pass probability

P(pass) = Phi((a - g) / d) - Phi((-a - g) / d), with a the allowed value, g the observed gap and Phi the normal distribution function. `competition/results/loss_mean_check.py` computes every figure below from `early-test/result.json`.

| Case | Gap taken as exact: d = s sqrt(2/3) | Standard deviation taken as known: d = s sqrt(1 + 2/3) | Standard deviation uncertain |
| --- | --: | --: | --: |
| Liger kernels on (L0, L3 against L1, L2), gap 0.002946 | 0.976 | 0.894 | 0.783 |
| Liger kernels off (L4 alone against L1, L2), gap 0.000742, margin 0.143, 3.081x | 0.99995 | 0.983 | 0.924 |

- Standard deviation known: the true standard deviation is taken to be s, and the observed gap adds its own spread (1 + 2/3 in units of the variance: 2 head and 2 base launches, then the judge's 3 and 3).
- Standard deviation uncertain: s is a 2 degree of freedom estimate (the true variance is 2 s^2 / chi-square(2)), the judge's own s is a 4 degree of freedom estimate whose sampling moves the allowed band, and the floor is kept. The figure averages over 2,000,000 draws (seed in the script), accurate to about 0.001.
- The Liger-off row has one head launch, so the observed gap carries 1.5 variances in place of 1 (one head launch against two base launches): d = s sqrt(1.5 + 2/3). With the Liger-on spread (1 + 2/3) the same gap reads 0.993 known and 0.944 uncertain.
- The probabilities are about the loss mean check alone. The kit's other checks (batch digests, step 1 loss, finite losses) pass on every launch.
