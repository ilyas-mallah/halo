# Base re-pin check: db5cca3f2 -> 12fac07e1 (2026-12-07)

Read-only. One fetched clone of the kit repo and one clone of our branches. All commands run from those two clones.
Ancestry (kit): `git merge-base --is-ancestor` says db5cca3f2 is an ancestor of 12fac07e1 (74 commits between, `git rev-list --count`), and both are ancestors of the tip 4a6c0a604.

## 1. Judging files, db5cca3f2 vs 12fac07e1: no difference
`P` is the list of the kit fingerprint's files: `scripts/benchmarks/reference`, `tests/common/equivalence`, the helpers `tests/common/ports.py` and `tests/common/repo.py`, the initializers of `tests` and `tests/common`, and, tried as well, the helpers `ports.py` and `repo.py` under `scripts/benchmarks` and the initializers of `scripts` and `scripts/benchmarks`.
- `git diff db5cca3f2 12fac07e1 --stat -- $P` -> empty. Same for `12fac07e1 4a6c0a604`, `db5cca3f2 4a6c0a604`, `12fac07e1 d19049546` (all empty).
- `git rev-parse <ref>:scripts/benchmarks/reference` = 09c8f4c1b06a for db5cca3f2, 12fac07e1 and 4a6c0a604 (same tree).
- Existing fingerprint helpers at 12fac07e1 (`git ls-tree`): tests/__init__.py, tests/common/__init__.py, tests/common/equivalence/__init__.py, revisions.py, tests/common/ports.py, tests/common/repo.py. The initializers of `scripts` and `scripts/benchmarks` and a `ports.py` or `repo.py` under `scripts/benchmarks` do not exist at any of the three; the kit's fingerprint rule names `tests/common/ports.py` and `repo.py`, not those.
- Outside the fingerprint, db5..12f does change files: `git diff db5cca3f2 12fac07e1 --stat -- scripts/benchmarks tests/common` = 4 files, +353 -7 (ministral-3 template + license, `length_deal.py`, `script_main.py`). Whole diff `--shortstat`: 151 files, +12,133 -824. None is in the kit fingerprint.

## 2. Our rows: identical on all three
`git show <ref>:scripts/benchmarks/reference/rows.yaml | sha256sum` = dc9b1b2ffb49ab14 at db5cca3f2, 12fac07e1, 4a6c0a604.
`git show <ref>:.../configs/nemotron-3.5-lightning-{sft,smpo,offline-grpo}-ep8.yaml | sha256sum` = 2683b49bcb8b, 4751f7119140, e6a7f63764ce at all three.
Recipes `git diff --stat -- examples/{sft,preference,grpo/offline}/nemotron_h`: empty for db5..12f and 12f..4a6c0a604.
Row entries at 12fac07e1 (rows.yaml lines 322, 1204, 1260; read with `sed`):
- sft-ep8: points `*sweep` (rows.yaml:71 anchor), unit tokens, max_batch_tokens 49152, status ready (steps/checks come from the sweep anchor and the row's config, not restated in the row).
- smpo-ep8: points {seq 4096, batch 4}, steps 100, checks [batch_digests, signals], signals [logps/chosen, logps/rejected].
- offline-grpo-ep8: points {seq 6144, batch 8}, steps 100, checks [batch_digests, step1_loss, loss_mean], unit samples.

## 3. Where db5cca3f2 sits in our branches (`git show <ref>:competition/submission.yaml`, `git grep -c db5cca3f2 <ref>`)
- opt-nemotron-final 8ff3f27df: `competition/submission.yaml:42` `base_commit: "db5cca3f2f529557a50dc9c76d116469dfbbdb32"`; a merge-notes file of that branch (7 lines, not carried by this branch).
- nemo-h6 44d876545: `submission.yaml:58` base_commit; `submission.yaml` 3 hits (lines 58, 94 "base db5cca3f2... gain 1.9450", 247 notes); `competition/SUBMISSION.md` 1 hit (line 26, "6,647.0 on the base db5cca3f2..."); `competition/results/20261204-070836-ab-b300/result.json:12` base_commit; the same merge-notes file (7 lines).
- No file at either ref mentions 12fac07e1 under `competition/` (`git grep 12fac07e1 <ref> -- competition` empty).
- The measured 1.9450 block was run on base db5cca3f2; the kit's rules say to measure again after the base moves (re-measure after re-pin, the judging files are identical so the judge is unchanged).

## 4. Our diff as the judges count it against 12fac07e1 (`git diff --numstat 12fac07e1 <ref> -- halo scripts`, awk sum; `-- tests` likewise)
| ref | contains 12fac07e1? | halo+scripts files, +add -del | tests files, +add -del |
|---|---|---|---|
| opt-nemotron-final 8ff3f27df | NO (merge-base = db5cca3f2) | 87, +3,446 -2,907 | 126, +5,326 -9,305 |
| nemo-h6 44d876545 | yes | 85, +9,230 -656 | 97, +10,647 -571 |
| nemo-h6-smpo-pf 416166b4f | yes (44d is its ancestor) | 89, +9,286 -663 | 98, +10,814 -571 |

For comparison against db5cca3f2: 8ff3f27df 42 files +3,064 -427 (tests 69, +5,025 -415); 44d876545 127 files +11,687 -1,015 (tests 152, +19,491 -826); 416166b4f 131 files +11,743 -1,022 (tests 153, +19,658 -826).
Ancestry: `git merge-base 8ff3f27df 44d876545` = 8ff3f27df (8ff is an ancestor of 44d); `git rev-list --count 12fac07e1..<ref>` = 340 / 697 / 698.

## Verdict
No difference in the judging files, rows, configs or recipes, so the re-pin of 44d876545 and 416166b4f is safe. The only blocker is opt-nemotron-final 8ff3f27df: it does not contain 12fac07e1, so pinning it to 12fac07e1 counts the 74 organizer commits as our deletion (-2,907 / -9,305 lines); it needs the 12fac07e1 merge (or to be rebuilt from 44d876545) before the re-pin.
