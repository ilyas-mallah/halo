#!/usr/bin/env bash
# Fill the S6 GEMM plan table on one H200 and price it. First the cuBLASLt workspace matrix: torch's own time for every
# decoder shape under each workspace value, since the variable is a KiB count read once at handle creation. Then the
# candidate sweep at the workspace that won, keeping only the algorithms that beat torch inside bf16 noise. Writes only
# under OUT, never into the tree, and spends no tokens.
#
#   bash scripts/benchmarks/gemm_plans/run.sh [OUT [DTYPE]]
#
# OUT defaults to $S6_OUT, or /tmp/s6-gemm-plans. DTYPE is bfloat16 (the default) or float8_e4m3fn, the row's scaled
# FP8 matmuls, which then also get a refinement pass over cluster shape, stages, tile and split-K, and a confirmation
# that re-times each shape's best algorithms against torch's, interleaved. Copy workspace-tuned/table.json (FP8:
# final-table.json) over the shipped table only after reading its report.json.
set -euo pipefail

tree_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
out=${1:-${S6_OUT:-/tmp/s6-gemm-plans}}
dtype=${2:-bfloat16}
python=${PYTHON:-python}

cd "$tree_root"
export PYTHONPATH="$tree_root:${PYTHONPATH:-}"
sweep=scripts/benchmarks/gemm_plans/sweep.py
mkdir -p "$out"

# Before any GPU time: read the table the training entry reads, install it on a stand-in model, and print one line with
# both verdicts and the milliseconds each took. A configuration that cannot convert stops the job here, for seconds.
echo "=== selftest, the config the job reads"
"$python" "$sweep" --mode selftest

# An FP8 product the binding computes wrongly would cost the whole sweep, so a seconds-long check goes first and `set -e`
# ends the run on its failure: the scales must be on their own operands and the answer must match torch's.
if [ "$dtype" != bfloat16 ]; then
    echo "=== bring-up, the binding against torch's scaled matmul"
    "$python" scripts/benchmarks/gemm_plans/fp8_probe.py --mode bringup
fi

kibs=$("$python" "$sweep" --mode workspaces --dtype "$dtype")
echo "=== workspace matrix, KiB: $kibs"
for kib in $kibs; do
    echo "--- stock, CUBLASLT_WORKSPACE_SIZE=$kib KiB"
    CUBLASLT_WORKSPACE_SIZE=$kib "$python" "$sweep" --mode stock --dtype "$dtype" --out "$out/stock-w${kib}k"
done

echo
"$python" "$sweep" --mode matrix --dtype "$dtype" --out "$out" | tee "$out/matrix.txt"
winner=$(awk '/^WORKSPACE_KIB /{kib=$2} END{print kib}' "$out/matrix.txt")
if [ -z "${winner:-}" ]; then
    echo "the matrix named no workspace, so there is nothing to tune" >&2
    exit 1
fi

# A bf16 plan is tuned at the workspace torch's own handle then has, so the workspace and the algorithm are one decision.
# An FP8 plan runs in the router's own workspace, so its candidates get the ceiling, and torch's reference product in the
# same process keeps the best workspace the matrix found: the plan has to beat torch at its best.
tuned_kib=$winner
if [ "$dtype" != bfloat16 ]; then
    tuned_kib=65536
fi

echo
echo "=== candidates offered $tuned_kib KiB of workspace, torch's own product at CUBLASLT_WORKSPACE_SIZE=$winner KiB"
CUBLASLT_WORKSPACE_SIZE=$winner "$python" "$sweep" --mode table --dtype "$dtype" \
    --out "$out/workspace-tuned" --workspace-bytes "$((tuned_kib * 1024))"

if [ "$dtype" != bfloat16 ]; then
    echo
    echo "=== refinement of the candidates' configuration, its own process"
    CUBLASLT_WORKSPACE_SIZE=$winner "$python" "$sweep" --mode refine --dtype "$dtype" \
        --out "$out/workspace-tuned" --workspace-bytes "$((tuned_kib * 1024))" || echo "the refinement pass failed, so the candidates' table stands" >&2
    shapes="$out/workspace-tuned/refined/shapes.json"
    [ -f "$shapes" ] || shapes="$out/workspace-tuned/shapes.json"
    echo
    echo "=== confirmation, each shape's best algorithms re-timed against torch's, interleaved"
    "$python" scripts/benchmarks/gemm_plans/fp8_probe.py --mode confirm --shapes "$shapes" \
        --workspace-bytes "$((tuned_kib * 1024))"
    cp "$(dirname "$shapes")/confirmed/table.json" "$out/final-table.json"
    echo
    echo "=== the same confirmation with every launch on a cold L2, which is what a product between a step's casts sees"
    "$python" scripts/benchmarks/gemm_plans/fp8_probe.py --mode confirm --cold --confirm-rounds 40 --shapes "$shapes" \
        --workspace-bytes "$((tuned_kib * 1024))"
    cp "$(dirname "$shapes")/confirmed-cold/table.json" "$out/final-table-cold.json"
fi

echo
echo "the lines the ledger reads: S6_SELFTEST, S6_STARTUP, S6_STOCK, S6_CANDIDATE, S6_SHAPE, S6_GEMM_PLANS"
echo "table   $out/workspace-tuned/table.json (FP8: $out/final-table.json)"
echo "report  $out/workspace-tuned/report.json"
echo "shapes  $out/workspace-tuned/shapes.json"
echo "matrix  $out/matrix.json"
