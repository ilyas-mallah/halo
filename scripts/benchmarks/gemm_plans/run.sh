#!/usr/bin/env bash
# Fill the S6 GEMM plan table on one H200 and price it. First the cuBLASLt workspace matrix: torch's own time for every
# decoder shape under each workspace value, since the variable is a KiB count read once at handle creation. Then the
# candidate sweep at the workspace that won, keeping only the algorithms that beat torch inside bf16 noise. Writes only
# under OUT, never into the tree, and spends no tokens.
#
#   bash scripts/benchmarks/gemm_plans/run.sh [OUT]
#
# OUT defaults to $S6_OUT, or /tmp/s6-gemm-plans. Copy workspace-tuned/table.json over
# halo/kernels/gemm_plans_qwen3_4b_h200.json only after reading workspace-tuned/report.json.
set -euo pipefail

tree_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
out=${1:-${S6_OUT:-/tmp/s6-gemm-plans}}
python=${PYTHON:-python}

cd "$tree_root"
export PYTHONPATH="$tree_root:${PYTHONPATH:-}"
sweep=scripts/benchmarks/gemm_plans/sweep.py
mkdir -p "$out"

# Before any GPU time: read the table the training entry reads, install it on a stand-in model, and print one line with
# both verdicts and the milliseconds each took. A configuration that cannot convert stops the job here, for seconds.
echo "=== selftest, the config the job reads"
"$python" "$sweep" --mode selftest

kibs=$("$python" "$sweep" --mode workspaces)
echo "=== workspace matrix, KiB: $kibs"
for kib in $kibs; do
    echo "--- stock, CUBLASLT_WORKSPACE_SIZE=$kib KiB"
    CUBLASLT_WORKSPACE_SIZE=$kib "$python" "$sweep" --mode stock --out "$out/stock-w${kib}k"
done

echo
"$python" "$sweep" --mode matrix --out "$out" | tee "$out/matrix.txt"
winner=$(awk '/^WORKSPACE_KIB /{kib=$2} END{print kib}' "$out/matrix.txt")
if [ -z "${winner:-}" ]; then
    echo "the matrix named no workspace, so there is nothing to tune" >&2
    exit 1
fi

echo
echo "=== candidates at CUBLASLT_WORKSPACE_SIZE=$winner KiB"
CUBLASLT_WORKSPACE_SIZE=$winner "$python" "$sweep" --mode table \
    --out "$out/workspace-tuned" --workspace-bytes "$((winner * 1024))"

echo
echo "the lines the ledger reads: S6_SELFTEST, S6_STARTUP, S6_STOCK, S6_CANDIDATE, S6_SHAPE, S6_GEMM_PLANS"
echo "table   $out/workspace-tuned/table.json"
echo "report  $out/workspace-tuned/report.json"
echo "shapes  $out/workspace-tuned/shapes.json"
echo "matrix  $out/matrix.json"
