"""CUDA forward and backward parity for Inkling 2's fused sink rescale against the eager epilogue, at the interpreter
suite's shapes and at Inkling-2-Mini's attention (24 heads of 128, a padded 4,096-token row)."""

from itertools import product

from tests.common.harness import gpu_test_main, record_check
from tests.common.sink_rescale_reference import DTYPES, SHAPES, sink_rescale_findings

_MINI = (1, 24, 4096 + 128, 4096, 128)


@gpu_test_main(exact_world_size=1, prefix="inkling2_sink_rescale")
def run(ctx):
    checks: dict[str, bool] = {}
    for (batch, heads, q_len, length, dim), dtype in product((*SHAPES, _MINI), DTYPES):

        def check(b=batch, h=heads, q=q_len, n=length, d=dim, t=dtype):
            findings = sink_rescale_findings(b, h, q, n, d, t, ctx.device)
            assert not findings, "\n".join(findings)

        record_check(checks, f"{batch}x{heads}x{q_len}of{length}x{dim}_{dtype}", check)
    return {"checks": checks}


if __name__ == "__main__":
    run()
