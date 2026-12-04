"""CUDA forward and backward parity for Inkling 2's gated output and both residual additions."""

from itertools import product

from tests.common.gated_output_reference import gated_output_findings
from tests.common.harness import gpu_test_main, record_check
from tests.common.residual_add_reference import DTYPES, residual_add_findings, residual_downcast_findings


@gpu_test_main(exact_world_size=1, prefix="inkling2_casts")
def run(ctx):
    checks: dict[str, bool] = {}
    for (name, compare), (rows, width), dtype in product(
        (
            ("gated_output", gated_output_findings),
            ("residual_add", residual_add_findings),
            ("residual_downcast", residual_downcast_findings),
        ),
        ((7, 16), (128, 7), (4096, 2304)),
        DTYPES,
    ):

        def check(fn=compare, r=rows, w=width, d=dtype):
            findings = fn(r, w, d, ctx.device)
            assert not findings, "\n".join(findings)

        record_check(checks, f"{name}_{rows}x{width}_{dtype}", check)
    return {"checks": checks}


if __name__ == "__main__":
    run()
