#!/usr/bin/env python
"""The fused Triton kernels compile through the CUDA frontend for sm90 on a machine with no GPU, the check the
interpreted kernel tests cannot give: the interpreter runs the kernel's Python body, so a jit helper's read of a plain
module global, which the compiler refuses, passes there and fails every GPU run. A control proves the frontend
refuses that read."""

import pytest

from tests.common.triton_compile import compile_findings, control_findings


def test_every_fused_kernel_compiles_for_sm90():
    findings = compile_findings()
    assert not findings, "\n".join(findings)


def test_the_frontend_refuses_a_plain_module_global():
    findings = control_findings()
    assert not findings, "\n".join(findings)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
