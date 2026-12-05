"""The skip for a test that launches a Triton kernel on the real driver: the lane of ``remote-test`` has neither a card
nor a CPU driver, and the kernel's interpreter and card cases cover it there."""

import pytest
from triton.runtime import driver


def _triton_driver_is_active() -> bool:
    """Whether a Triton kernel can launch here: a card, or a CPU driver."""
    try:
        return driver.active is not None
    except RuntimeError:
        return False


needs_triton_driver = pytest.mark.skipif(
    not _triton_driver_is_active(), reason="no active Triton driver: the interpreter and card cases cover the kernel"
)
