"""``HALO_UNFUSED_KERNELS`` turns off exactly the fused paths it names and refuses a name no path answers to, at Inkling's
patch time rather than at the first forward."""

import pytest

from halo.kernels.unfused_kernels import is_kernel_fused, resolve_unfused_kernels
from halo.models.families.inkling2 import apply_inkling2_patches


@pytest.fixture(autouse=True)
def _fresh_read():
    resolve_unfused_kernels.cache_clear()
    yield
    resolve_unfused_kernels.cache_clear()


def test_unset_keeps_every_fusion(monkeypatch):
    monkeypatch.delenv("HALO_UNFUSED_KERNELS", raising=False)
    assert resolve_unfused_kernels() == frozenset()
    assert is_kernel_fused("block_residual") and is_kernel_fused("sink_rescale")


def test_listed_names_turn_off_and_the_rest_stay_on(monkeypatch):
    monkeypatch.setenv("HALO_UNFUSED_KERNELS", " rms_norm, message_residual ,")
    assert resolve_unfused_kernels() == {"rms_norm", "message_residual"}
    assert not is_kernel_fused("rms_norm") and not is_kernel_fused("message_residual")
    assert is_kernel_fused("block_residual")


def test_an_unknown_name_raises_when_the_family_patches(monkeypatch):
    monkeypatch.setenv("HALO_UNFUSED_KERNELS", "block_residual,blockres")
    with pytest.raises(ValueError, match=r"\['blockres'\]"):
        apply_inkling2_patches()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
