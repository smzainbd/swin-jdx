"""
Unit tests for swinjdx.models.swin_jdx:
- Verifies NHWC -> NCHW permutation (`to_nchw`)
- Verifies Log-Sum-Exp spatial pooling (`lse_spatial_pool`)
- Verifies model output shapes at 224x224 and 448x448 and exact numerical equivalence
  between `forward(x)` and `forward_from_p3(p3_nhwc)` (`|z_hat_fwd - z_hat_p3| < 1e-6`).
Run via `pytest tests/` or `PYTHONPATH=src python3 tests/test_models.py`.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from swinjdx.models.swin_jdx import SwinJDXLiteNumpyRef, lse_spatial_pool, to_nchw


def test_to_nchw_permutation():
    nhwc = np.zeros((2, 56, 56, 192), dtype=np.float32)
    nhwc[0, 10, 20, 5] = 3.14
    nchw = to_nchw(nhwc, expected_c=192)
    assert nchw.shape == (2, 192, 56, 56)
    assert abs(float(nchw[0, 5, 10, 20]) - 3.14) < 1e-6

    # Already NCHW tensor must be returned unchanged
    already_nchw = to_nchw(nchw, expected_c=192)
    assert already_nchw.shape == (2, 192, 56, 56)


def test_lse_spatial_pool_properties():
    # Constant spatial map M_{c,u,v} == k must pool to exactly k for any r > 0
    const_map = np.full((2, 14, 28, 28), 2.5, dtype=np.float32)
    pooled = lse_spatial_pool(const_map, r=5.0)
    assert pooled.shape == (2, 14)
    assert np.allclose(pooled, 2.5, atol=1e-5)


def test_forward_and_forward_from_p3_equivalence():
    rng = np.random.default_rng(42)
    for img_size, p3_hw in [(224, 28), (448, 56)]:
        model = SwinJDXLiteNumpyRef(img_size=img_size, n_classes=14, lse_r=5.0, seed=42)
        x = rng.normal(0.0, 1.0, size=(2, 1, img_size, img_size)).astype(np.float32)
        z_hat, m_p3, p3_nhwc = model.forward(x)

        assert z_hat.shape == (2, 14)
        assert m_p3.shape == (2, 14, p3_hw, p3_hw)
        assert p3_nhwc.shape == (2, p3_hw, p3_hw, 192)

        z_hat_sub, m_p3_sub = model.forward_from_p3(p3_nhwc)
        assert np.allclose(z_hat, z_hat_sub, atol=1e-6), "forward_from_p3 z_hat diverged from forward(x)!"
        assert np.allclose(m_p3, m_p3_sub, atol=1e-6), "forward_from_p3 m_p3 diverged from forward(x)!"

        # Verify branch decomposition (P5-only vs P3-only vs Coupled)
        branches = model.forward_branches_from_p3(p3_nhwc)
        z_p5, m_p5 = model.forward_from_p3(p3_nhwc, branch="p5_only")
        z_p3, m_p3_branch = model.forward_from_p3(p3_nhwc, branch="p3_only")
        assert np.allclose(branches["z_p5"], z_p5, atol=1e-6)
        assert np.allclose(branches["z_p3"], z_p3, atol=1e-6)
        assert np.allclose(branches["z_hat"], 0.5 * z_p5 + 0.5 * z_p3, atol=1e-6)
        assert np.allclose(m_p5, m_p3, atol=1e-6)
        assert np.allclose(m_p3_branch, m_p3, atol=1e-6)
        assert not np.allclose(z_p5, z_p3), "P5 and P3 branches must represent distinct heads!"

        try:
            model.forward_from_p3(p3_nhwc, branch="invalid_branch")
            raise AssertionError("Expected ValueError for invalid branch")
        except ValueError:
            pass

    # Invalid non-224-divisible resolution must raise ValueError
    try:
        SwinJDXLiteNumpyRef(img_size=768)
        raise AssertionError("Expected ValueError for img_size=768")
    except ValueError:
        pass


if __name__ == "__main__":
    test_to_nchw_permutation()
    test_lse_spatial_pool_properties()
    test_forward_and_forward_from_p3_equivalence()
    print("ALL model TESTS PASSED!")
