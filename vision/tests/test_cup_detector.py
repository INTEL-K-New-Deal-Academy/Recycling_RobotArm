"""컵 찾기(배경 비교 + 팔 마스크 제외 + 실시간 배경 갱신) 합성 영상 시험."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

try:
    import cv2  # noqa: F401

    from vision.cup_detector import CupDetector

    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False


def _belt(level: float = 1.0) -> np.ndarray:
    yy, xx = np.mgrid[0:96, 0:96]
    base = np.stack([60 + 10 * np.sin(xx / 5.0), 55 + 8 * np.cos(yy / 7.0), 70 + 0 * xx], -1)
    return np.clip(base * level, 0, 255).astype(np.uint8)


def _with_cup(img: np.ndarray, cx: int, cy: int, r: int = 8) -> np.ndarray:
    out = img.copy()
    yy, xx = np.mgrid[0:96, 0:96]
    out[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = [200, 40, 35]
    return out


@unittest.skipUnless(_HAS_CV2, "opencv not available")
class TestCupDetector(unittest.TestCase):
    def test_finds_cup_centroid(self) -> None:
        det = CupDetector()
        det.reset_background(_belt())
        uv = det.detect(_with_cup(_belt(), 40, 50), update_background=False)
        np.testing.assert_allclose(uv, [40.5, 50.5], atol=0.6)

    def test_ignores_cast_shadow(self) -> None:
        det = CupDetector()
        det.reset_background(_belt())
        img = _with_cup(_belt(), 40, 50)
        img[10:30, 60:90] = (img[10:30, 60:90] * 0.6).astype(np.uint8)  # big shadow, same chroma
        uv = det.detect(img, update_background=False)
        np.testing.assert_allclose(uv, [40.5, 50.5], atol=0.8)

    def test_excludes_arm_self_mask(self) -> None:
        det = CupDetector()
        det.reset_background(_belt())
        img = _with_cup(_belt(), 40, 50)
        img[5:40, 70:90] = [230, 200, 30]  # yellow arm, larger than the cup
        arm = np.zeros((96, 96), bool)
        arm[5:40, 70:90] = True
        np.testing.assert_allclose(det.detect(img, arm, update_background=False), [40.5, 50.5], atol=0.8)
        det2 = CupDetector()
        det2.reset_background(_belt())
        self.assertGreater(float(det2.detect(img, None, update_background=False)[0]), 60.0)  # without mask: picks the arm

    def test_static_arm_in_background_is_not_masked(self) -> None:
        arm = np.zeros((96, 96), bool)
        arm[5:40, 47:60] = True  # gripper right next to the cup, already present in the background
        bg = _belt()
        bg[arm] = [230, 200, 30]
        img = _with_cup(bg, 40, 50)
        det = CupDetector()
        det.reset_background(bg, arm)
        np.testing.assert_allclose(det.detect(img, arm, update_background=False), [40.5, 50.5], atol=0.6)

    def test_rejects_blob_clipped_by_border(self) -> None:
        det = CupDetector()
        det.reset_background(_belt())
        self.assertIsNone(det.detect(_with_cup(_belt(), 2, 50, r=10), update_background=False))

    def test_background_follows_slow_dimming(self) -> None:
        det = CupDetector()
        det.reset_background(_belt(1.0))
        for k in range(1, 61):
            det.detect(_belt(1.0 - 0.4 * k / 60.0))  # empty belt slowly dims to 60 %
        dim = _belt(0.6).astype(np.float32)
        err_update = float(np.abs(det.bg - dim).mean())
        err_frozen = float(np.abs(_belt(1.0).astype(np.float32) - dim).mean())
        self.assertLess(err_update, 0.5 * err_frozen)  # first-order lag (~1/alpha frames) is expected
        uv = det.detect(_with_cup(_belt(0.6), 30, 30), update_background=False)
        np.testing.assert_allclose(uv, [30.5, 30.5], atol=0.8)


if __name__ == "__main__":
    unittest.main()
