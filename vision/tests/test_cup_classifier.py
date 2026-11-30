"""컵 종류 판별기(`vision/cup_classifier.py`) 단위 시험 — torch 미사용·Stage0 일치·OOD·투명컵 구분."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision.cup_classifier import CupClassifierConfig, PureNumpyStage0, Stage0CupClassifier


def _make_textured_bg(level: float = 1.0) -> np.ndarray:
    yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    belt = np.stack(
        [
            58.0 + 18.0 * np.sin(xx / 3.5) + 10.0 * np.cos(yy / 5.0),
            56.0 + 18.0 * np.sin(xx / 3.5) - 8.0 * np.sin(yy / 4.5),
            64.0 + 14.0 * np.cos(xx / 4.0),
        ],
        axis=-1,
    )
    return np.clip(belt * level, 0, 255).astype(np.uint8)


def _render_synth_object(
    bg: np.ndarray,
    kind: str,
    has_lid: bool = True,
    dx: int = 0,
    alpha: float = 0.25,
    level: float = 1.0,
) -> np.ndarray:
    img = bg.copy().astype(np.float32)
    u0, u1 = 42 + dx, 84 + dx
    v_top_body, v_bot = 68, 120

    if kind == "popcorn":
        img[24:124, 14:114] = np.array([235, 215, 165], dtype=np.float32) * level
        img[24:124, 34:48] = np.array([195, 42, 40], dtype=np.float32) * level
        img[24:124, 74:88] = np.array([195, 42, 40], dtype=np.float32) * level
        return np.clip(img, 0, 255).astype(np.uint8)

    colors = {
        "cgv_red": np.array([208, 36, 34], dtype=np.float32),
        "white_paper": np.array([232, 230, 222], dtype=np.float32),
        "kraft": np.array([158, 115, 78], dtype=np.float32),
        "clear_pet": np.array([218, 228, 242], dtype=np.float32),
    }
    col = colors[kind] * level

    if kind == "clear_pet":
        # 투명컵: 배경 줄무늬가 투과되고, 내부 빨대/뒷벽 세로 에지가 비침
        wall = img[v_top_body:v_bot, u0:u1]
        img[v_top_body:v_bot, u0:u1] = alpha * col + (1.0 - alpha) * wall
        # 컵 좌우 외곽 굴절 에지 및 내부 빨대 비침
        img[v_top_body:v_bot, u0 : u0 + 3] = np.clip(col * 0.95, 0, 255)
        img[v_top_body:v_bot, u1 - 3 : u1] = np.clip(col * 0.95, 0, 255)
        if has_lid:
            mid = (u0 + u1) // 2
            img[v_top_body:106, mid - 2 : mid + 2] *= 0.45
    else:
        # 불투명 종이컵: 배경 완전 차폐
        img[v_top_body:v_bot, u0:u1] = col

    if has_lid:
        lid_col = np.array([238, 238, 240], dtype=np.float32) * level
        img[56:70, u0 - 2 : u1 + 2] = 0.85 * lid_col + 0.15 * img[56:70, u0 - 2 : u1 + 2]
        mid = (u0 + u1) // 2
        img[18:56, mid - 2 : mid + 2] = np.array([25, 25, 28], dtype=np.float32) * level

    return np.clip(img, 0, 255).astype(np.uint8)


class TestStage0CupClassifier(unittest.TestCase):
    def test_zero_torch_import_at_runtime(self) -> None:
        code = (
            "import sys; sys.path.insert(0, r'" + str(_REPO) + "'); "
            "import vision.cup_classifier as cc; "
            "clf = cc.Stage0CupClassifier(); "
            "assert 'torch' not in sys.modules, 'torch must not be imported'"
        )
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_numpy_and_onnx_stage0_match(self) -> None:
        onnx_path = _REPO / "vision" / "models" / "dtra_bvc_stage0_opset17.onnx"
        if not onnx_path.exists():
            self.skipTest("Stage0 ONNX model not present")
        clf_onnx = Stage0CupClassifier(stage0_onnx_path=onnx_path)
        if clf_onnx.backend != "onnx_stage0":
            self.skipTest("onnxruntime not available")
        np_s0 = PureNumpyStage0()
        img = _render_synth_object(_make_textured_bg(), "clear_pet", has_lid=True)
        e_np = np_s0.retina_response(img)
        e_ort, _, _, _ = clf_onnx._run_stage0_pair(img)
        np.testing.assert_allclose(e_np, e_ort, rtol=2e-4, atol=2e-4)

    def test_protects_locked_dtra_bank_npz(self) -> None:
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        bg = _make_textured_bg()
        clf.reset_background(bg)
        clf.enroll_class("paper_cup_with_lid", [_render_synth_object(bg, "cgv_red", True)])
        with self.assertRaises(ValueError):
            clf.save_bank(_REPO / "vision" / "weights" / "dtra_bank.npz")

    def test_synthetic_paper_vs_pet_lid_and_ood(self) -> None:
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        bg = _make_textured_bg(1.0)
        clf.reset_background(bg)

        clf.enroll_class(
            "paper_cup_with_lid",
            [_render_synth_object(bg, k, True, dx=d) for k in ("cgv_red", "white_paper", "kraft") for d in (-3, 3)],
            cup_type="paper_cup",
            is_cup=True,
            is_transparent=False,
            has_lid=True,
        )
        clf.enroll_class(
            "paper_cup_no_lid",
            [_render_synth_object(bg, k, False, dx=d) for k in ("cgv_red", "white_paper", "kraft") for d in (-3, 3)],
            cup_type="paper_cup",
            is_cup=True,
            is_transparent=False,
            has_lid=False,
        )
        clf.enroll_class(
            "clear_pet_with_lid",
            [_render_synth_object(bg, "clear_pet", True, dx=d, alpha=a) for a in (0.20, 0.32) for d in (-3, 3)],
            cup_type="clear_pet",
            is_cup=True,
            is_transparent=True,
            has_lid=True,
        )
        clf.enroll_class(
            "clear_pet_no_lid",
            [_render_synth_object(bg, "clear_pet", False, dx=d, alpha=a) for a in (0.20, 0.32) for d in (-3, 3)],
            cup_type="clear_pet",
            is_cup=True,
            is_transparent=True,
            has_lid=False,
        )

        # 1) 빈 벨트 -> EMPTY
        p_empty = clf.predict(bg)
        self.assertEqual(p_empty.status, "EMPTY")
        self.assertFalse(p_empty.is_cup)

        # 2) 팝콘통 -> OTHER_TRASH
        p_pop = clf.predict(_render_synth_object(bg, "popcorn"))
        self.assertEqual(p_pop.status, "OTHER_TRASH")
        self.assertFalse(p_pop.is_cup)

        # 3) 보지 못한 위치(dx=6)와 어두운 조명(level=0.65)에서도 종이컵 vs 투명컵 구분
        bg_dim = _make_textured_bg(0.65)
        clf.reset_background(bg_dim)
        for kind in ("cgv_red", "white_paper", "kraft"):
            pred = clf.predict(_render_synth_object(bg_dim, kind, has_lid=True, dx=6, level=0.65))
            self.assertEqual(pred.cup_type, "paper_cup")
            self.assertFalse(pred.is_transparent)
            self.assertTrue(pred.has_lid)

        pred_pet = clf.predict(_render_synth_object(bg_dim, "clear_pet", has_lid=False, dx=6, alpha=0.26, level=0.65))
        self.assertEqual(pred_pet.cup_type, "clear_pet")
        self.assertTrue(pred_pet.is_transparent)
        self.assertFalse(pred_pet.has_lid)

        # 4) 슬롯 저장/복원 및 에피소드 스냅백 잔차 0.0000 확인
        self.assertEqual(clf.episode_snap_back(), 0.0)
        with tempfile.TemporaryDirectory() as td:
            bank_file = Path(td) / "test_stage0_cup_bank.npz"
            clf.save_bank(bank_file)
            clf2 = Stage0CupClassifier(stage0_onnx_path=None)
            clf2.load_bank(bank_file)
            clf2.reset_background(bg_dim)
            pred2 = clf2.predict(_render_synth_object(bg_dim, "clear_pet", has_lid=True, dx=-5, alpha=0.22, level=0.65))
            self.assertEqual(pred2.status, "clear_pet_with_lid")
            self.assertTrue(pred2.is_transparent)


if __name__ == "__main__":
    unittest.main()
