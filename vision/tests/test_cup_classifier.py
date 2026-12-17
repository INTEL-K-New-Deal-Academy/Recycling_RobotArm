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

        # 4) 슬롯 저장/복원 확인
        with tempfile.TemporaryDirectory() as td:
            bank_file = Path(td) / "test_stage0_cup_bank.npz"
            clf.save_bank(bank_file)
            clf2 = Stage0CupClassifier(stage0_onnx_path=None)
            clf2.load_bank(bank_file)
            clf2.reset_background(bg_dim)
            pred2 = clf2.predict(_render_synth_object(bg_dim, "clear_pet", has_lid=True, dx=-5, alpha=0.22, level=0.65))
            self.assertEqual(pred2.status, "clear_pet_with_lid")
            self.assertTrue(pred2.is_transparent)

    def test_empty_belt_flicker_and_vibrating_belt_preserves_clear_pet(self) -> None:
        rng = np.random.default_rng(2026)
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        bg = _make_textured_bg(1.0)
        # 가동 중인 컨베이어(미세 진동·노출 흔들림·센서 노이즈) 12장으로 배경 보정
        burst = []
        for i in range(12):
            gain = 1.0 + float(rng.uniform(-0.04, 0.04))
            shifted = np.roll(bg, shift=(i % 3) - 1, axis=1)
            noisy = np.clip(shifted.astype(np.float32) * gain + rng.normal(0.0, 2.5, size=bg.shape), 0, 255).astype(np.uint8)
            burst.append(noisy)
        clf.reset_background(burst)
        clf.enroll_class(
            "clear_pet_no_lid",
            [_render_synth_object(bg, "clear_pet", False, dx=d, alpha=a) for a in (0.20, 0.30) for d in (-2, 2)],
            cup_type="clear_pet",
            is_cup=True,
            is_transparent=True,
            has_lid=False,
        )

        # 빈 벨트에서 +12% 밝기 증가, -10% 어두워짐, WB 색온도 틀어짐, 센서 잡음 모두 EMPTY 유지
        wb_shift = np.clip(bg.astype(np.float32) * np.array([1.08, 1.0, 0.92], dtype=np.float32), 0, 255).astype(np.uint8)
        bright = np.clip(bg.astype(np.float32) * 1.12, 0, 255).astype(np.uint8)
        dark = np.clip(bg.astype(np.float32) * 0.90, 0, 255).astype(np.uint8)
        noisy_empty = np.clip(bg.astype(np.float32) + rng.normal(0.0, 3.0, size=bg.shape), 0, 255).astype(np.uint8)
        for name, frame in [("bright+12%", bright), ("dark-10%", dark), ("wb_tint", wb_shift), ("noise", noisy_empty)]:
            pred = clf.predict(frame)
            self.assertEqual(pred.status, "EMPTY", msg=f"{name} falsely triggered {pred.status} (conf={pred.confidence})")

        # 같은 진동 배경 위 투명컵은 EMPTY로 증발하지 않고 clear_pet로 검출
        pet_frame = _render_synth_object(bg, "clear_pet", has_lid=False, dx=1, alpha=0.24)
        pred_pet = clf.predict(pet_frame)
        self.assertEqual(pred_pet.cup_type, "clear_pet")
        self.assertTrue(pred_pet.is_cup)
        self.assertTrue(pred_pet.is_transparent)

    def test_ood_rejects_cup_holder_box_and_unseen_clear_cup(self) -> None:
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        bg = _make_textured_bg(1.0)
        clf.reset_background(bg)

        # 현장 시험과 동일하게 종이컵 2종만 등록
        clf.enroll_class(
            "paper_cup_with_lid",
            [_render_synth_object(bg, k, True, dx=d) for k in ("white_paper", "kraft") for d in (-3, 0, 3)],
            cup_type="paper_cup",
            is_cup=True,
            is_transparent=False,
            has_lid=True,
        )
        clf.enroll_class(
            "paper_cup_no_lid",
            [_render_synth_object(bg, k, False, dx=d) for k in ("white_paper", "kraft") for d in (-3, 0, 3)],
            cup_type="paper_cup",
            is_cup=True,
            is_transparent=False,
            has_lid=False,
        )

        # 1) 종이컵 2종 정상 분류
        p_lid = clf.predict(_render_synth_object(bg, "white_paper", has_lid=True, dx=1))
        p_nolid = clf.predict(_render_synth_object(bg, "kraft", has_lid=False, dx=-1))
        self.assertEqual(p_lid.status, "paper_cup_with_lid")
        self.assertEqual(p_nolid.status, "paper_cup_no_lid")

        # 2) 컵 홀더만 (낮고 납작한 띠 형태, 가운데 뚫린 느낌) -> OTHER_TRASH
        holder = bg.copy().astype(np.float32)
        holder[96:118, 40:88] = np.array([150, 112, 74], dtype=np.float32)
        holder[100:114, 52:76] = np.array([120, 88, 56], dtype=np.float32)
        p_holder = clf.predict(np.clip(holder, 0, 255).astype(np.uint8))
        self.assertEqual(p_holder.status, "OTHER_TRASH", msg=f"holder not rejected: {p_holder}")
        self.assertFalse(p_holder.is_cup)

        # 3) 종이 상자 (넓은 직사각형 + 테이프 무늬) -> OTHER_TRASH
        box = bg.copy().astype(np.float32)
        box[62:120, 22:106] = np.array([175, 138, 96], dtype=np.float32)
        box[84:94, 22:106] = np.array([225, 210, 175], dtype=np.float32)
        p_box = clf.predict(np.clip(box, 0, 255).astype(np.uint8))
        self.assertEqual(p_box.status, "OTHER_TRASH", msg=f"box not rejected: {p_box}")
        self.assertFalse(p_box.is_cup)

        # 4) 미등록 투명컵 + 돔 뚜껑 -> OTHER_TRASH (종이컵으로 오인하지 않아야 함)
        clear_unseen = _render_synth_object(bg, "clear_pet", has_lid=True, dx=0, alpha=0.22)
        p_clear = clf.predict(clear_unseen)
        self.assertEqual(p_clear.status, "OTHER_TRASH", msg=f"unseen clear cup not rejected: {p_clear}")
        self.assertFalse(p_clear.is_cup)

    def test_negative_slot_enrollment_and_margin_guard(self) -> None:
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        bg = _make_textured_bg(1.0)
        clf.reset_background(bg)

        clf.enroll_class(
            "paper_cup_no_lid",
            [_render_synth_object(bg, k, False, dx=d) for k in ("white_paper", "kraft") for d in (-2, 2)],
            cup_type="paper_cup",
            is_cup=True,
            is_transparent=False,
            has_lid=False,
        )
        # 컵과 비슷한 크기지만 컵이 아닌 띠/블록을 is_cup=False 네거티브 슬롯으로 등록
        neg_frames = []
        for dx in (-2, 0, 2):
            obj = bg.copy().astype(np.float32)
            obj[72:120, 42 + dx : 84 + dx] = np.array([150, 112, 74], dtype=np.float32)
            obj[78:92, 46 + dx : 80 + dx] = np.array([45, 45, 50], dtype=np.float32)
            obj[100:114, 46 + dx : 80 + dx] = np.array([220, 215, 200], dtype=np.float32)
            neg_frames.append(np.clip(obj, 0, 255).astype(np.uint8))
        info = clf.enroll_class(
            "not_cup_holder",
            neg_frames,
            cup_type="OTHER_TRASH",
            is_cup=False,
            is_transparent=False,
            has_lid=None,
        )
        self.assertFalse(info["is_cup"])

        p_neg = clf.predict(neg_frames[1])
        self.assertEqual(p_neg.status, "OTHER_TRASH")
        self.assertFalse(p_neg.is_cup)
        self.assertIsNone(p_neg.has_lid)

        p_cup = clf.predict(_render_synth_object(bg, "white_paper", has_lid=False, dx=0))
        self.assertEqual(p_cup.status, "paper_cup_no_lid")
        self.assertTrue(p_cup.is_cup)

    def test_update_background_no_duplicate_stage0_and_legacy_bank_error(self) -> None:
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        bg = _make_textured_bg(1.0)
        clf.reset_background(bg)
        clf.enroll_class("paper_cup_with_lid", [_render_synth_object(bg, "white_paper", True)])

        calls = 0
        orig = clf._run_stage0_pair

        def _counting_run(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        clf._run_stage0_pair = _counting_run  # type: ignore[method-assign]
        clf.predict(_render_synth_object(bg, "white_paper", True), update_background=True)
        self.assertEqual(calls, 1, msg="_update_bg_ema must not trigger a second Stage 0 pass")

        # 구형 24차원 뱅크 로드 시 명확한 ValueError 발생
        with tempfile.TemporaryDirectory() as td:
            legacy = Path(td) / "legacy_24d.npz"
            np.savez(
                legacy,
                meta_json=np.array('{"class_names": ["paper_cup_with_lid"], "class_meta": {}}'),
                keys=np.zeros((1, 24), dtype=np.float32),
                anchors=np.zeros((1, 24), dtype=np.float32),
                self_sims=np.array([0.99], dtype=np.float32),
                val_lengths=np.array([1], dtype=np.int32),
                val_concat=np.zeros((1, 24), dtype=np.float32),
            )
            with self.assertRaises(ValueError):
                clf.load_bank(legacy)

    def test_cluttered_lab_bg_red_coke_cup_and_black_straw_shift(self) -> None:
        """복잡한 실험실 배경(검은 스탠드·모니터·초록 벨트) 위 빨간 코카콜라 컵 + 흰 뚜껑 + 검은 빨대 이동 내성 검증."""
        bg = np.full((128, 128, 3), (185, 188, 192), dtype=np.uint8)  # 밝은 벽/모니터
        bg[0:36, 10:42] = (32, 34, 38)  # 좌측 어두운 모니터 (빨대 바로 옆 고대비 배경)
        bg[0:76, 92:102] = (24, 24, 28)  # 우측 검은 스탠드 기둥
        bg[78:128, :] = (132, 134, 138)  # 회색 책상
        bg[88:128, 32:96] = (46, 86, 72)  # 5.25cm 초록 컨베이어 벨트
        bg[52:60, 14:40] = (230, 110, 40)  # 주황 부품 상자

        def _render_coke(dx: int, has_lid: bool) -> np.ndarray:
            img = bg.copy()
            u0, u1 = 44 + dx, 82 + dx
            # 빨간 코카콜라 종이컵 몸통 + 흰 로고 줄무늬
            img[64:118, u0:u1] = (212, 24, 32)
            img[76:104, u0 + 10 : u0 + 16] = (242, 242, 245)
            img[84:96, u0 + 20 : u0 + 28] = (242, 242, 245)
            if has_lid:
                # 흰 평면 뚜껑 + 위로 길게 솟은 검은 빨대 (폭 4px @ 128 -> 2px @ 64)
                img[56:66, u0 - 2 : u1 + 2] = (236, 236, 240)
                mid = (u0 + u1) // 2
                img[18:56, mid - 2 : mid + 2] = (18, 18, 22)
            return img

        clf = Stage0CupClassifier(stage0_onnx_path=None)
        clf.reset_background(bg)
        clf.enroll_class(
            "paper_cup_with_lid",
            [_render_coke(d, True) for d in (-4, 0, 4)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
        )
        clf.enroll_class(
            "paper_cup_no_lid",
            [_render_coke(d, False) for d in (-4, 0, 4)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=False,
        )

        # 1) 검은 빨대가 그림자 제거·MORPH_OPEN에서 잘리지 않고 상단까지 복원되어야 함
        p_center = clf.predict(_render_coke(0, True))
        self.assertEqual(p_center.status, "paper_cup_with_lid")
        self.assertLess(p_center.bbox[1], 36, msg=f"black straw was clipped: bbox={p_center.bbox}")

        # 2) 복잡한 배경 위에서 좌우 +-12px 이동해도 뚜껑 있음/없음 모두 정상 판별 (배경 오염 차단)
        for dx in (-12, 12):
            pl = clf.predict(_render_coke(dx, True))
            self.assertEqual(pl.status, "paper_cup_with_lid", msg=f"dx={dx} lid failed: {pl}")
            pn = clf.predict(_render_coke(dx, False))
            self.assertEqual(pn.status, "paper_cup_no_lid", msg=f"dx={dx} no_lid failed: {pn}")

        # 3) 같은 복잡한 배경 위 갈색 컵 홀더는 OTHER_TRASH
        holder = bg.copy()
        holder[94:118, 42:86] = (148, 108, 72)
        p_h = clf.predict(holder)
        self.assertEqual(p_h.status, "OTHER_TRASH", msg=f"holder not rejected: {p_h}")

        # 4) 빈 벨트에 극소형 점 잡음(3x3 미세 변동, 컵 면적 5% 미만) -> EMPTY
        tiny_flicker = bg.copy()
        tiny_flicker[10:13, 10:13] = (150, 160, 170)
        p_tiny = clf.predict(tiny_flicker)
        self.assertEqual(p_tiny.status, "EMPTY", msg=f"tiny noise should be EMPTY, got {p_tiny}")

        # 5) 소형 쓰레기(고무줄·플라스틱 스푼·작은 비닐 등 컵 면적 5~25%) -> EMPTY가 아니라 OTHER_TRASH
        small_spoon = bg.copy()
        small_spoon[104:110, 44:78] = (238, 238, 242)  # 벨트 위 하얀 스푼 크기
        p_small = clf.predict(small_spoon)
        self.assertEqual(p_small.status, "OTHER_TRASH", msg=f"small trash should be OTHER_TRASH, got {p_small}")
        self.assertFalse(p_small.is_cup)

    def test_replace_and_merge_slot_preserves_envelopes_and_non_square_roi(self) -> None:
        """--only 교체(replace=True) 시 오염된 크기 포락선이 정리되고, 납작/비정방 입력에서도 안전해야 한다."""
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        bg = _make_textured_bg(1.0)
        clf.reset_background(bg)

        # 처음에 오염된 대형 물체(팝콘통 크기)로 잘못 등록
        clf.enroll_class("paper_cup_with_lid", [_render_synth_object(bg, "popcorn")], cup_type="paper_cup", is_cup=True, has_lid=True)
        bad_max_area = clf.max_enrolled_area_side
        self.assertGreater(bad_max_area, 1500.0)

        # replace=True로 정상 컵 재등록 -> 오염 포락선 완전 교체
        clf.enroll_class(
            "paper_cup_with_lid",
            [_render_synth_object(bg, "cgv_red", True, dx=d) for d in (-2, 2)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
            replace=True,
        )
        self.assertLess(clf.max_enrolled_area_side, bad_max_area * 0.75)
        self.assertEqual(clf.predict(_render_synth_object(bg, "popcorn")).status, "OTHER_TRASH")

        # 비정방형 넓은 ROI (160x400) + 납작한 물체(h < 0.45*w)에서도 예외 없이 정상 동작
        wide_bg = np.full((160, 400, 3), (70, 75, 80), dtype=np.uint8)
        wide_obj = wide_bg.copy()
        wide_obj[110:140, 100:300] = (190, 140, 90)
        clf_w = Stage0CupClassifier(stage0_onnx_path=None)
        clf_w.reset_background(wide_bg)
        desc = clf_w.extract_descriptor(wide_obj)
        self.assertFalse(desc["empty"])
        self.assertEqual(desc["vec"].shape, (308,))

    def test_small_white_spoon_never_imprints_ghost_after_removal(self) -> None:
        """작은 흰 티스푼을 올려뒀다 치워도 배경 EMA에 유령 잔상이 남아 OTHER_TRASH가 고정되면 안 된다."""
        bg = np.full((128, 128, 3), (180, 182, 184), dtype=np.uint8)
        bg[84:128, :] = (135, 138, 140)  # 회색 책상
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        clf.reset_background(bg)
        clf.enroll_class("paper_cup_with_lid", [_render_synth_object(bg, "cgv_red", True)])

        # 임계 경계 근처의 작고 얇은 흰 티스푼을 여러 프레임 올려둠 (update_background=True)
        spoon = bg.copy()
        spoon[92:98, 56:88] = (232, 234, 238)
        for _ in range(30):
            clf.predict(spoon, update_background=True)

        # 티스푼을 치운 원래 빈 화면 -> 잔상 없이 반드시 EMPTY로 복귀
        after = clf.predict(bg, update_background=False)
        self.assertEqual(after.status, "EMPTY", msg=f"ghost imprint stuck after removal: {after}")

    def test_v1_shift_invariance_cast_shadow_metallic_can_and_v2_multi_object(self) -> None:
        """V1 3x3 이동 불변성 + 물리 그림자 억제 + 금속 코카콜라 캔 OOD 차단 + V2/IOR 겹침 다중 객체 분리 검증."""
        bg = np.full((128, 128, 3), (225, 226, 228), dtype=np.uint8)  # 흰색 무광 보드
        bg[0:86, 98:128] = (72, 74, 78)  # 우측 보드 끝 경계
        bg[86:128, :] = (130, 132, 135)  # 회색 책상
        bg[96:128, :] = (42, 76, 64)  # 초록 컨베이어 벨트

        def _render_cgv_cup(dx: int = 0) -> np.ndarray:
            im = bg.copy()
            u0, u1 = 44 + dx, 84 + dx
            im[44:116, u0:u1] = (205, 28, 32)  # 무광 빨간 영화관 종이컵 (h=72, w=40)
            im[34:46, u0 - 2 : u1 + 2] = (240, 240, 242)  # 흰 뚜껑
            mid = (u0 + u1) // 2
            im[6:34, mid - 2 : mid + 2] = (18, 18, 22)  # 검은 빨대
            return im

        clf = Stage0CupClassifier(stage0_onnx_path=None)
        clf.reset_background([bg, bg, bg])
        clf.enroll_class(
            "paper_cup_with_lid",
            [_render_cgv_cup(d) for d in (-4, 0, 4)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
        )

        # 1) V1 이동 불변성: 카메라·흰 보드가 ±2px(실물 ~3mm) 평행이동해도 OTHER_TRASH 없이 EMPTY 유지
        shifted = np.pad(bg, ((0, 0), (2, 0), (0, 0)), mode="edge")[:, :-2, :]
        p_shift = clf.predict(shifted)
        self.assertEqual(p_shift.status, "EMPTY", msg=f"micro-shift falsely triggered {p_shift}")

        # 2) 물리 그림자 억제: (a) 무채색 그림자 + (b) 실내 파란빛 색온도 편이가 섞인 부드러운 손 그림자 -> 모두 EMPTY
        shadowed = bg.copy().astype(np.float32)
        shadowed[55:115, 35:90] *= 0.65
        p_sh = clf.predict(np.clip(shadowed, 0, 255).astype(np.uint8))
        self.assertEqual(p_sh.status, "EMPTY", msg=f"cast shadow falsely triggered {p_sh}")

        import cv2
        m_sh = np.zeros((128, 128), dtype=np.float32)
        m_sh[42:118, 28:92] = 1.0
        m_sh = cv2.GaussianBlur(m_sh, (17, 17), 4.5)
        blue_sh = bg.astype(np.float32) * (1.0 - m_sh[..., None] * np.array([0.45, 0.40, 0.30], dtype=np.float32))
        p_bsh = clf.predict(np.clip(blue_sh, 0, 255).astype(np.uint8))
        self.assertEqual(p_bsh.status, "EMPTY", msg=f"blue-tinted soft shadow falsely triggered {p_bsh}")

        # 3) 유광 금속 코카콜라 캔 (키가 35% 작고 + 정반사 세로 하이라이트 줄무늬) -> OTHER_TRASH
        can = bg.copy()
        can[66:116, 48:78] = (200, 22, 26)  # h=50, w=30 (종이컵보다 훨씬 작음)
        can[66:116, 56:62] = (248, 246, 246)  # 강한 세로 금속 정반사(specular)
        can[60:67, 49:77] = (185, 188, 192)  # 은색 알루미늄 뚜껑
        p_can = clf.predict(can)
        self.assertEqual(p_can.status, "OTHER_TRASH", msg=f"metallic Coke can not rejected: {p_can}")
        self.assertFalse(p_can.is_cup)

        # 4) V2 경계 분할 + 편향 경쟁 + IOR(NMS): 빨간 컵 옆에 작은 흰 컵이 맞닿아 겹쳐도 2개 동시 분리 탐지
        overlap = _render_cgv_cup(dx=14)  # 우측(u=58..98)에 빨간 CGV 컵
        overlap[72:116, 16:59] = (242, 242, 240)  # 좌측(u=16..59)에 맞닿은 작은 흰 컵
        overlap[72:76, 16:59] = (175, 175, 178)  # 작은 흰 컵 테두리
        dets = clf.predict_multi(overlap)
        self.assertGreaterEqual(len(dets), 2, msg=f"expected >=2 split objects, got {dets}")
        self.assertTrue(any(d.status == "paper_cup_with_lid" and d.is_cup for d in dets), msg=f"cup missed in overlap: {dets}")
        self.assertTrue(any(d.status == "OTHER_TRASH" and not d.is_cup for d in dets), msg=f"secondary trash missed: {dets}")

    def test_wide_lighting_and_multi_bg_modes_and_containment_nms(self) -> None:
        """광범위 조명 변화(-35%/+45%) 내성 + 다중 배경 모드 추가 + 단일 물체 내부 중첩 박스 억제 검증."""
        bg = np.full((128, 128, 3), (170, 172, 174), dtype=np.uint8)
        bg[88:128, :] = (42, 76, 64)
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        clf.reset_background([bg, bg, bg])

        cup = bg.copy()
        cup[40:112, 44:84] = (205, 28, 32)
        cup[30:42, 42:86] = (240, 240, 242)
        cup[8:30, 62:66] = (18, 18, 22)
        clf.enroll_class("paper_cup_with_lid", [cup], cup_type="paper_cup", is_cup=True, has_lid=True)

        # 1) 광범위 조명 변화 (-35% 어두워짐, +45% 밝아짐) -> EMPTY 유지
        dim = np.clip(bg.astype(np.float32) * 0.65, 0, 255).astype(np.uint8)
        bright = np.clip(bg.astype(np.float32) * 1.45, 0, 255).astype(np.uint8)
        self.assertEqual(clf.predict(dim).status, "EMPTY")
        self.assertEqual(clf.predict(bright).status, "EMPTY")

        # 2) 보드가 크게 이동한 새 빈 화면을 add_background_mode로 추가 -> 기존·신규 빈 화면 둘 다 EMPTY!
        bg_moved = bg.copy()
        bg_moved[0:88, 64:128] = (40, 95, 165)  # 파워서플라이 파란 영역 노출
        n_modes = clf.add_background_mode([bg_moved, bg_moved, bg_moved])
        self.assertEqual(n_modes, 2)
        self.assertEqual(clf.predict(bg).status, "EMPTY")
        self.assertEqual(clf.predict(bg_moved).status, "EMPTY")
        # 보드가 이동한 뒤에도 실제 컵은 여전히 정상 판별
        cup_on_orig = clf.predict(cup)
        self.assertEqual(cup_on_orig.status, "paper_cup_with_lid")

        # 3) 내부에 빈 구멍/조각이 생기는 미등록 투명 주황 컵 -> 중첩 박스 4개 대신 깔끔하게 1개 OTHER_TRASH
        orange_cup = bg.copy()
        orange_cup[60:112, 42:86] = (210, 105, 38)
        orange_cup[14:50, 56:62] = (220, 95, 30)  # 주황 빨대 (중간 틈 존재)
        dets = clf.predict_multi(orange_cup)
        non_empty = [d for d in dets if d.status != "EMPTY"]
        self.assertLessEqual(len(non_empty), 2, msg=f"too many nested boxes: {non_empty}")
        self.assertTrue(all(not d.is_cup for d in non_empty))

    def test_bg_free_resonance_unseen_background_and_no_reset_bg(self) -> None:
        """배경 차분 없이(Option A: reset_background 미호출 / Option B: 배경 완전 교체) 컵 공명 탐지 및 OOD 차단 검증."""
        # 배경 A (회색 벽 + 초록 벨트)
        bg_a = np.full((128, 128, 3), (172, 174, 176), dtype=np.uint8)
        bg_a[88:128, :] = (40, 78, 62)

        # 완전히 다른 배경 B (파란 장비 + 나무 테이블 + 대각선 무늬 — 배경 A와 완전 이질적)
        yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
        bg_b = np.zeros((128, 128, 3), dtype=np.uint8)
        bg_b[:80, :, 0] = np.clip(55 + 18 * np.sin((xx[:80] + yy[:80]) / 7.0), 0, 255).astype(np.uint8)
        bg_b[:80, :, 1] = np.clip(88 + 14 * np.cos(xx[:80] / 6.0), 0, 255).astype(np.uint8)
        bg_b[:80, :, 2] = np.clip(145 + 20 * np.sin(yy[:80] / 8.0), 0, 255).astype(np.uint8)
        bg_b[80:, :] = (128, 98, 72)

        def _draw_red_cup(canvas: np.ndarray, dx: int = 0) -> np.ndarray:
            img = canvas.copy()
            u0, u1 = 44 + dx, 84 + dx
            img[42:112, u0:u1] = (205, 28, 32)  # 빨간 종이컵 몸통
            img[32:44, u0 - 2 : u1 + 2] = (240, 240, 242)  # 흰 뚜껑
            mid = (u0 + u1) // 2
            img[10:32, mid - 2 : mid + 2] = (20, 20, 24)  # 검은 빨대
            return img

        # 1) Option A (암캠 모드): reset_background()를 한 번도 호출하지 않고 바로 등록 & 추론!
        clf_arm = Stage0CupClassifier(
            cfg=CupClassifierConfig(detect_other_trash=False),
            stage0_onnx_path=None,
        )
        clf_arm.enroll_class(
            "paper_cup_with_lid",
            [_draw_red_cup(bg_a, dx=0)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
        )
        # 완전히 처음 보는 빈 배경 B -> 비타깃(OTHER_TRASH, is_cup=False, 오탐 0)
        p_empty_b = clf_arm.predict(bg_b)
        self.assertFalse(p_empty_b.is_cup, msg=f"false positive on unseen empty bg_b: {p_empty_b}")
        self.assertEqual(p_empty_b.status, "OTHER_TRASH", msg=f"expected OTHER_TRASH in bg_free: {p_empty_b}")
        # 완전히 처음 보는 배경 B + 옆으로 크게 이동(dx=+14)한 컵 -> 배경 차분 없이 공명 탐지!
        p_cup_b = clf_arm.predict(_draw_red_cup(bg_b, dx=14))
        self.assertEqual(p_cup_b.status, "paper_cup_with_lid", msg=f"missed cup on unseen bg_b: {p_cup_b}")
        self.assertTrue(p_cup_b.is_cup)
        self.assertLess(p_cup_b.latency_ms, 80.0)

        # 대형 팝콘통(부분 크롭 방지) & 유광 금속 캔 -> 컵으로 오탐 금지
        popcorn_b = _render_synth_object(bg_b, "popcorn")
        p_pop_b = clf_arm.predict(popcorn_b)
        self.assertFalse(p_pop_b.is_cup, msg=f"popcorn falsely matched as cup in bg_free: {p_pop_b}")

        can_b = bg_b.copy()
        can_b[66:114, 48:78] = (200, 22, 26)
        can_b[66:114, 56:62] = (248, 246, 246)
        can_b[60:67, 49:77] = (185, 188, 192)
        p_can_b = clf_arm.predict(can_b)
        self.assertFalse(p_can_b.is_cup, msg=f"metallic can falsely matched as cup in bg_free: {p_can_b}")

        # 2) Option B (벨트캠 하이브리드): bg_a로 배경을 기억해 뒀는데 갑자기 bg_b로 배경이 통째로 바뀐 상황!
        clf_belt = Stage0CupClassifier(stage0_onnx_path=None)
        clf_belt.reset_background([bg_a, bg_a, bg_a])
        clf_belt.enroll_class(
            "paper_cup_with_lid",
            [_draw_red_cup(bg_a, dx=0)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
        )
        # 배경 차분은 완전히 깨졌지만 Option B 하이브리드 공명 경로가 배경 B 위의 컵을 그대로 구제!
        p_rescue = clf_belt.predict(_draw_red_cup(bg_b, dx=-14))
        self.assertEqual(p_rescue.status, "paper_cup_with_lid", msg=f"Option B hybrid failed to rescue cup: {p_rescue}")
        self.assertTrue(p_rescue.is_cup)
        dets_rescue = clf_belt.predict_multi(_draw_red_cup(bg_b, dx=-14))
        self.assertTrue(
            any(d.status == "paper_cup_with_lid" and d.is_cup for d in dets_rescue),
            msg=f"Option B predict_multi failed to rescue cup: {dets_rescue}",
        )

        # 3) rect_260 사각형 Coarse 템플릿 저장/복원(save_bank -> load_bank) 및 3단계 스케일 내성 검증
        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "rect260_bank.npz"
            clf_arm.save_bank(bank_path)
            clf_reloaded = Stage0CupClassifier(
                cfg=CupClassifierConfig(detect_other_trash=False),
                stage0_onnx_path=None,
            )
            clf_reloaded.load_bank(bank_path)
            self.assertEqual(len(clf_reloaded.rect_queries), len(clf_reloaded.val_queries))
            self.assertEqual(clf_reloaded.rect_queries[0].shape[1], 260)
            p_re = clf_reloaded.predict(_draw_red_cup(bg_b, dx=-10))
            self.assertEqual(p_re.status, "paper_cup_with_lid")
            self.assertTrue(p_re.is_cup)

    def test_negative_slot_256_cap_preserves_new_shot_and_blocks_in_bg_free(self) -> None:
        """오답 슬롯 256개 확장 + 상한 도달 시 최신 1클릭 원본 보존 + 이질적 오답 군집에서도 1-NN 즉시 차단 검증."""
        bg = np.full((128, 128, 3), (172, 174, 176), dtype=np.uint8)
        bg[88:128, :] = (40, 78, 62)

        cup = bg.copy()
        cup[42:112, 44:84] = (205, 28, 32)
        cup[32:44, 42:86] = (240, 240, 242)
        cup[10:32, 62:66] = (20, 20, 24)

        # 컵과 비슷한 빨간색·크기를 가진 헷갈리는 오답 물체 (파란 라벨 띠 + 노란 캡)
        tricky = bg.copy()
        tricky[42:112, 44:84] = (200, 32, 36)
        tricky[62:82, 44:84] = (35, 95, 210)
        tricky[32:44, 46:82] = (235, 210, 45)

        clf = Stage0CupClassifier(
            cfg=CupClassifierConfig(max_negative_exemplars=256, detect_other_trash=False),
            stage0_onnx_path=None,
        )
        clf.enroll_class("paper_cup_with_lid", [cup], cup_type="paper_cup", is_cup=True, has_lid=True)

        # 서로 다른 이질적 오답 120장(96 상한 초과, 256 이하) 먼저 등록
        rng = np.random.default_rng(7)
        diverse_negs = []
        for k in range(120):
            img = bg.copy()
            col = rng.integers(30, 235, size=3, dtype=np.uint8)
            x0 = int(28 + (k % 12) * 3)
            img[50:110, x0 : x0 + 34] = col
            diverse_negs.append(img)
        clf.enroll_class("not_cup_live", diverse_negs, is_cup=False)
        neg_idx = clf.class_names.index("not_cup_live")
        # 온라인 중복 억제 + Bounded Coreset 압축으로 120장 이질적 오답이 정예 보초로 압축되면서도 1클릭 오답 차단이 유지됨
        self.assertGreaterEqual(len(clf.val_queries[neg_idx]), 10)
        self.assertLessEqual(len(clf.val_queries[neg_idx]), 256)

        # 헷갈리는 물체를 1클릭(1장) 추가 등록 -> 상한 도달/이질적 군집 상태에서도 즉시 차단, 진짜 컵은 유지
        clf.enroll_class("not_cup_live", [tricky], is_cup=False)
        self.assertFalse(clf.predict_bg_free(tricky)[0].is_cup)
        self.assertEqual(clf.predict_bg_free(cup)[0].status, "paper_cup_with_lid")

    def test_foveated_head_lid_disambiguation_and_metallic_tumbler_gloss_gate(self) -> None:
        """몸통 로고 회전에 흔들리지 않는 중심와 상단(row 0~1) 뚜껑 O/X 판별 + 무채색 유광 금속 텀블러 차단 검증."""
        bg = np.full((128, 128, 3), (170, 174, 178), dtype=np.uint8)
        bg[92:128, :] = (40, 76, 62)

        def _make_cup(has_lid: bool, logo_side: str = "front") -> np.ndarray:
            img = bg.copy()
            img[44:114, 42:86] = (205, 28, 32)  # 빨간 몸통
            if logo_side == "front":
                img[62:96, 52:76] = (238, 238, 240)  # 앞면 흰 로고 띠
            else:
                img[66:92, 46:60] = (235, 210, 85)  # 뒷면 노란 캐릭터 패턴
            if has_lid:
                img[30:46, 40:88] = (242, 242, 244)  # 흰 뚜껑
                img[8:30, 62:66] = (18, 18, 22)      # 검은 빨대
            else:
                img[40:46, 42:86] = (45, 38, 38)     # 열린 컵 어두운 내부
            return img

        clf = Stage0CupClassifier(
            cfg=CupClassifierConfig(detect_other_trash=False),
            stage0_onnx_path=None,
        )
        # 뚜껑O는 앞면만 등록, 뚜껑X는 뒷면만 등록한 극단적 로고 교차 상황에서도 상단 중심와 판별로 뚜껑 정확 구분!
        clf.enroll_class("paper_cup_with_lid", [_make_cup(True, "front")], cup_type="paper_cup", is_cup=True, has_lid=True)
        clf.enroll_class("paper_cup_no_lid", [_make_cup(False, "back")], cup_type="paper_cup", is_cup=True, has_lid=False)

        # 뚜껑O + 뒷면 로고(몸통은 no_lid와 같지만 뚜껑이 있음) -> paper_cup_with_lid 확정!
        p_lid_back = clf.predict_bg_free(_make_cup(True, "back"))[0]
        self.assertEqual(p_lid_back.status, "paper_cup_with_lid", msg=f"lid+back misclassified: {p_lid_back}, dbg={clf.last_debug}")
        self.assertTrue(p_lid_back.has_lid)

        # 뚜껑X + 앞면 로고(몸통은 with_lid와 같지만 뚜껑이 없음) -> paper_cup_no_lid 확정!
        p_nolid_front = clf.predict_bg_free(_make_cup(False, "front"))[0]
        self.assertEqual(p_nolid_front.status, "paper_cup_no_lid", msg=f"nolid+front misclassified: {p_nolid_front}, dbg={clf.last_debug}")
        self.assertFalse(p_nolid_front.has_lid)

        # 어두운 무채색 스테인리스 금속 텀블러(저채도 + 강한 세로 정반사 하이라이트) -> V4 광택 > 0.15 검출 확인
        from vision.cup_classifier import _compute_wall_gloss
        tumbler = bg.copy()
        tumbler[36:114, 44:84] = (72, 74, 78)        # 어두운 스테인리스 몸통 (저채도, p50_v < 165)
        tumbler[36:114, 58:66] = (242, 244, 246)     # 강한 세로 금속 정반사 띠
        mask64 = np.zeros((64, 64), dtype=bool)
        mask64[18:57, 22:42] = True
        gl = _compute_wall_gloss(tumbler, mask64, 22, 18, 41, 56)
        self.assertGreater(gl, 0.18, msg=f"metallic tumbler gloss too low: {gl}")

    def test_bg_free_color_ood_gate_and_hard_negative_subwindow_harvesting(self) -> None:
        """52D 순수 색대립 OOD 게이트(베이지 우유팩 차단) + 비컵 1클릭 오탐 부분 윈도우 자동 수확 검증."""
        bg = np.full((128, 128, 3), (150, 154, 158), dtype=np.uint8)
        bg[92:128, :] = (40, 74, 62)

        red_cup = bg.copy()
        red_cup[36:112, 42:86] = (205, 26, 30)
        red_cup[54:74, 52:76] = (242, 240, 238)

        # 같은 크기·윤곽이지만 베이지색 우유팩 -> 색대립 게이트로 즉시 OTHER_TRASH 차단
        beige_carton = bg.copy()
        beige_carton[36:112, 42:86] = (205, 186, 152)
        beige_carton[54:74, 52:76] = (55, 45, 38)

        clf = Stage0CupClassifier()
        clf.enroll_class("paper_cup_no_lid", [red_cup], cup_type="paper_cup", is_cup=True, has_lid=False)
        self.assertEqual(clf.predict_bg_free(red_cup)[0].status, "paper_cup_no_lid")
        self.assertFalse(clf.predict_bg_free(beige_carton)[0].is_cup)

        # 비슷한 빨간 코카콜라 캔 1클릭 오답 학습 -> 오탐 부분 윈도우까지 수확해 즉시 차단, 원본 컵 유지
        red_can = bg.copy()
        red_can[42:112, 46:82] = (195, 24, 28)
        red_can[36:43, 46:82] = (178, 182, 186)
        red_can[52:96, 62:68] = (246, 246, 248)
        clf.enroll_class("not_cup_live", [red_can], cup_type="OTHER_TRASH", is_cup=False)
        self.assertFalse(clf.predict_bg_free(red_can)[0].is_cup)
        self.assertEqual(clf.predict_bg_free(red_cup)[0].status, "paper_cup_no_lid")

    def test_negative_bounded_coreset_and_no_encroachment_guard(self) -> None:
        """과제 1: 오답 슬롯 Bounded Coreset(상한 48장 자동 압축 + 중복 억제) 및 컵 영역 침범 차단 검증."""
        from vision.cup_classifier import _condense_negative_coreset, _l2_normalize_np

        rng = np.random.default_rng(42)
        # 1) 80개의 서로 다른 오답 벡터를 누적해도 Coreset 상한(48)을 절대 넘지 않음
        vq_all = _l2_normalize_np(rng.standard_normal((80, 308)).astype(np.float32), axis=-1)
        rq_all = _l2_normalize_np(vq_all[:, :260], axis=-1)
        out_vq, out_rq = _condense_negative_coreset(None, None, vq_all, rq_all, max_cap=48)
        self.assertEqual(len(out_vq), 48)
        self.assertEqual(len(out_rq), 48)

        # 2) 거의 동일한 벡터 30회 연사(cos >= 0.96) -> 중복 억제로 1개로 유지
        base = vq_all[0]
        dups = _l2_normalize_np(
            base[None, :] + 0.01 * rng.standard_normal((30, 308)).astype(np.float32), axis=-1
        )
        dup_rq = _l2_normalize_np(dups[:, :260], axis=-1)
        d_vq, _ = _condense_negative_coreset(None, None, dups, dup_rq, max_cap=48, dedup_cos=0.96)
        self.assertEqual(len(d_vq), 1)

        # 3) 실수로 등록된 진짜 컵을 [✕ 컵 아님]으로 등록 시도 -> No-Encroachment Gate가 차단
        bg = np.full((128, 128, 3), (150, 154, 158), dtype=np.uint8)
        bg[92:128, :] = (40, 74, 62)
        red_cup = bg.copy()
        red_cup[36:112, 42:86] = (205, 26, 30)
        red_cup[28:38, 40:88] = (242, 242, 244)
        clf = Stage0CupClassifier(stage0_onnx_path=None)
        clf.enroll_class("paper_cup_with_lid", [red_cup], cup_type="paper_cup", is_cup=True, has_lid=True)
        with self.assertRaises(RuntimeError) as ctx:
            clf.enroll_class("not_cup_live", [red_cup], cup_type="OTHER_TRASH", is_cup=False)
        self.assertIn("침범 보호", str(ctx.exception))

    def test_part_binding_color_gate_blocks_hand_can_fusion(self) -> None:
        """과제 2: 진짜 (20,4,3) V4 부위 결속 색대립 게이트 — 흰 뚜껑 빨간 컵 통과, 상단 살색(손)+하단 빨간 캔 합체 차단."""
        bg = np.full((128, 128, 3), (145, 148, 152), dtype=np.uint8)
        bg[92:128, :] = (38, 72, 60)

        # 진짜 컵: 흰 뚜껑(상단) + 빨간 몸통(중~하단) + 흰 로고
        real_cup = bg.copy()
        real_cup[46:112, 42:86] = (205, 28, 30)
        real_cup[64:84, 54:74] = (240, 240, 242)
        real_cup[28:46, 40:88] = (238, 240, 244)

        # 손+빨간 캔 합체: 상단이 따뜻한 살색(Y-B+ 강함) + 하단이 빨간 캔
        hand_can = bg.copy()
        hand_can[54:112, 46:82] = (198, 26, 28)
        hand_can[24:56, 38:92] = (212, 162, 120)

        clf = Stage0CupClassifier(stage0_onnx_path=None)
        clf.enroll_class("paper_cup_with_lid", [real_cup], cup_type="paper_cup", is_cup=True, has_lid=True)
        p_cup = clf.predict_bg_free(real_cup)[0]
        self.assertTrue(p_cup.is_cup, msg=f"real cup missed: {p_cup}, dbg={clf.last_debug}")

        p_hc = clf.predict_bg_free(hand_can)[0]
        self.assertFalse(p_hc.is_cup, msg=f"hand+can fusion falsely accepted as cup: {p_hc}, dbg={clf.last_debug}")

    def test_cross_background_bilateral_ring_and_interior_fill_invariance(self) -> None:
        """흰 폼보드 등록 컵이 좌(어두운 책상)·우(파란 파워서플라이) 이질 배경으로 바뀌어도 재등록 없이 판별됨을 검증."""
        # 배경 1: 균일 흰 폼보드 + 녹색 벨트
        bg_white = np.full((128, 128, 3), (235, 236, 238), dtype=np.uint8)
        bg_white[102:128, :] = (38, 74, 60)

        # 배경 2: 좌측 어두운 회색 책상 + 우측 선명한 파란 파워서플라이 (극단적 좌/우 이질 배경)
        bg_split = np.full((128, 128, 3), (62, 66, 70), dtype=np.uint8)
        bg_split[:102, 64:] = (28, 86, 195)
        bg_split[102:128, :] = (32, 58, 48)

        def _draw_logo_cup(canvas: np.ndarray) -> np.ndarray:
            img = canvas.copy()
            img[44:112, 42:86] = (205, 26, 30)      # 빨간 몸통
            img[62:86, 52:76] = (238, 238, 240)     # 가운데 흰 캐릭터 로고 (흰 배경과 동일 색!)
            img[30:44, 40:88] = (238, 240, 242)     # 흰 뚜껑
            img[10:30, 62:66] = (22, 22, 26)        # 검은 빨대
            return img

        # 1) 흰 폼보드에서만 등록 -> 이질 배경(어두운 책상+파란 장비)에서 재등록 없이 즉시 판별!
        clf_w2d = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf_w2d.enroll_class("paper_cup_with_lid", [_draw_logo_cup(bg_white)], cup_type="paper_cup", is_cup=True, has_lid=True)
        p_d = clf_w2d.predict(_draw_logo_cup(bg_split))
        self.assertTrue(p_d.is_cup, msg=f"white->split transfer failed: {p_d}, dbg={clf_w2d.last_debug}")
        self.assertEqual(p_d.status, "paper_cup_with_lid")
        self.assertFalse(clf_w2d.predict(bg_split).is_cup)

        # 2) 반대로 이질 배경에서만 등록 -> 흰 폼보드에서 재등록 없이 즉시 판별!
        clf_d2w = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf_d2w.enroll_class("paper_cup_with_lid", [_draw_logo_cup(bg_split)], cup_type="paper_cup", is_cup=True, has_lid=True)
        p_w = clf_d2w.predict(_draw_logo_cup(bg_white))
        self.assertTrue(p_w.is_cup, msg=f"split->white transfer failed: {p_w}, dbg={clf_d2w.last_debug}")
        self.assertEqual(p_w.status, "paper_cup_with_lid")
        self.assertFalse(clf_d2w.predict(bg_white).is_cup)

    def test_manifold_vb6_ridge_save_load_roundtrip(self) -> None:
        """140D VB6+Global 단일 매니폴드 PCA 잔차 + 닫힌해 Ridge 엔진의 저장/복원(`allow_pickle=False`) 및 분류 일관성 검증."""
        bg = np.full((128, 128, 3), (175, 178, 182), dtype=np.uint8)
        bg[92:128, :] = (40, 76, 62)

        def _cup(has_lid: bool, dx: int = 0) -> np.ndarray:
            im = bg.copy()
            u0, u1 = 42 + dx, 84 + dx
            im[44:112, u0:u1] = (205, 28, 32)
            if has_lid:
                im[30:44, u0 - 2 : u1 + 2] = (240, 242, 244)
                mid = (u0 + u1) // 2
                im[8:30, mid - 2 : mid + 2] = (20, 20, 24)
            return im

        clf = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf.enroll_class("paper_cup_with_lid", [_cup(True, d) for d in (-4, 0, 4)], cup_type="paper_cup", is_cup=True, has_lid=True)
        clf.enroll_class("paper_cup_no_lid", [_cup(False, d) for d in (-4, 0, 4)], cup_type="paper_cup", is_cup=True, has_lid=False)
        self.assertTrue(clf.manifold.is_ready)

        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "manifold_bank.npz"
            clf.save_bank(bank_path)
            clf2 = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
            clf2.load_bank(bank_path)
            self.assertTrue(clf2.manifold.is_ready)
            self.assertEqual(clf2.manifold.cup_labels, clf.manifold.cup_labels)

            p_lid = clf2.predict_bg_free(_cup(True, dx=6))[0]
            p_nolid = clf2.predict_bg_free(_cup(False, dx=-6))[0]
            p_empty = clf2.predict_bg_free(bg)[0]
            self.assertEqual(p_lid.status, "paper_cup_with_lid")
            self.assertIn("manifold", p_lid.backend)
            self.assertEqual(p_nolid.status, "paper_cup_no_lid")
            self.assertFalse(p_empty.is_cup)

        # 등록 시 컵을 좌/중/우로 크게 옮겨 찍어도(dx=-18, 0, +18) 프레임별 자동 센터링으로 깨지지 않음
        clf_mv = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf_mv.enroll_class(
            "paper_cup_with_lid",
            [_cup(True, d) for d in (-18, 0, 18)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
        )
        p_mv = clf_mv.predict_bg_free(_cup(True, dx=10))[0]
        self.assertEqual(p_mv.status, "paper_cup_with_lid", msg=f"multi-position enroll failed: {p_mv}, dbg={clf_mv.last_debug}")
        self.assertFalse(clf_mv.predict_bg_free(bg)[0].is_cup)

        # Dual vs Primal Balanced Ridge 수학적 완전 동치 검증 (N < D)
        from vision.cup_manifold import solve_balanced_ridge

        rng = np.random.default_rng(7)
        X_small = rng.standard_normal((24, 140)).astype(np.float32)
        y_small = np.array([0] * 10 + [1] * 14, dtype=np.int32)
        mu_d, W_d, b_d = solve_balanced_ridge(X_small, y_small, k=2, reg=0.20)
        # 직접 Primal 정규방정식과 비교
        w = np.where(y_small == 0, 0.5 / 10.0, 0.5 / 14.0)
        Xc = (X_small - mu_d).astype(np.float64)
        Y = np.eye(2)[y_small]
        Yc = Y - (w @ Y)[None, :]
        A = Xc.T @ (Xc * w[:, None])
        lam = max(1e-5, 0.20 * max(float(np.trace(A)), 1e-4) / 2.0)
        W_p = np.linalg.solve(A + lam * np.eye(140), Xc.T @ (Yc * w[:, None])).astype(np.float32)
        np.testing.assert_allclose(W_d, W_p, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(b_d, np.array([0.5, 0.5], dtype=np.float32), atol=1e-5)

        # 다중 슬롯(짧은 no_lid 먼저 + 긴 with_lid 나중) 등록 시 win_wh 통일 및 이질 배경(Cross-BG) 리콜 유지
        bg_alt = np.full((128, 128, 3), (232, 234, 236), dtype=np.uint8)
        bg_alt[96:128, :] = (36, 68, 56)

        def _cup_on(canvas: np.ndarray, has_lid: bool, dx: int = 0) -> np.ndarray:
            im = canvas.copy()
            u0, u1 = 42 + dx, 84 + dx
            im[46:114, u0:u1] = (205, 28, 32)
            if has_lid:
                im[32:46, u0 - 2 : u1 + 2] = (240, 242, 244)
                mid = (u0 + u1) // 2
                im[10:32, mid - 2 : mid + 2] = (20, 20, 24)
            return im

        clf_x = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf_x.enroll_class("paper_cup_no_lid", [_cup_on(bg, False, d) for d in (-4, 0, 4)], cup_type="paper_cup", is_cup=True, has_lid=False)
        clf_x.enroll_class("paper_cup_with_lid", [_cup_on(bg, True, d) for d in (-4, 0, 4)], cup_type="paper_cup", is_cup=True, has_lid=True)
        p_x_nl = clf_x.predict_bg_free(_cup_on(bg_alt, False, dx=4))[0]
        p_x_wl = clf_x.predict_bg_free(_cup_on(bg_alt, True, dx=-4))[0]
        self.assertEqual(p_x_nl.status, "paper_cup_no_lid", msg=f"cross-bg no_lid failed: {p_x_nl}, dbg={clf_x.last_debug}")
        self.assertEqual(p_x_wl.status, "paper_cup_with_lid", msg=f"cross-bg with_lid failed: {p_x_wl}, dbg={clf_x.last_debug}")

    def test_manifold_local_min_watershed_prevents_single_cup_double_box(self) -> None:
        """단일 컵 잔차 계곡 경사면의 이중 박스 오탐 차단 + 인접/분리 2컵 동시 탐지 유지 검증."""
        bg = np.full((128, 128, 3), (175, 178, 182), dtype=np.uint8)
        bg[92:128, :] = (40, 76, 62)

        def _draw_cup(im: np.ndarray, cx: int) -> np.ndarray:
            u0, u1 = cx - 20, cx + 20
            im[44:114, u0:u1] = (205, 28, 32)
            im[32:44, u0 - 2 : u1 + 2] = (240, 242, 244)
            im[10:32, cx - 2 : cx + 2] = (20, 20, 24)
            return im

        clf = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf.enroll_class(
            "paper_cup_with_lid",
            [_draw_cup(bg.copy(), 64), _draw_cup(bg.copy(), 64)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
        )

        # 단일 컵(좌/중/우): IoU 반경 바깥 경사면이 가짜 2번째 박스로 튀지 않고 정확히 1개만 반환
        for cx in (42, 64, 80):
            dets = [d for d in clf.predict_bg_free(_draw_cup(bg.copy(), cx)) if d.is_cup]
            self.assertEqual(len(dets), 1, msg=f"single cup at cx={cx} produced duplicate boxes: {dets}")

        # 고대비 흰 로고 줄무늬가 좌/우로 회전한 넓은 단일 컵에서도 이중 박스(IoU≈0.34, dx≈0.45w) 차단
        def _draw_logo_wide_cup(logo_side: int = 0) -> np.ndarray:
            im = bg.copy()
            im[38:118, 18:106] = (205, 28, 32)
            im[24:38, 14:110] = (240, 242, 244)
            im[4:24, 58:64] = (20, 20, 24)
            # 대각선 흰 로고(코카콜라 등)를 좌/중/우에 배치해 국소 잔차 봉우리 유발
            lx = 34 if logo_side < 0 else (76 if logo_side > 0 else 56)
            for row in range(44, 112):
                col = int(np.clip(lx + (row - 78) // 3, 22, 98))
                im[row, col - 5 : col + 5] = (245, 245, 245)
            return im

        clf_logo = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf_logo.enroll_class(
            "paper_cup_with_lid",
            [_draw_logo_wide_cup(0), _draw_logo_wide_cup(0)],
            cup_type="paper_cup",
            is_cup=True,
            has_lid=True,
        )
        for side in (-1, 0, 1):
            dets_l = [d for d in clf_logo.predict_bg_free(_draw_logo_wide_cup(side)) if d.is_cup]
            self.assertEqual(len(dets_l), 1, msg=f"rotated logo cup (side={side}) produced duplicate boxes: {dets_l}")

        # 실제 2컵(분리 및 2px 간격 밀착): 분수령 능선이 존재하므로 2개 모두 유지, 3번째 유령 박스 없음
        dets_sep = [d for d in clf.predict_bg_free(_draw_cup(_draw_cup(bg.copy(), 32), 92)) if d.is_cup]
        self.assertEqual(len(dets_sep), 2, msg=f"separated 2 cups expected 2 boxes, got: {dets_sep}")

        dets_touch = [d for d in clf.predict_bg_free(_draw_cup(_draw_cup(bg.copy(), 42), 84)) if d.is_cup]
        self.assertEqual(len(dets_touch), 2, msg=f"touching 2 cups expected 2 boxes, got: {dets_touch}")

    def test_multi_target_independent_manifolds_and_negative_ior(self) -> None:
        """이질적 다중 타깃(빨간 컵 + 투명/파란 페트병) 동시 등록 시 타깃별 독립 매니폴드·Negative-IOR로 기타쓰레기 오탐을 차단한다."""
        bg = np.full((128, 128, 3), (178, 180, 184), dtype=np.uint8)
        bg[92:128, :] = (38, 74, 60)

        def _red_cup(has_lid: bool, dx: int = 0) -> np.ndarray:
            im = bg.copy()
            u0, u1 = 42 + dx, 84 + dx
            im[44:112, u0:u1] = (205, 28, 32)
            if has_lid:
                im[30:44, u0 - 2 : u1 + 2] = (240, 242, 244)
                mid = (u0 + u1) // 2
                im[8:30, mid - 2 : mid + 2] = (22, 22, 26)
            return im

        def _blue_bottle(dx: int = 0) -> np.ndarray:
            im = bg.copy()
            u0, u1 = 46 + dx, 80 + dx
            im[34:114, u0:u1] = (220, 232, 240)
            im[56:88, u0:u1] = (46, 138, 215)
            im[20:34, u0 + 8 : u1 - 8] = (242, 244, 248)
            return im

        def _silver_can(dx: int = 0) -> np.ndarray:
            im = bg.copy()
            u0, u1 = 46 + dx, 82 + dx
            im[52:114, u0:u1] = (158, 162, 168)
            im[64:84, u0 + 6 : u1 - 6] = (62, 148, 86)
            return im

        def _beige_box(dx: int = 0) -> np.ndarray:
            im = bg.copy()
            u0, u1 = 36 + dx, 92 + dx
            im[42:114, u0:u1] = (182, 152, 114)
            return im

        clf = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
        clf.enroll_class("t_cgv001_lid", [_red_cup(True, d) for d in (-4, 0, 4)], is_cup=True, has_lid=True)
        clf.enroll_class("t_cgv001_nolid", [_red_cup(False, d) for d in (-4, 0, 4)], is_cup=True, has_lid=False)
        clf.enroll_class("t_tor001_lid", [_blue_bottle(d) for d in (-4, 0, 4)], is_cup=True, has_lid=True)
        clf.enroll_class("not_cup_can01", [_silver_can(d) for d in (-4, 0, 4)], is_cup=False)

        self.assertEqual(set(clf.manifold.group_manifolds.keys()), {"t_cgv001", "t_tor001"})

        with tempfile.TemporaryDirectory() as td:
            bp = Path(td) / "multi_target.npz"
            clf.save_bank(bp)
            clf2 = Stage0CupClassifier(cfg=CupClassifierConfig(detect_other_trash=False), stage0_onnx_path=None)
            clf2.load_bank(bp)

            self.assertEqual(clf2.predict_bg_free(_red_cup(True, 2))[0].status, "t_cgv001_lid")
            self.assertEqual(clf2.predict_bg_free(_red_cup(False, -2))[0].status, "t_cgv001_nolid")
            self.assertEqual(clf2.predict_bg_free(_blue_bottle(2))[0].status, "t_tor001_lid")
            # 등록된 오답(캔)과 미등록 이질 쓰레기(베이지 상자) 모두 토레타/컵으로 오탐되지 않아야 함
            self.assertFalse(clf2.predict_bg_free(_silver_can(2))[0].is_cup, msg=f"can FP: {clf2.last_debug}")
            self.assertFalse(clf2.predict_bg_free(_beige_box(0))[0].is_cup, msg=f"unseen box FP: {clf2.last_debug}")


if __name__ == "__main__":
    unittest.main()
