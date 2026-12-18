"""CAM 1 주/보조(`check_lid`) ROI + 암캠(파지 확인 전용) 듀얼 비전 통합 단위 시험."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision import roi as roi_mod
from vision.cam_panel import ARM_CHECK_LID_BANK, CHECK_LID_MIN_CONF, PAGE, Panel, make_handler
from vision.camera import render_synthetic_frame
from vision.check_lid_head import CheckLidHead
from vision.dual_vision import (
    DualVisionClient,
    decide_belt_action,
    evaluate_cam1_check_lid,
    evaluate_grasp_snapshot,
    evaluate_lid_removed_snapshot,
    fuse_dual_check_lid,
)
from vision.launch import build_dual_panel_cmds
from vision.vision_client import FakeVisionClient, VisionClient

EXPECTED_CUP_KEYS = {
    "status",
    "is_cup",
    "has_lid",
    "stable",
    "confidence",
    "bbox",
    "center_px",
    "center_norm",
    "width",
    "height",
    "age_sec",
    "seq",
}


class TestDualVisionIntegration(unittest.TestCase):
    def test_belt_arrival_decisions(self) -> None:
        c1 = FakeVisionClient()
        ac = FakeVisionClient()
        dv = DualVisionClient(c1, ac)

        # 빈 벨트 -> WAIT
        c1.set(status="EMPTY", is_cup=False, has_lid=None, stable=True, seq=0, age_sec=0.05)
        self.assertEqual(dv.poll_belt_arrival(last_seq=0)["action"], "WAIT")

        # 기타 쓰레기 -> PASS_TRASH
        c1.set(status="OTHER_TRASH", is_cup=False, has_lid=None, stable=True, seq=1, age_sec=0.05)
        self.assertEqual(dv.poll_belt_arrival(last_seq=0)["action"], "PASS_TRASH")

        # 뚜껑 O 등록 컵 도착 -> PICK_WITH_LID + is_new_cup=True
        c1.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True, seq=2, age_sec=0.05)
        arr = dv.poll_belt_arrival(last_seq=1)
        self.assertEqual(arr["action"], "PICK_WITH_LID")
        self.assertTrue(arr["is_new_cup"])
        self.assertFalse(dv.poll_belt_arrival(last_seq=2)["is_new_cup"])

        # 뚜껑 X 등록 컵 도착 -> PICK_NO_LID (걸쇠 생략 가능)
        c1.set(status="paper_cup_no_lid", is_cup=True, has_lid=False, stable=True, seq=3, age_sec=0.05)
        self.assertEqual(dv.poll_belt_arrival(last_seq=2)["action"], "PICK_NO_LID")

        # 미확정(stable=False) -> WAIT
        self.assertEqual(decide_belt_action({"fresh_stable": False, "is_cup": True, "has_lid": True}), "WAIT")

    def test_arm_cam_grasp_and_cam1_check_lid_verification(self) -> None:
        c1 = FakeVisionClient()
        ac = FakeVisionClient()
        dv = DualVisionClient(c1, ac, max_arm_age_sec=0.6)

        # 1) 오래된 암캠 프레임(age_sec=1.5 > 0.6)은 거절 -> WAIT_ARM_CAM
        ac.set(status="cup_present", is_cup=True, has_lid=None, stable=True, age_sec=1.5)
        g_stale = dv.verify_grasp(cam1_has_lid=True, timeout_sec=0.02, poll_sec=0.01)
        self.assertFalse(g_stale["ready"])
        self.assertEqual(g_stale["action"], "WAIT_ARM_CAM")

        # 2) 암캠 빈손(파지 실패) -> RETRY_PICK
        ac.set(status="OTHER_TRASH", is_cup=False, has_lid=None, stable=True, age_sec=0.05)
        g_miss = dv.verify_grasp(cam1_has_lid=True, timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(g_miss["ready"])
        self.assertFalse(g_miss["grasped"])
        self.assertEqual(g_miss["action"], "RETRY_PICK")

        # 3) 암캠 컵 존재 확인(`cup_present`) + CAM 1 뚜껑 O -> PROCEED_LID
        ac.set(status="cup_present", is_cup=True, has_lid=None, stable=True, age_sec=0.05)
        g_lid = dv.verify_grasp(cam1_has_lid=True, timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(g_lid["grasped"])
        self.assertTrue(g_lid["has_lid"])
        self.assertEqual(g_lid["action"], "PROCEED_LID")

        # 4) 암캠 컵 존재 확인(`cup_present`) + CAM 1 뚜껑 X -> PROCEED_POUR
        g_fallback = dv.verify_grasp(cam1_has_lid=False, timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(g_fallback["grasped"])
        self.assertFalse(g_fallback["has_lid"])
        self.assertEqual(g_fallback["action"], "PROCEED_POUR")

        # 5) 기본값(source="cam1_check_lid"): 보조 ROI 미지정 시 NO_CHECK_LID_ROI
        l_noroi = dv.verify_lid_removed(timeout_sec=0.02, poll_sec=0.01)
        self.assertFalse(l_noroi["ready"])
        self.assertEqual(l_noroi["action"], "NO_CHECK_LID_ROI")

        # 6) CAM 1 보조 ROI 지정 + 뚜껑 닫힘(has_lid=True) -> RETRY_LID
        c1.set_check_lid_roi((0.55, 0.15, 0.95, 0.85))
        c1.set_check_lid(
            status="paper_cup_with_lid",
            is_cup=True,
            has_lid=True,
            lid_removed=False,
            stable=True,
            confidence=0.92,
            age_sec=0.05,
        )
        l_still = dv.verify_lid_removed(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(l_still["ready"])
        self.assertFalse(l_still["removed"])
        self.assertEqual(l_still["action"], "RETRY_LID")
        self.assertEqual(l_still["source"], "cam1_check_lid")

        # 7) CAM 1 보조 ROI 뚜껑 해제됨(lid_removed=True, has_lid=False) -> PROCEED_POUR
        c1.set_check_lid(
            status="paper_cup_no_lid",
            is_cup=True,
            has_lid=False,
            lid_removed=True,
            stable=True,
            confidence=0.95,
            age_sec=0.05,
        )
        l_ok = dv.verify_lid_removed(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(l_ok["removed"])
        self.assertEqual(l_ok["action"], "PROCEED_POUR")

        # 8) 레거시 호환: source="arm_cam" 지정 시 암캠 기반 판별도 유지
        ac.set(status="OTHER_TRASH", is_cup=False, has_lid=None, stable=True, age_sec=0.05)
        l_drop = dv.verify_lid_removed(timeout_sec=0.05, poll_sec=0.01, source="arm_cam")
        self.assertTrue(l_drop["dropped"])
        self.assertEqual(l_drop["action"], "CUP_DROPPED")

        # 9) summary() 정상 반환 (CAM1 주 ROI + CAM1 보조 check_lid + ARM_CAM)
        s = dv.summary()
        self.assertTrue(s["cam1"]["online"] and s["arm_cam"]["online"])
        self.assertEqual(s["cam1"]["check_lid"]["action"], "PROCEED_POUR")
        self.assertEqual(evaluate_grasp_snapshot({"fresh_stable": False})["action"], "WAIT_ARM_CAM")
        self.assertEqual(evaluate_lid_removed_snapshot({"fresh_stable": True, "is_cup": True, "has_lid": None})["action"], "LID_UNKNOWN")
        self.assertEqual(evaluate_cam1_check_lid({"has_roi": True, "stable": False, "age_sec": 0.05})["action"], "WAIT_CHECK_LID")

    def test_cam1_second_roi_http_enroll_isolation_and_12key_contract(self) -> None:
        """CAM 1 보조 `check_lid` ROI 지정·전용 뱅크 학습·`/check-lid` 응답이 `/cup` 12키와 독립 동작하는지 검증."""
        with tempfile.TemporaryDirectory() as td:
            old_roi_dir = roi_mod.ROI_DIR
            roi_mod.ROI_DIR = Path(td)
            try:
                # 1) roi.py zone="check_lid" 저장/로드가 기본 ROI와 분리되는지 검증
                roi_mod.save_roi(2, (0.05, 0.1, 0.45, 0.9))
                roi_mod.save_roi(2, (0.55, 0.1, 0.95, 0.9), zone="check_lid")
                self.assertAlmostEqual(roi_mod.load_roi(2)[0], 0.05, places=3)
                self.assertAlmostEqual(roi_mod.load_roi(2, zone="check_lid")[0], 0.55, places=3)
                roi_mod.save_roi(2, None, zone="check_lid")
                self.assertIsNotNone(roi_mod.load_roi(2))
                self.assertIsNone(roi_mod.load_roi(2, zone="check_lid"))

                # 2) 실제 Panel HTTP 서버(cam1)에서 /check-lid-roi, /enroll(zone=check_lid), /check-lid, /cup 12키 검증
                main_bank = Path(td) / "cup_bank.npz"
                lid_bank = Path(td) / "check_lid_bank.npz"
                panel = Panel(
                    cam_index=2,
                    fake=True,
                    width=320,
                    height=240,
                    bank=main_bank,
                    bg_free=True,
                    role="cam1",
                    lid_bank=lid_bank,
                )
                worker = threading.Thread(target=panel.loop, daemon=True)
                worker.start()
                srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(panel))
                port = srv.server_address[1]
                st = threading.Thread(target=srv.serve_forever, daemon=True)
                st.start()
                try:
                    cli = VisionClient(host="127.0.0.1", port=port)
                    # 프레임이 최소 1장 들어올 때까지 잠깐 대기
                    time.sleep(0.25)

                    # 주 GET /cup 12키 계약 100% 유지
                    cup = cli.get_cup()
                    self.assertEqual(set(cup.keys()), EXPECTED_CUP_KEYS)
                    self.assertFalse(cli.get_check_lid()["has_roi"])

                    # 보조 ROI 지정 -> 전용 뱅크에 뚜껑 해제됨 1클릭 학습
                    res_roi = cli.set_check_lid_roi((0.50, 0.15, 0.95, 0.85))
                    self.assertTrue(res_roi["ok"])
                    time.sleep(0.25)

                    req = urllib.request.Request(
                        f"http://127.0.0.1:{port}/enroll",
                        data=json.dumps({"slot": "paper_cup_no_lid", "zone": "check_lid"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=5.0) as r:
                        enr = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(enr["ok"])
                    self.assertEqual(enr["zone"], "check_lid")
                    self.assertTrue(lid_bank.exists())
                    self.assertFalse(main_bank.exists(), "보조 구역 학습이 주 벨트 뱅크를 덮어쓰면 안 됩니다!")

                    # 추론 틱 대기 후 /check-lid 확인
                    time.sleep(0.45)
                    cl = cli.get_check_lid()
                    self.assertTrue(cl["has_roi"])
                    self.assertTrue(cl["using_dedicated_bank"])
                    # GET /cup 12키는 여전히 불변
                    self.assertEqual(set(cli.get_cup().keys()), EXPECTED_CUP_KEYS)
                finally:
                    panel.running = False
                    srv.shutdown()
                    srv.server_close()
                    worker.join(timeout=2.0)

                # 3) arm_cam 패널도 독립 보조 뚜껑 확인 구역 및 전용 뱅크(arm_check_lid_bank.npz)를 지원해야 함
                arm_lid_bank = Path(td) / "arm_check_lid_bank.npz"
                arm_panel = Panel(
                    cam_index=3,
                    fake=True,
                    width=320,
                    height=240,
                    bank=Path(td) / "arm_bank.npz",
                    bg_free=True,
                    role="arm_cam",
                    lid_bank=arm_lid_bank,
                )
                arm_default_panel = Panel(
                    cam_index=3,
                    fake=True,
                    width=320,
                    height=240,
                    bank=Path(td) / "arm_bank.npz",
                    bg_free=True,
                    role="arm_cam",
                )
                self.assertEqual(arm_default_panel.lid_bank, ARM_CHECK_LID_BANK)
                res_arm_roi = arm_panel.set_check_lid_roi((0.2, 0.1, 0.85, 0.9))
                self.assertTrue(res_arm_roi["ok"])
                self.assertIsNotNone(arm_panel.lid_head)
            finally:
                roi_mod.ROI_DIR = old_roi_dir

    def test_dual_launcher_and_role_separated_ui(self) -> None:
        cmds = build_dual_panel_cmds()
        self.assertEqual(len(cmds), 2)
        self.assertIn("cam1", cmds[0])
        self.assertIn("arm_cam", cmds[1])
        self.assertIn("--pause-on-arm-move", cmds[1])
        # 역할 분리 UI 확인: arm_cam 주 슬롯은 파지 전용(+ 컵 있음 / 빈손), 보조 뚜껑 확인 카드(lidCard)는 양쪽 모두 제공
        self.assertIn("document.getElementById('btnLid').style.display=isArm?'none':'';", PAGE)
        self.assertIn("document.getElementById('lidCard').style.display='';", PAGE)
        self.assertIn("/check-lid-roi", PAGE)
        self.assertIn("이동 중", PAGE)

    def test_dual_check_lid_arm_primary_and_fail_safe_fusion(self) -> None:
        """암캠 우선(기본 arm_primary + CAM 1 자동 백업) 및 선택 fail_safe(닫힘 거부권 · AND 합의) 검증."""
        c1 = FakeVisionClient()
        ac = FakeVisionClient()
        dv = DualVisionClient(c1, ac, max_arm_age_sec=0.6)

        # 0) 둘 다 보조 ROI 미지정 -> NO_CHECK_LID_ROI
        r0 = dv.verify_lid_removed_dual(timeout_sec=0.02, poll_sec=0.01)
        self.assertFalse(r0["ready"])
        self.assertEqual(r0["action"], "NO_CHECK_LID_ROI")
        self.assertEqual(r0["mode"], "arm_primary")
        self.assertIsNone(r0["selected"])

        # 1) 암캠 미지정/미연결 시 CAM 1 자동 백업
        c1.set_check_lid_roi((0.55, 0.05, 0.88, 0.55))
        c1.set_check_lid(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True, stable=True, confidence=0.91, age_sec=0.05)
        r_fb = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(r_fb["ready"] and r_fb["removed"])
        self.assertEqual(r_fb["action"], "PROCEED_POUR")
        self.assertEqual(r_fb["selected"], "cam1")
        self.assertEqual(r_fb["source"], "cam1_check_lid")

        # 2) [arm_primary 기본] 양쪽 활성 + 암캠 open / CAM 1 closed -> 암캠 우선 채택(PROCEED_POUR, CAM 1 오탐에 막히지 않음!)
        ac.set_check_lid_roi((0.15, 0.10, 0.85, 0.90))
        c1.set_check_lid(status="paper_cup_with_lid", is_cup=True, has_lid=True, lid_removed=False, stable=True, confidence=0.59, age_sec=0.05)
        ac.set_check_lid(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True, stable=True, confidence=0.83, age_sec=0.05)
        r_arm_open = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(r_arm_open["ready"] and r_arm_open["removed"])
        self.assertEqual(r_arm_open["action"], "PROCEED_POUR")
        self.assertEqual(r_arm_open["selected"], "arm_cam")
        self.assertTrue(r_arm_open["dual_active"])
        self.assertAlmostEqual(r_arm_open["confidence"], 0.83, places=3)

        # 3) [arm_primary] 암캠 closed / CAM 1 open -> 암캠 우선 채택(RETRY_LID)
        c1.set_check_lid(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True, stable=True, confidence=0.88, age_sec=0.05)
        ac.set_check_lid(status="paper_cup_with_lid", is_cup=True, has_lid=True, lid_removed=False, stable=True, confidence=0.84, age_sec=0.05)
        r_arm_closed = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(r_arm_closed["ready"] and not r_arm_closed["removed"])
        self.assertEqual(r_arm_closed["action"], "RETRY_LID")
        self.assertEqual(r_arm_closed["selected"], "arm_cam")

        # 4) [arm_primary] 암캠 no_cup -> 암캠 기준 컵 탈락 감지 (dropped=True)
        ac.set_check_lid(status="OTHER_TRASH", is_cup=False, has_lid=None, lid_removed=False, stable=True, confidence=0.82, age_sec=0.05)
        r_arm_drop = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(r_arm_drop["ready"] and r_arm_drop["dropped"])
        self.assertEqual(r_arm_drop["action"], "NO_CUP_IN_LID_ROI")
        self.assertEqual(r_arm_drop["selected"], "arm_cam")

        # 5) [arm_primary] 암캠 대기(WAIT) 중이면 CAM 1 결과로 성급히 결정하지 않고 대기 / 암캠 LID_UNKNOWN이면 CAM 1 백업
        ev_wait = {"ready": False, "action": "WAIT_CHECK_LID", "confidence": 0.0}
        ev_closed = {"ready": True, "action": "RETRY_LID", "has_lid": True, "confidence": 0.8}
        ev_open = {"ready": True, "action": "PROCEED_POUR", "has_lid": False, "removed": True, "confidence": 0.9}
        ev_unk = {"ready": True, "action": "LID_UNKNOWN", "has_lid": None, "confidence": 0.5}
        self.assertEqual(fuse_dual_check_lid(ev_closed, ev_wait)["action"], "WAIT_CHECK_LID")
        fb_unk = fuse_dual_check_lid(ev_open, ev_unk)
        self.assertEqual(fb_unk["action"], "PROCEED_POUR")
        self.assertEqual(fb_unk["selected"], "cam1")
        with self.assertRaises(ValueError):
            fuse_dual_check_lid(ev_open, ev_open, mode="invalid_mode")

        # 6) [fail_safe 선택 모드] 양쪽 동등 닫힘 거부권(Closed Veto) + AND 열림 합의 + 이중 no_cup 검증
        c1.set_check_lid(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True, stable=True, confidence=0.91, age_sec=0.05)
        ac.set_check_lid(status="paper_cup_with_lid", is_cup=True, has_lid=True, lid_removed=False, stable=True, confidence=0.84, age_sec=0.05)
        r_veto_arm = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01, mode="fail_safe")
        self.assertEqual(r_veto_arm["action"], "RETRY_LID")
        self.assertEqual(r_veto_arm["veto_by"], "arm_cam")

        c1.set_check_lid(status="paper_cup_with_lid", is_cup=True, has_lid=True, lid_removed=False, stable=True, confidence=0.88, age_sec=0.05)
        ac.set_check_lid(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True, stable=True, confidence=0.93, age_sec=0.05)
        r_veto_c1 = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01, mode="fail_safe")
        self.assertEqual(r_veto_c1["action"], "RETRY_LID")
        self.assertEqual(r_veto_c1["veto_by"], "cam1")

        c1.set_check_lid(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True, stable=True, confidence=0.89, age_sec=0.05)
        r_open_fs = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01, mode="fail_safe")
        self.assertTrue(r_open_fs["ready"] and r_open_fs["removed"])
        self.assertAlmostEqual(r_open_fs["confidence"], 0.89, places=3)

        c1.set_check_lid(status="OTHER_TRASH", is_cup=False, has_lid=None, lid_removed=False, stable=True, confidence=0.74, age_sec=0.05)
        r_mismatch = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01, mode="fail_safe")
        self.assertFalse(r_mismatch["dropped"])
        self.assertEqual(r_mismatch["action"], "RETRY_LID")

        ac.set_check_lid(status="OTHER_TRASH", is_cup=False, has_lid=None, lid_removed=False, stable=True, confidence=0.82, age_sec=0.05)
        r_drop_fs = dv.verify_lid_removed_dual(timeout_sec=0.05, poll_sec=0.01, mode="fail_safe")
        self.assertTrue(r_drop_fs["ready"] and r_drop_fs["dropped"])
        self.assertEqual(fuse_dual_check_lid(ev_closed, ev_wait, mode="fail_safe")["action"], "RETRY_LID")
        self.assertEqual(fuse_dual_check_lid(ev_open, ev_wait, mode="fail_safe")["action"], "WAIT_CHECK_LID")

        # 7) summary()에도 dual_lid_check(기본 arm_primary) 및 arm_cam.check_lid 포함
        s = dv.summary()
        self.assertIn("dual_lid_check", s)
        self.assertEqual(s["dual_lid_check"]["mode"], "arm_primary")
        self.assertEqual(s["dual_lid_check"]["selected"], "arm_cam")
        self.assertEqual(s["dual_lid_check"]["action"], "NO_CUP_IN_LID_ROI")
        self.assertIsNotNone(s["arm_cam"]["check_lid"])

    def test_check_lid_closed_form_ridge_head_recoil_robustness_and_motion_gate(self) -> None:
        """보조 `check_lid` 닫힌해 Ridge 헤드(공통 흰 그리퍼 배경 무시·반동 이동 내성·저장/복원) + 움직임 게이트 검증."""
        import cv2
        import numpy as np

        def _make_gripper_scene(kind: str, shift_xy=(0, 0), seed: int = 0) -> np.ndarray:
            """75%가 고정 흰 그리퍼·나무 받침인 실기 유사 LID ROI 합성 RGB(160x160)."""
            rng = np.random.default_rng(seed)
            img = np.full((160, 160, 3), (182, 152, 112), dtype=np.uint8)  # 나무 받침
            # 고정 흰 3D프린팅 그리퍼(전체 ROI 대부분 공유)
            cv2.circle(img, (80, 92), 54, (238, 240, 242), 18)
            cv2.rectangle(img, (18, 118), (142, 156), (232, 235, 238), -1)
            cv2.rectangle(img, (64, 88), (96, 116), (40, 42, 46), -1)  # 검은 서보모터

            dx, dy = int(shift_xy[0]), int(shift_xy[1])
            cx, cy = 80 + dx, 78 + dy
            if kind in ("closed", "open"):
                # 빨간 컵 몸통 + 상단 입구
                cv2.ellipse(img, (cx, cy + 16), (34, 24), 0, 0, 360, (185, 42, 36), -1)
                cv2.ellipse(img, (cx, cy), (34, 20), 0, 0, 360, (120, 26, 22), -1)
                cv2.ellipse(img, (cx, cy), (34, 20), 0, 0, 360, (245, 245, 245), 3)
            if kind == "closed":
                # 반투명 흰 돔 뚜껑 + 검은 빨대
                cv2.ellipse(img, (cx, cy - 2), (38, 24), 0, 0, 360, (230, 234, 238), -1)
                cv2.ellipse(img, (cx, cy - 2), (38, 24), 0, 0, 360, (195, 202, 210), 2)
                cv2.line(img, (cx, cy - 2), (cx + 3, cy - 34), (25, 25, 28), 6)
            if seed > 0:
                noise = rng.normal(0.0, 2.5, size=img.shape)
                img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            return img

        with tempfile.TemporaryDirectory() as td:
            # 1) 75% 공통 흰 그리퍼 배경 위에서도 닫힌해 Ridge 헤드가 3상태를 하드코딩 없이 분리
            head = CheckLidHead()
            empty_frames = [_make_gripper_scene("empty", seed=10 + i) for i in range(4)]
            closed_frames = [_make_gripper_scene("closed", seed=20 + i) for i in range(4)]
            open_frames = [_make_gripper_scene("open", seed=30 + i) for i in range(4)]

            head.enroll("not_cup", empty_frames, replace=True)
            head.enroll("paper_cup_with_lid", closed_frames, replace=True)
            info = head.enroll("paper_cup_no_lid", open_frames, replace=True)

            self.assertTrue(info["trained_head"])
            self.assertIsNotNone(info["cv_acc"])
            self.assertGreaterEqual(float(info["cv_acc"]), 0.99)

            # 빈 그리퍼 -> OTHER_TRASH (is_cup=False)
            p_empty = head.predict(_make_gripper_scene("empty", seed=99))
            self.assertEqual(p_empty.status, "OTHER_TRASH")
            self.assertFalse(p_empty.is_cup)
            self.assertFalse(p_empty.lid_removed)

            # 닫힘 / 해제됨 정상 판별 + 걸쇠 반동으로 컵이 (±6px, -4px) 틀어진 외란에서도 유지
            for shift in ((0, 0), (6, -4), (-5, 3)):
                p_cl = head.predict(_make_gripper_scene("closed", shift_xy=shift, seed=101))
                self.assertEqual(p_cl.status, "paper_cup_with_lid", f"shift={shift} probs={p_cl.probs}")
                self.assertTrue(p_cl.is_cup and p_cl.has_lid is True)

                p_op = head.predict(_make_gripper_scene("open", shift_xy=shift, seed=102))
                self.assertEqual(p_op.status, "paper_cup_no_lid", f"shift={shift} probs={p_op.probs}")
                self.assertTrue(p_op.is_cup and p_op.lid_removed)

            # 2) 저장/복원 + 구형 npz 호환(크래시 없이 False 반환)
            bank_path = Path(td) / "check_lid_head.npz"
            head.save(bank_path)
            head2 = CheckLidHead()
            self.assertTrue(head2.load(bank_path))
            self.assertTrue(head2.is_trained)
            self.assertTrue(head2.predict(_make_gripper_scene("open", seed=105)).lid_removed)

            legacy_path = Path(td) / "legacy.npz"
            np.savez(legacy_path, dummy=np.array([1, 2, 3]))
            self.assertFalse(CheckLidHead().load(legacy_path))

            # 3) Panel 통합: 1클릭 버스트 등록 + 움직임 게이트(MOVING -> WAIT_CHECK_LID) + 정지 복구
            panel = Panel(
                cam_index=2,
                fake=True,
                width=320,
                height=240,
                bank=Path(td) / "cup_bank.npz",
                bg_free=True,
                role="cam1",
                lid_bank=Path(td) / "check_lid_bank.npz",
            )
            roi = (0.50, 0.15, 0.95, 0.85)
            panel.set_check_lid_roi(roi)
            self.assertAlmostEqual(panel.lid_voter.min_conf, CHECK_LID_MIN_CONF, places=4)
            # 주 벨트 clf(0.90)는 무변경 유지
            self.assertAlmostEqual(panel.clf.cfg.neg_encroachment_ceiling, 0.90, places=4)

            for i, f in enumerate(empty_frames[:2]):
                panel._recent_lid_rgb.append(f)
                r_e = panel.enroll_live("not_cup", zone="check_lid", replace=(i == 0))
                self.assertEqual(r_e["added_samples"], 1)

            for i, f in enumerate(closed_frames[:2]):
                panel._recent_lid_rgb.append(f)
                panel.enroll_live("paper_cup_with_lid", zone="check_lid", replace=(i == 0))

            for i, f in enumerate(open_frames[:2]):
                panel._recent_lid_rgb.append(f)
                r_o = panel.enroll_live("paper_cup_no_lid", zone="check_lid", replace=(i == 0))
            self.assertEqual(r_o["added_samples"], 1)
            self.assertEqual(r_o["num_samples"], 2)
            self.assertTrue(r_o["trained_head"])
            self.assertGreaterEqual(float(r_o["cv_acc"]), 0.99)

            # 정지 해제됨 컵 4틱 -> stable=True, lid_removed=True
            open_static = _make_gripper_scene("open", seed=0)
            panel.lid_voter.reset()
            panel._prev_lid_small = None
            for _ in range(4):
                panel._process_check_lid_frame(open_static, roi=roi)
            st_static = panel.check_lid_state()
            self.assertFalse(st_static["moving"])
            self.assertTrue(st_static["stable"])
            self.assertTrue(st_static["lid_removed"])
            self.assertTrue(st_static["trained_head"])

            # 급격한 프레임 변화(팔이 LID ROI 왕복) -> MOVING + 투표 리셋 + WAIT_CHECK_LID
            moved_rgb = cv2.cvtColor(
                render_synthetic_frame("empty", width=160, height=160, noise_std=0.0, seed=2),
                cv2.COLOR_BGR2RGB,
            )
            res_mov = panel._process_check_lid_frame(moved_rgb, roi=roi)
            self.assertIsNone(res_mov)
            st_mov = panel.check_lid_state()
            self.assertTrue(st_mov["moving"])
            self.assertEqual(st_mov["status"], "MOVING")
            self.assertFalse(st_mov["stable"])
            self.assertEqual(evaluate_cam1_check_lid(st_mov)["action"], "WAIT_CHECK_LID")

            # 다시 정지 상태 4틱 유지 시 정상 복구
            for _ in range(4):
                panel._process_check_lid_frame(open_static, roi=roi)
            st_rec = panel.check_lid_state()
            self.assertFalse(st_rec["moving"])
            self.assertTrue(st_rec["stable"])
            self.assertTrue(st_rec["lid_removed"])

    def test_check_lid_140d_vb6_large_shift_mislabel_guard_and_dup_warn(self) -> None:
        """140D VB6+Global CheckLidHead의 큰 좌우/상하(무게 처짐) 외란 내성·오라벨 자동 방어·중복 경고 검증."""
        import cv2
        import numpy as np

        def _make_scene(kind: str, shift_xy=(0, 0), seed: int = 0) -> np.ndarray:
            rng = np.random.default_rng(seed)
            img = np.full((160, 160, 3), (182, 152, 112), dtype=np.uint8)
            cv2.circle(img, (80, 96), 52, (238, 240, 242), 16)
            cv2.rectangle(img, (18, 122), (142, 156), (232, 235, 238), -1)
            dx, dy = int(shift_xy[0]), int(shift_xy[1])
            cx, cy = 80 + dx, 76 + dy
            if kind in ("closed", "open"):
                cv2.ellipse(img, (cx, cy + 16), (34, 24), 0, 0, 360, (185, 42, 36), -1)
                cv2.ellipse(img, (cx, cy), (34, 20), 0, 0, 360, (120, 26, 22), -1)
                cv2.ellipse(img, (cx, cy), (34, 20), 0, 0, 360, (245, 245, 245), 3)
            if kind == "closed":
                cv2.ellipse(img, (cx, cy - 2), (38, 24), 0, 0, 360, (230, 234, 238), -1)
                cv2.line(img, (cx, cy - 2), (cx + 3, cy - 34), (25, 25, 28), 6)
            if seed > 0:
                img = np.clip(img.astype(np.float32) + rng.normal(0.0, 2.0, size=img.shape), 0, 255).astype(np.uint8)
            return img

        head = CheckLidHead()
        head.enroll("empty", [_make_scene("empty", seed=1 + i) for i in range(5)], replace=True)
        head.enroll("closed", [_make_scene("closed", shift_xy=(i - 2, 0), seed=20 + i) for i in range(5)], replace=True)
        # 의도적으로 닫힘 사진 1장을 'open'에 실수 등록(오라벨 오염) + 정상 열림 5장
        dirty_open = [_make_scene("closed", seed=999)] + [
            _make_scene("open", shift_xy=(i - 2, 0), seed=40 + i) for i in range(5)
        ]
        from vision.check_lid_head import CHECK_LID_HEAD_DIM

        info = head.enroll("open", dirty_open, replace=True)
        self.assertEqual(info["feature_dim"], CHECK_LID_HEAD_DIM)
        self.assertTrue(
            any(m["class_name"] == "open" and m["sample_index"] == 0 and m["predicted"] == "closed" for m in info["suspected_mislabels"]),
            msg=f"mislabel not detected: {info['suspected_mislabels']}",
        )

        # 오라벨 1장이 섞였는데도 큰 좌우(±16px)·상하(±7px) 무게 처짐 외란에서 열림/닫힘 정확 유지
        for shift in ((16, 0), (-16, 0), (0, 7), (0, -7), (10, -5)):
            p_op = head.predict(_make_scene("open", shift_xy=shift, seed=200))
            self.assertTrue(p_op.is_cup and p_op.lid_removed, msg=f"open failed at shift={shift}: {p_op}")
            p_cl = head.predict(_make_scene("closed", shift_xy=shift, seed=201))
            self.assertTrue(p_cl.is_cup and p_cl.has_lid is True, msg=f"closed failed at shift={shift}: {p_cl}")

        # 동일 정지 화면 연타 시 duplicate_warn=True 반환
        static_frame = _make_scene("open", seed=0)
        head.enroll("open", [static_frame], replace=False)
        dup_info = head.enroll("open", [static_frame], replace=False)
        self.assertTrue(dup_info["duplicate_warn"])

    def test_check_lid_v3_where_what_wide_roi_extreme_sag_and_2class_mode(self) -> None:
        """Where+What 분리 CheckLidHead v3: 넓은 ROI·반투명 뚜껑(빨대 없음)·±24px 큰 처짐·2클래스 모드·저장/증분학습 검증."""
        import cv2
        import numpy as np

        def _make_wide_scene(kind: str, shift_xy=(0, 0), seed: int = 0) -> np.ndarray:
            rng = np.random.default_rng(seed)
            img = np.full((240, 240, 3), (175, 165, 150), dtype=np.uint8)
            img[:90, 140:] = (90, 115, 150)
            cv2.rectangle(img, (0, 185), (240, 240), (140, 115, 90), -1)
            cv2.rectangle(img, (15, 150), (225, 190), (235, 238, 240), -1)
            dx, dy = int(shift_xy[0]), int(shift_xy[1])
            cx, cy = 120 + dx, 125 + dy
            if kind in ("closed", "open"):
                cv2.rectangle(img, (cx - 24, cy), (cx + 24, cy + 48), (195, 36, 34), -1)
                cv2.ellipse(img, (cx, cy), (25, 8), 0, 0, 360, (110, 22, 20), -1)
                cv2.ellipse(img, (cx, cy), (25, 8), 0, 0, 360, (240, 240, 242), 2)
            if kind == "closed":
                overlay = img.copy()
                cv2.ellipse(overlay, (cx, cy - 6), (28, 16), 0, 180, 360, (238, 242, 246), -1)
                img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
                cv2.ellipse(img, (cx, cy - 6), (28, 16), 0, 180, 360, (245, 248, 252), 2)
            if seed > 0:
                img = np.clip(img.astype(np.float32) + rng.normal(0.0, 2.5, size=img.shape), 0, 255).astype(np.uint8)
            return img

        head = CheckLidHead()
        head.enroll("empty", [_make_wide_scene("empty", seed=1 + i) for i in range(4)], replace=True)
        head.enroll("closed", [_make_wide_scene("closed", (i * 2 - 4, 0), seed=10 + i) for i in range(5)], replace=True)
        info = head.enroll("open", [_make_wide_scene("open", (i * 2 - 4, 0), seed=20 + i) for i in range(5)], replace=True)
        self.assertGreaterEqual(float(info["cv_acc"]), 0.95)

        # 빈 구역 -> OTHER_TRASH + probs['empty'] 최대 (콘솔 no_cup 계약)
        p_emp = head.predict(_make_wide_scene("empty", seed=88))
        self.assertFalse(p_emp.is_cup)
        self.assertEqual(max(p_emp.probs, key=p_emp.probs.get), "empty")

        # 넓은 ROI + ±24px 좌우·+22px 하방 무게 처짐·대각선 외란에서도 컵을 자동 추적해 닫힘/열림 분리
        for sh in ((0, 0), (24, 0), (-24, 0), (0, 22), (20, 18), (-20, -18)):
            pc = head.predict(_make_wide_scene("closed", sh, seed=99))
            po = head.predict(_make_wide_scene("open", sh, seed=99))
            self.assertTrue(pc.is_cup and pc.has_lid is True, msg=f"wide closed failed at {sh}: {pc}")
            self.assertTrue(po.is_cup and po.lid_removed, msg=f"wide open failed at {sh}: {po}")
            self.assertIsNotNone(po.cup_bbox64)

        # 저장 파일 크기(<250KB) + 복원 후 동일 판별 + 증분 학습
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "check_lid_v3.npz"
            head.save(fp)
            self.assertLess(fp.stat().st_size, 250 * 1024)
            head2 = CheckLidHead()
            self.assertTrue(head2.load(fp))
            p2 = head2.predict(_make_wide_scene("open", (20, 18), seed=99))
            self.assertTrue(p2.is_cup and p2.lid_removed)
            inc = head2.enroll("open", [_make_wide_scene("open", (12, 10), seed=123)], replace=False)
            self.assertEqual(inc["num_samples"], 6)

        # 2-클래스 모드(빈 구역 미등록, closed + open만 등록)에서도 정상 동작
        head_2c = CheckLidHead()
        head_2c.enroll("closed", [_make_wide_scene("closed", (i * 2 - 2, 0), seed=30 + i) for i in range(4)], replace=True)
        head_2c.enroll("open", [_make_wide_scene("open", (i * 2 - 2, 0), seed=40 + i) for i in range(4)], replace=True)
        self.assertTrue(head_2c.is_trained)
        self.assertTrue(head_2c.predict(_make_wide_scene("closed", (16, 10), seed=77)).has_lid is True)
        self.assertTrue(head_2c.predict(_make_wide_scene("open", (-16, 10), seed=77)).lid_removed)
        self.assertFalse(head_2c.predict(_make_wide_scene("empty", seed=77)).is_cup)

        # 정직한 LOGO CV + 빈 화면 오라벨 1장 내성 + 고속 Dual Ridge(<250ms) 검증
        head_dirty = CheckLidHead()
        head_dirty.enroll("empty", [_make_wide_scene("empty", seed=1 + i) for i in range(4)], replace=True)
        head_dirty.enroll("closed", [_make_wide_scene("closed", (i * 2 - 4, 0), seed=10 + i) for i in range(5)], replace=True)
        # open에 실수로 빈 구역 1장을 섞어 등록
        dirty_open = [_make_wide_scene("empty", seed=555)] + [
            _make_wide_scene("open", (i * 2 - 4, 0), seed=20 + i) for i in range(5)
        ]
        info_d = head_dirty.enroll("open", dirty_open, replace=True)
        # v5 Foveal Zoom(192x192->96x96) 6장 신규 추출 + Dual Ridge LOGO CV 합산 기준 (<650ms)
        self.assertLess(float(info_d["fit_ms"]), 650.0, msg=f"Dual Ridge too slow: {info_d['fit_ms']}ms")
        self.assertLess(float(info_d["cv_acc"]), 1.0, "빈 화면 오라벨이 섞였는데 cv_acc가 1.0이면 안 됩니다")
        self.assertTrue(
            any(m["class_name"] == "open" and m["predicted"] == "empty" for m in info_d["suspected_mislabels"]),
            msg=f"empty-in-open mislabel not caught: {info_d['suspected_mislabels']}",
        )
        # 빈 화면 오라벨 1장이 섞여도 실제 빈 구역은 여전히 no_cup으로 차단
        self.assertFalse(head_dirty.predict(_make_wide_scene("empty", seed=88)).is_cup)

        # allow_pickle=False 보안 검증: object dtype pickle 포함 구형 npz는 안전하게 False 반환
        with tempfile.TemporaryDirectory() as td:
            pkl_path = Path(td) / "legacy_obj.npz"
            np.savez(pkl_path, format=np.array(["check_lid_manifold_v5"], dtype=object))
            self.assertFalse(CheckLidHead().load(pkl_path))

    def test_check_lid_v4_topdown_white_gripper_tonic_luminance_invariance(self) -> None:
        """상단 대각선 흰 그리퍼 시점(하얀 무채색 뚜껑 vs 어두운 빈 구멍, 빨대 없음) + ±25% 조명 변화 내성 검증."""
        import cv2
        import numpy as np

        def _make_topdown(kind: str, dx: int = 0, dy: int = 0, bright: float = 1.0, seed: int = 0) -> np.ndarray:
            rng = np.random.default_rng(seed)
            img = np.full((180, 180, 3), (140, 142, 145), dtype=np.uint8)
            cx, cy = 90 + dx, 90 + dy
            # 양옆 흰색 3D프린트 그리퍼 (닫힘/열림 공통 — VB6 max 독식 유발 조건)
            cv2.ellipse(img, (cx, cy + 12), (56, 42), 0, 140, 230, (245, 246, 248), 16)
            cv2.ellipse(img, (cx, cy + 12), (56, 42), 0, -50, 40, (245, 246, 248), 16)
            if kind in ("closed", "open"):
                cv2.ellipse(img, (cx, cy + 22), (38, 30), 0, 0, 360, (185, 42, 34), -1)
                cv2.ellipse(img, (cx, cy - 6), (40, 28), 0, 0, 360, (240, 240, 242), -1)
                if kind == "open":
                    cv2.ellipse(img, (cx, cy - 6), (34, 22), 0, 0, 360, (52, 46, 44), -1)
                    cv2.ellipse(img, (cx, cy - 10), (24, 14), 0, 0, 360, (30, 26, 26), -1)
                else:
                    cv2.ellipse(img, (cx, cy - 6), (37, 25), 0, 0, 360, (224, 227, 230), -1)
                    cv2.ellipse(img, (cx, cy - 6), (31, 20), 0, 0, 360, (206, 210, 214), 2)
            return np.clip(img.astype(np.float32) * bright + rng.normal(0.0, 2.5, img.shape), 0, 255).astype(np.uint8)

        head = CheckLidHead()
        head.enroll("empty", [_make_topdown("empty", seed=1 + i) for i in range(4)], replace=True)
        head.enroll("closed", [_make_topdown("closed", dx=(i - 2) * 3, dy=(i % 3 - 1) * 3, seed=10 + i) for i in range(5)], replace=True)
        info = head.enroll("open", [_make_topdown("open", dx=(i - 2) * 3, dy=(i % 3 - 1) * 3, seed=20 + i) for i in range(5)], replace=True)
        self.assertGreaterEqual(float(info["cv_acc"]), 0.99)

        for br in (0.75, 1.0, 1.25):
            for dx, dy in ((0, 0), (-10, 6), (10, -6)):
                pe = head.predict(_make_topdown("empty", dx=dx, dy=dy, bright=br, seed=100))
                self.assertFalse(pe.is_cup, msg=f"empty failed br={br} shift={(dx,dy)}: {pe}")
                pc = head.predict(_make_topdown("closed", dx=dx, dy=dy, bright=br, seed=101))
                self.assertTrue(pc.is_cup and pc.has_lid is True, msg=f"closed failed br={br} shift={(dx,dy)}: {pc}")
                po = head.predict(_make_topdown("open", dx=dx, dy=dy, bright=br, seed=102))
                self.assertTrue(po.is_cup and po.lid_removed, msg=f"open failed br={br} shift={(dx,dy)}: {po}")

    def test_check_lid_v5_foveal_zoom_popped_slightly_lifted_lid_crescent_gap(self) -> None:
        """v5 Foveal Zoom(192->96) + 8방위 외곽 결합선 + Black-Hat 틈새 채널:
        뚜껑이 컵 위에 얹힌 채 한쪽(7~10시)만 살짝 들려 얇은 그림자 틈새·이중 테두리만 생긴 '살짝 열림' 판별 검증."""
        import cv2
        import numpy as np

        def _make_popped_scene(kind: str, dx: int = 0, dy: int = 0, bright: float = 1.0, seed: int = 0) -> np.ndarray:
            rng = np.random.default_rng(seed)
            img = np.full((220, 220, 3), (146, 148, 150), dtype=np.uint8)
            cx, cy = 110 + dx, 112 + dy
            # 양옆 흰 그리퍼 (br=1.2에서도 8비트 포화(255)되지 않는 현실적 밝기 범위)
            cv2.ellipse(img, (cx, cy + 20), (66, 48), 0, 140, 230, (206, 208, 210), 16)
            cv2.ellipse(img, (cx, cy + 20), (66, 48), 0, -50, 40, (206, 208, 210), 16)
            if kind in ("closed", "open"):
                # 빨간 컵 몸통 + 흰 컵 입구 테두리
                cv2.ellipse(img, (cx, cy + 24), (48, 38), 0, 0, 360, (182, 42, 34), -1)
                cv2.ellipse(img, (cx, cy - 4), (50, 38), 0, 0, 360, (212, 214, 216), -1)
                if kind == "open":
                    # 살짝 들려 오른쪽 위로 6px 밀린 흰 뚜껑 → 왼쪽 아래(7~10시)에 얇은 어두운 초승달 틈새 + 이중 테두리 노출!
                    cv2.ellipse(img, (cx - 2, cy - 4), (46, 34), 0, 110, 245, (38, 34, 32), 5)
                    lx, ly = cx + 6, cy - 9
                else:
                    # 꽉 닫힌 뚜껑 (컵 림과 완전 동심 밀착)
                    lx, ly = cx, cy - 4
                cv2.ellipse(img, (lx, ly), (48, 36), 0, 0, 360, (204, 207, 210), -1)
                cv2.ellipse(img, (lx, ly), (40, 29), 0, 0, 360, (188, 192, 196), 2)
                # 중앙 검은 빨대 (닫힘/살짝 열림 모두 동일하게 존재!)
                cv2.line(img, (lx + 2, ly - 2), (lx + 6, ly - 58), (28, 26, 26), 7)
            return np.clip(img.astype(np.float32) * bright + rng.normal(0.0, 2.0, img.shape), 0, 255).astype(np.uint8)

        head = CheckLidHead()
        head.enroll("empty", [_make_popped_scene("empty", seed=1 + i) for i in range(4)], replace=True)
        head.enroll("closed", [_make_popped_scene("closed", dx=(i - 2) * 3, dy=(i % 3 - 1) * 3, seed=10 + i) for i in range(5)], replace=True)
        info = head.enroll("open", [_make_popped_scene("open", dx=(i - 2) * 3, dy=(i % 3 - 1) * 3, seed=20 + i) for i in range(5)], replace=True)
        self.assertGreaterEqual(float(info["cv_acc"]), 0.99, msg=f"popped lid cv_acc too low: {info}")

        for br in (0.80, 1.0, 1.20):
            for dx, dy in ((0, 0), (-8, 5), (8, -5)):
                pe = head.predict(_make_popped_scene("empty", dx=dx, dy=dy, bright=br, seed=200))
                self.assertFalse(pe.is_cup, msg=f"empty failed br={br} shift={(dx,dy)}: {pe}")
                pc = head.predict(_make_popped_scene("closed", dx=dx, dy=dy, bright=br, seed=201))
                self.assertTrue(pc.is_cup and pc.has_lid is True, msg=f"closed failed br={br} shift={(dx,dy)}: {pc}")
                po = head.predict(_make_popped_scene("open", dx=dx, dy=dy, bright=br, seed=202))
                self.assertTrue(po.is_cup and po.lid_removed, msg=f"popped-open failed br={br} shift={(dx,dy)}: {po}")

        # 빈 구역 잔차가 낮아도 OOD 임계값이 과도하게 무너지지 않음(>= 0.18 하한 방어)
        low_ood = CheckLidHead._calibrate_ood_thresh([0.05, 0.06, 0.07, 0.17, 0.18], [0.25, 0.18])
        self.assertGreaterEqual(low_ood, 0.18)

        # 극단 입력(완전 검정·완전 흰색·초소형 4x4)에서도 NaN/Inf·예외 없이 안전 판정
        for name, bad_img in (
            ("black", np.zeros((64, 64, 3), dtype=np.uint8)),
            ("white", np.full((64, 64, 3), 255, dtype=np.uint8)),
            ("tiny4x4", np.full((4, 4, 3), 120, dtype=np.uint8)),
        ):
            pr = head.predict(bad_img)
            self.assertTrue(np.isfinite(pr.confidence), msg=f"non-finite conf on {name}: {pr}")
            self.assertTrue(all(np.isfinite(v) for v in pr.probs.values()), msg=f"non-finite probs on {name}: {pr}")

    def test_live_dual_http_servers_arm_check_lid_and_pause_on_arm_move(self) -> None:
        """실제 2대 HTTP 패널(cam1 + arm_cam) 동시 구동: 독립 뱅크 저장·DualVisionClient HTTP 융합·arm_move 중 MOVING 게이트 검증."""
        with tempfile.TemporaryDirectory() as td:
            old_roi_dir = roi_mod.ROI_DIR
            roi_mod.ROI_DIR = Path(td)
            try:
                p_c1 = Panel(
                    cam_index=2,
                    fake=True,
                    width=320,
                    height=240,
                    bank=Path(td) / "cup_bank.npz",
                    bg_free=True,
                    role="cam1",
                    lid_bank=Path(td) / "check_lid_bank.npz",
                )
                p_ac = Panel(
                    cam_index=3,
                    fake=True,
                    width=320,
                    height=240,
                    bank=Path(td) / "arm_bank.npz",
                    bg_free=True,
                    role="arm_cam",
                    pause_on_arm_move=True,
                    lid_bank=Path(td) / "arm_check_lid_bank.npz",
                )
                # arm_state를 테스트 제어 가능하게 교체
                moving_flag = {"moving": False}
                p_ac.arm_state = lambda: {"moving": moving_flag["moving"], "step": "test"}  # type: ignore[method-assign]

                t1 = threading.Thread(target=p_c1.loop, daemon=True)
                t2 = threading.Thread(target=p_ac.loop, daemon=True)
                t1.start()
                t2.start()
                s1 = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(p_c1))
                s2 = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(p_ac))
                st1 = threading.Thread(target=s1.serve_forever, daemon=True)
                st2 = threading.Thread(target=s2.serve_forever, daemon=True)
                st1.start()
                st2.start()
                try:
                    c1_cli = VisionClient(host="127.0.0.1", port=s1.server_address[1])
                    ac_cli = VisionClient(host="127.0.0.1", port=s2.server_address[1])
                    dv = DualVisionClient(c1_cli, ac_cli, max_arm_age_sec=1.0)
                    time.sleep(0.25)

                    # 양쪽 모두 HTTP로 보조 ROI 설정 및 독립 학습
                    self.assertTrue(c1_cli.set_check_lid_roi((0.50, 0.15, 0.95, 0.85))["ok"])
                    self.assertTrue(ac_cli.set_check_lid_roi((0.15, 0.10, 0.85, 0.90))["ok"])
                    time.sleep(0.25)

                    for port_i in (s1.server_address[1], s2.server_address[1]):
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port_i}/enroll",
                            data=json.dumps({"slot": "paper_cup_no_lid", "zone": "check_lid"}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=5.0) as r:
                            enr = json.loads(r.read().decode("utf-8"))
                        self.assertTrue(enr["ok"] and enr["zone"] == "check_lid")

                    # 파일 격리 검증: 양쪽 lid 뱅크만 생성되고 주 뱅크는 미오염
                    self.assertTrue((Path(td) / "check_lid_bank.npz").exists())
                    self.assertTrue((Path(td) / "arm_check_lid_bank.npz").exists())
                    self.assertFalse((Path(td) / "cup_bank.npz").exists())
                    self.assertFalse((Path(td) / "arm_bank.npz").exists())

                    time.sleep(0.45)
                    # 양쪽 /cup 12키 계약 유지 + /state lid_roi 노출 + summary() dual_lid_check 활성 검증
                    self.assertEqual(set(c1_cli.get_cup().keys()), EXPECTED_CUP_KEYS)
                    self.assertEqual(set(ac_cli.get_cup().keys()), EXPECTED_CUP_KEYS)
                    with urllib.request.urlopen(f"http://127.0.0.1:{s2.server_address[1]}/state", timeout=5.0) as r:
                        ac_state = json.loads(r.read().decode("utf-8"))
                    self.assertIsNotNone(ac_state["lid_roi"])
                    self.assertTrue(ac_state["check_lid"]["has_roi"])
                    summ = dv.summary()
                    self.assertTrue(summ["cam1"]["online"] and summ["arm_cam"]["online"])
                    self.assertTrue(summ["dual_lid_check"]["dual_active"])

                    # arm_cam이 팔 이동 중(pause_on_arm_move)일 때는 check_lid도 즉시 MOVING(stable=False)으로 차단 + 워커 스레드 무중단 검증
                    moving_flag["moving"] = True
                    time.sleep(0.30)
                    self.assertTrue(t2.is_alive(), "arm_cam worker thread crashed during pause_on_arm_move!")
                    ac_cl = ac_cli.get_check_lid()
                    self.assertTrue(ac_cl["moving"])
                    self.assertFalse(ac_cl["stable"])
                    self.assertEqual(ac_cl["status"], "MOVING")
                    # 이동 종료 후 정지 화면에서 정상 재개 확인 (FakeCameraSource는 매 틱 ±16px 텔레포트하므로 정지 프레임 고정)
                    steady_frame = render_synthetic_frame("cup_with_lid", width=320, height=240, shift_xy=(0, 0), seed=42)
                    p_ac.cam.read = lambda _f=steady_frame: (True, _f.copy())  # type: ignore[method-assign]
                    moving_flag["moving"] = False
                    resumed = False
                    for _ in range(10):
                        time.sleep(0.12)
                        self.assertTrue(t2.is_alive())
                        if not ac_cli.get_check_lid()["moving"]:
                            resumed = True
                            break
                    self.assertTrue(resumed, "arm_cam check_lid did not resume after arm stopped moving!")
                finally:
                    p_c1.running = False
                    p_ac.running = False
                    s1.shutdown()
                    s2.shutdown()
                    s1.server_close()
                    s2.server_close()
                    t1.join(timeout=2.0)
                    t2.join(timeout=2.0)
            finally:
                roi_mod.ROI_DIR = old_roi_dir

    def test_check_lid_ood_floor_and_legacy_low_thresh_self_heal(self) -> None:
        """오염된 빈 구역 샘플로 OOD 임계값이 0.16대로 붕괴하지 않고, 구버전 저임계 뱅크 로드 시 자동 복구되는지 검증."""
        import cv2
        import numpy as np

        # 1) 빈 구역 잔차가 컵 잔차와 겹치더라도 0.25 이상 안전 하한선을 유지해야 함
        tau_overlap = CheckLidHead._calibrate_ood_thresh([0.08, 0.10, 0.14, 0.175], [0.165, 0.182, 0.254])
        self.assertGreaterEqual(tau_overlap, 0.25)

        # 2) 깔끔하게 분리된 빈 구역(0.42~0.48)에서는 여유 있게 중간 이상에 배치
        tau_clean = CheckLidHead._calibrate_ood_thresh([0.08, 0.10, 0.12, 0.14], [0.42, 0.45, 0.48])
        self.assertGreater(tau_clean, 0.30)

        # 3) 구버전 .npz에 ood_resid_thresh=0.16이 박혀 있어도 load() 시 재보정 안전 하한선으로 자가 복구
        head = CheckLidHead()
        rng = np.random.default_rng(123)
        for cls_name, base_val in (("closed", 210), ("open", 70)):
            frames = []
            for k in range(5):
                img = np.full((120, 120, 3), 140, dtype=np.uint8)
                cv2.rectangle(img, (25 + k, 20), (95 + k, 105), (200, 70, 50), -1)
                cv2.circle(img, (60 + k, 32), 24, (base_val, base_val, base_val), -1)
                noise = rng.integers(-6, 7, size=img.shape, dtype=np.int16)
                frames.append(np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8))
            head.enroll(cls_name, frames, replace=True)

        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "legacy_low_ood.npz"
            head.save(bank_path)
            # 저장된 ood_resid_thresh를 인위적으로 0.16으로 낮춰 구버전 뱅크 모사
            with np.load(bank_path, allow_pickle=False) as orig:
                payload = {k: orig[k] for k in orig.files}
            payload["ood_resid_thresh"] = np.array([0.16], dtype=np.float32)
            payload["empty_min_resids"] = np.array([0.165, 0.182, 0.254], dtype=np.float32)
            np.savez_compressed(bank_path, **payload)

            reloaded = CheckLidHead()
            self.assertTrue(reloaded.load(bank_path))
            self.assertGreaterEqual(reloaded.ood_resid_thresh, 0.25)

    def test_check_lid_v5_nonlinear_krr_multimode_straws_and_legacy_bank_compat(self) -> None:
        """비선형 RBF+Cos² 커널 Ridge: 다중 모드(검은/빨간 빨대 닫힘 vs 열림) 분리 및 기존 v5 실기 뱅크 무변경 호환 검증."""
        import cv2
        import numpy as np

        def _make_cup(kind: str, straw_rgb=(25, 25, 28), dx: int = 0, seed: int = 0) -> np.ndarray:
            rng = np.random.default_rng(seed)
            img = np.full((180, 180, 3), (145, 145, 148), dtype=np.uint8)
            cx, cy = 90 + dx, 92
            cv2.ellipse(img, (cx, cy + 12), (56, 42), 0, 140, 230, (245, 246, 248), 14)
            cv2.ellipse(img, (cx, cy + 12), (56, 42), 0, -50, 40, (245, 246, 248), 14)
            cv2.ellipse(img, (cx, cy + 20), (38, 28), 0, 0, 360, (185, 42, 34), -1)
            cv2.ellipse(img, (cx, cy - 6), (40, 26), 0, 0, 360, (240, 240, 242), -1)
            if kind == "open":
                cv2.ellipse(img, (cx, cy - 6), (34, 21), 0, 0, 360, (48, 42, 40), -1)
            else:
                cv2.ellipse(img, (cx, cy - 6), (37, 24), 0, 0, 360, (226, 228, 232), -1)
                cv2.line(img, (cx, cy - 6), (cx + 4, cy - 42), straw_rgb, 6)
            return np.clip(img.astype(np.float32) + rng.normal(0.0, 2.5, img.shape), 0, 255).astype(np.uint8)

        head = CheckLidHead()
        # 닫힘: 검은 빨대 3장 + 빨간 빨대 3장 (다중 모드)
        closed_frames = (
            [_make_cup("closed", (25, 25, 28), dx=(i - 1) * 4, seed=10 + i) for i in range(3)]
            + [_make_cup("closed", (205, 38, 34), dx=(i - 1) * 4, seed=20 + i) for i in range(3)]
        )
        open_frames = [_make_cup("open", dx=(i - 2) * 3, seed=30 + i) for i in range(6)]
        head.enroll("closed", closed_frames, replace=True)
        info = head.enroll("open", open_frames, replace=True)
        self.assertGreaterEqual(float(info["cv_acc"]), 0.99)
        self.assertTrue(head.predict(_make_cup("closed", (25, 25, 28), dx=6, seed=91)).has_lid is True)
        self.assertTrue(head.predict(_make_cup("closed", (205, 38, 34), dx=-6, seed=92)).has_lid is True)
        self.assertTrue(head.predict(_make_cup("open", dx=6, seed=93)).lid_removed)

        # 저장소에 배포된 기존 v5 실기 암캠 뱅크가 파일 변경 없이 즉시 로드되고 CV >= 0.90 및 Conformal 보정 활성
        repo_arm_bank = Path(__file__).resolve().parents[2] / "main" / "console" / "lid_default" / "arm_check_lid_bank.npz"
        if repo_arm_bank.exists():
            real_head = CheckLidHead()
            self.assertTrue(real_head.load(repo_arm_bank))
            self.assertIsNotNone(real_head.cv_acc)
            self.assertGreaterEqual(float(real_head.cv_acc), 0.90)
            self.assertGreaterEqual(float(real_head.open_safety_margin), 0.14)
            self.assertLessEqual(float(real_head.open_safety_margin), 0.165)

    def test_conformal_open_margin_and_motion_gate_no_oscillation(self) -> None:
        """OOF 비대칭 안전 마진 자동 보정 + 5틱 연속 이동 모션 게이트 발진 차단 + base 마진 보존 검증."""
        import numpy as np
        from vision.cam_panel import Panel

        # 1) 깔끔한 OOF closed 분포 -> base_margin(0.06) 유지
        self.assertAlmostEqual(
            CheckLidHead._calibrate_open_safety_margin([-0.4, -0.3, -0.2, -0.1, -0.05], base_margin=0.06),
            0.06,
            places=5,
        )
        # 2) 까다로운 경계 OOF closed 분포 -> 자동 상승(<= max_margin 0.165), 명백한 오라벨(>=0.50) 제외
        m_hard = CheckLidHead._calibrate_open_safety_margin([-0.3, -0.2, -0.1, 0.14, 0.85], base_margin=0.06)
        self.assertAlmostEqual(m_hard, 0.14, places=4)
        m_cap = CheckLidHead._calibrate_open_safety_margin([-0.3, -0.2, -0.1, 0.29], base_margin=0.06)
        self.assertAlmostEqual(m_cap, 0.165, places=4)

        # 3) 5틱 연속 이동 프레임 입력 시 1틱 발진 없이 전 틱 moving=True & predict 0회 호출
        with tempfile.TemporaryDirectory() as td:
            p = Panel(0, True, 320, 240, Path(td) / "cup.npz", lid_bank=Path(td) / "lid.npz", role="arm_cam")
            roi = (0.1, 0.1, 0.9, 0.9)
            p.lid_roi = roi
            calls = {"n": 0}
            p.lid_head.is_ready  # ensure initialized
            orig_predict = p.lid_head.predict
            def _spy(rgb):
                calls["n"] += 1
                return orig_predict(rgb)
            p.lid_head.predict = _spy  # type: ignore[method-assign]
            p._prev_lid_small = None
            for step in range(5):
                frame = np.full((120, 120, 3), 30 + step * 45, dtype=np.uint8)
                res = p._process_check_lid_frame(frame, roi=roi)
                self.assertIsNone(res)
                st = p.check_lid_state()
                self.assertTrue(st["moving"], f"tick {step} leaked past motion gate!")
                self.assertEqual(st["status"], "MOVING")
            self.assertEqual(calls["n"], 0)

    def test_cup_manifold_legacy_60d_compat_and_multitarget_rim_krr_isolation(self) -> None:
        """구형 60D pos_top 증분 등록 크래시 방지 + 다중 타깃(t_aaa/t_bbb) rim_krr 격리 검증."""
        import numpy as np
        from vision.cup_manifold import ManifoldRidgeEngine, RIM_FEAT_DIM

        man = ManifoldRidgeEngine()
        rng = np.random.default_rng(7)
        e_a = rng.uniform(0.0, 0.4, size=(20, 64, 64)).astype(np.float32)
        e_a[:, 10:54, 16:48] += 0.5
        e_b = rng.uniform(0.0, 0.4, size=(20, 64, 64)).astype(np.float32)
        e_b[:, 12:56, 18:50] += 0.3
        e_b[10:, 12:56, 18:50] += 0.6

        # 다중 타깃 등록(동일 cup_type="paper_cup") 시 lid_pair_heads가 타깃 ID별로 분리돼야 함
        man.enroll_slot("t_aaa_lid", [e_a], cup_type="paper_cup", has_lid=True, replace=True)
        man.enroll_slot("t_aaa_nolid", [e_a * 0.9], cup_type="paper_cup", has_lid=False, replace=True)
        man.enroll_slot("t_bbb_lid", [e_b], cup_type="paper_cup", has_lid=True, replace=True)
        man.enroll_slot("t_bbb_nolid", [e_b * 0.9], cup_type="paper_cup", has_lid=False, replace=True)
        self.assertIn("t_aaa", man.lid_pair_heads)
        self.assertIn("t_bbb", man.lid_pair_heads)
        self.assertEqual(man.lid_pair_heads["t_aaa"][0], "rim_krr")
        self.assertEqual(man.lid_pair_heads["t_aaa"][1], ["t_aaa_lid", "t_aaa_nolid"])
        self.assertEqual(man.lid_pair_heads["t_bbb"][1], ["t_bbb_lid", "t_bbb_nolid"])

        # 구형 60D pos_top이 들어있는 상태에 180D 증분 추가(replace=False)해도 ValueError 없이 동작
        man.pos_top["t_aaa_lid"] = np.zeros((14, 60), dtype=np.float32)
        man._session_raw_maps.clear()
        man.enroll_slot("t_aaa_lid", [e_a], cup_type="paper_cup", has_lid=True, replace=False)
        self.assertEqual(man.pos_top["t_aaa_lid"].shape[1], RIM_FEAT_DIM)

    def test_ambiguous_closed_survives_min_conf_and_never_falls_back_to_unknown(self) -> None:
        """보수적 닫힘(ambiguous_lid=True) 및 저마진 closed가 CHECK_LID_MIN_CONF(0.55) 컷에 잘려 unknown이 되지 않는지 검증."""
        from main.console.vision_link import lid_result
        from vision.cam_panel import Panel
        import numpy as np

        head = CheckLidHead(open_safety_margin=0.165)
        head.cup_classes = ["closed", "open"]
        head.active_classes = ["empty", "closed", "open"]
        head.full_bases = {"closed": [np.zeros(140, dtype=np.float32)], "open": [np.zeros(140, dtype=np.float32)]}
        head.class_centroids = {"closed": np.zeros(140, dtype=np.float32), "open": np.zeros(140, dtype=np.float32)}
        head.win_wh = (40, 40)
        head.mu_man = np.zeros(140, dtype=np.float32)
        head.Uk = np.zeros((140, 2), dtype=np.float32)
        head.ood_resid_thresh = 0.50
        head.krr_X = np.zeros((2, 886), dtype=np.float32)
        head.krr_alpha = np.zeros((2, 2), dtype=np.float32)
        head.krr_b = np.array([0.0, 0.05], dtype=np.float32)  # raw open gap ~0.11 < 0.165 -> ambiguous_lid=True
        head.krr_gamma = 1.0
        head._scan_where = lambda *a, **k: (0.10, (10, 10, 40, 40), None)  # type: ignore[method-assign]
        head._extract_foveal_what_maps = lambda *a, **k: (
            np.zeros((20, 96, 96), dtype=np.float32),
            np.zeros((2, 96, 96), dtype=np.float32),
            np.zeros((2, 96, 96), dtype=np.float32),
        )  # type: ignore[method-assign]

        pred = head.predict(np.zeros((120, 120, 3), dtype=np.uint8))
        self.assertTrue(pred.ambiguous_lid)
        self.assertEqual(pred.status, "paper_cup_with_lid")
        self.assertGreaterEqual(pred.confidence, 0.60)
        self.assertGreater(pred.confidence, CHECK_LID_MIN_CONF)

        with tempfile.TemporaryDirectory() as td:
            p = Panel(0, True, 320, 240, Path(td) / "cup.npz", lid_bank=Path(td) / "lid.npz", role="arm_cam")
            roi = (0.1, 0.1, 0.9, 0.9)
            p.lid_roi = roi
            for _ in range(3):
                p._update_check_lid(
                    pred.status, pred.has_lid, pred.confidence, pred.is_cup,
                    roi=roi, using_dedicated_bank=True, trained_head=True, probs=pred.probs,
                )
            st = p.check_lid_state()
            self.assertTrue(st["stable"])
            self.assertEqual(st["status"], "paper_cup_with_lid")
            self.assertEqual(lid_result(st), "closed")


if __name__ == "__main__":
    unittest.main()
