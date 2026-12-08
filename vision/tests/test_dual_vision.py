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
from vision.cam_panel import PAGE, Panel, make_handler
from vision.dual_vision import (
    DualVisionClient,
    decide_belt_action,
    evaluate_cam1_check_lid,
    evaluate_grasp_snapshot,
    evaluate_lid_removed_snapshot,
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

                # 3) arm_cam 패널은 보조 뚜껑 확인 구역 설정을 거절해야 함
                arm_panel = Panel(
                    cam_index=3,
                    fake=True,
                    width=320,
                    height=240,
                    bank=Path(td) / "arm_bank.npz",
                    bg_free=True,
                    role="arm_cam",
                )
                with self.assertRaises(ValueError):
                    arm_panel.set_check_lid_roi((0.5, 0.1, 0.9, 0.9))
            finally:
                roi_mod.ROI_DIR = old_roi_dir

    def test_dual_launcher_and_role_separated_ui(self) -> None:
        cmds = build_dual_panel_cmds()
        self.assertEqual(len(cmds), 2)
        self.assertIn("cam1", cmds[0])
        self.assertIn("arm_cam", cmds[1])
        self.assertIn("--pause-on-arm-move", cmds[1])
        # 역할 분리 UI 확인: arm_cam은 컵 존재 유무 전용(+ 컵 있음 / 빈손), CAM 1은 보조 뚜껑 확인 구역 제공
        self.assertIn("document.getElementById('btnLid').style.display=isArm?'none':'';", PAGE)
        self.assertIn("document.getElementById('lidCard').style.display=isArm?'none':'';", PAGE)
        self.assertIn("/check-lid-roi", PAGE)


if __name__ == "__main__":
    unittest.main()
