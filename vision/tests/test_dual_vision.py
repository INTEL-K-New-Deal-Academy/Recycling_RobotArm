"""CAM 1 + 암캠 듀얼 비전 통합(`vision/dual_vision.py`, `vision/launch.py`, `cam_panel.py` 암캠 뚜껑 버튼) 단위 시험."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision.cam_panel import PAGE
from vision.dual_vision import (
    DualVisionClient,
    decide_belt_action,
    evaluate_grasp_snapshot,
    evaluate_lid_removed_snapshot,
)
from vision.launch import build_dual_panel_cmds
from vision.vision_client import FakeVisionClient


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

    def test_arm_cam_grasp_and_lid_removal_verification(self) -> None:
        c1 = FakeVisionClient()
        ac = FakeVisionClient()
        dv = DualVisionClient(c1, ac, max_arm_age_sec=0.6)

        # 1) 오래된 암캠 프레임(age_sec=1.5 > 0.6)은 거절 -> WAIT_ARM_CAM
        ac.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True, age_sec=1.5)
        g_stale = dv.verify_grasp(cam1_has_lid=True, timeout_sec=0.02, poll_sec=0.01)
        self.assertFalse(g_stale["ready"])
        self.assertEqual(g_stale["action"], "WAIT_ARM_CAM")

        # 2) 빈손(파지 실패) -> RETRY_PICK
        ac.set(status="OTHER_TRASH", is_cup=False, has_lid=None, stable=True, age_sec=0.05)
        g_miss = dv.verify_grasp(cam1_has_lid=True, timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(g_miss["ready"])
        self.assertFalse(g_miss["grasped"])
        self.assertEqual(g_miss["action"], "RETRY_PICK")

        # 3) 파지 성공 + 암캠 뚜껑 O 확인 -> PROCEED_LID
        ac.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True, age_sec=0.05)
        g_lid = dv.verify_grasp(cam1_has_lid=True, timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(g_lid["grasped"])
        self.assertTrue(g_lid["has_lid"])
        self.assertEqual(g_lid["action"], "PROCEED_LID")

        # 4) 파지 성공 + 뚜껑 무관 `cup_present`(has_lid=None) -> CAM 1의 has_lid=False로 보완 -> PROCEED_POUR
        ac.set(status="cup_present", is_cup=True, has_lid=None, stable=True, age_sec=0.05)
        g_fallback = dv.verify_grasp(cam1_has_lid=False, timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(g_fallback["grasped"])
        self.assertFalse(g_fallback["has_lid"])
        self.assertEqual(g_fallback["action"], "PROCEED_POUR")

        # 5) 걸쇠 후 암캠 뚜껑 아직 남음 -> RETRY_LID
        ac.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True, age_sec=0.05)
        l_still = dv.verify_lid_removed(timeout_sec=0.05, poll_sec=0.01)
        self.assertFalse(l_still["removed"])
        self.assertFalse(l_still["dropped"])
        self.assertEqual(l_still["action"], "RETRY_LID")

        # 6) 걸쇠 후 암캠 뚜껑 제거 완료(paper_cup_no_lid) -> PROCEED_POUR
        ac.set(status="paper_cup_no_lid", is_cup=True, has_lid=False, stable=True, age_sec=0.05)
        l_ok = dv.verify_lid_removed(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(l_ok["removed"])
        self.assertEqual(l_ok["action"], "PROCEED_POUR")

        # 7) 걸쇠 도중 컵 탈락(is_cup=False) -> CUP_DROPPED 경보
        ac.set(status="OTHER_TRASH", is_cup=False, has_lid=None, stable=True, age_sec=0.05)
        l_drop = dv.verify_lid_removed(timeout_sec=0.05, poll_sec=0.01)
        self.assertTrue(l_drop["dropped"])
        self.assertEqual(l_drop["action"], "CUP_DROPPED")

        # 8) summary() 정상 반환
        s = dv.summary()
        self.assertTrue(s["cam1"]["online"] and s["arm_cam"]["online"])
        self.assertEqual(evaluate_grasp_snapshot({"fresh_stable": False})["action"], "WAIT_ARM_CAM")
        self.assertEqual(evaluate_lid_removed_snapshot({"fresh_stable": True, "is_cup": True, "has_lid": None})["action"], "LID_UNKNOWN")

    def test_dual_launcher_and_arm_cam_lid_buttons_enabled(self) -> None:
        cmds = build_dual_panel_cmds()
        self.assertEqual(len(cmds), 2)
        self.assertIn("cam1", cmds[0])
        self.assertIn("arm_cam", cmds[1])
        self.assertIn("--pause-on-arm-move", cmds[1])
        # arm_cam 에서도 뚜껑 O/X 버튼(btnLid, btnNoLid)을 숨기지 않고 항상 표시
        self.assertIn("document.getElementById('btnLid').style.display='';", PAGE)
        self.assertIn("document.getElementById('btnNoLid').style.display='';", PAGE)


if __name__ == "__main__":
    unittest.main()
