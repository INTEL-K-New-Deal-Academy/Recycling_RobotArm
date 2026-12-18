"""콘솔 암캠 우선(`arm_primary`) + CAM 1 자동 백업 뚜껑 확인 시험 (#134, #137).

    python -m unittest main/tests/test_arm_primary_lid.py -v
"""
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main.console import vision_link  # noqa: E402
from main.console.vision_link import ARM_LID_BANK, ARM_LID_ROI, LID_BANK, LID_ROI, VisionLink  # noqa: E402


class DummyVoter:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class FakeLidPanel:
    """vision.cam_panel.Panel 중 뚜껑 확인에 쓰는 속성만"""

    def __init__(self, *, ready=True, has_roi=True, has_cam=True, cam_error=""):
        self._state_lock = threading.Lock()
        self._cam_lock = threading.Lock()
        self.cam = object() if has_cam else None
        self.cam_error = cam_error
        self.running = True
        self.lid_head = SimpleNamespace(is_ready=ready)
        self.lid_roi = (0.4, 0.01, 0.99, 0.54) if has_roi else None
        self.lid_voter = DummyVoter()
        self._prev_lid_small = None
        self._recent_lid_rgb = []
        self._lid_ts = 0.0
        self.check_lid = {"status": "UNKNOWN", "stable": False, "moving": False, "confidence": 0.0, "probs": {}}

    def push_verdict(self, *, status, is_cup, has_lid, lid_removed, confidence, probs, moving=False, stable=True):
        with self._state_lock:
            self.check_lid = {
                "status": status,
                "is_cup": is_cup,
                "has_lid": has_lid,
                "lid_removed": lid_removed,
                "confidence": confidence,
                "probs": probs,
                "moving": moving,
                "stable": stable,
            }
            self._lid_ts = time.time() + 0.005


def make_dual_link(cam1_panel, arm_panel=None, camera=2, arm_camera=3):
    v = VisionLink.__new__(VisionLink)
    v.panel = cam1_panel
    v.arm_panel = arm_panel
    v.camera = camera
    v.arm_camera = arm_camera if arm_panel is not None else None
    v.fake = False
    v.error = ""
    v.arm_error = ""
    v.roi_source = "none"
    v._roi_cleared = False
    return v


class TestConsoleArmPrimaryLid(unittest.TestCase):
    def test_deployed_arm_and_cam1_defaults_exist(self):
        """저장소 main/console/lid_default/ 에 암캠·CAM 1 기본 뱅크와 ROI 가 모두 준비되어 있어야 한다."""
        self.assertTrue(ARM_LID_BANK.exists() and ARM_LID_ROI.exists())
        self.assertTrue(LID_BANK.exists() and LID_ROI.exists())
        self.assertIsNotNone(VisionLink._load_lid_roi(ARM_LID_ROI))
        self.assertIsNotNone(VisionLink._load_lid_roi(LID_ROI))

    def test_arm_primary_wins_over_cam1(self):
        """암캠이 살아 있고 안정 판정을 내리면 CAM 1 과 달라도 암캠 판정을 우선 채택한다."""
        cam1 = FakeLidPanel()
        arm = FakeLidPanel()
        v = make_dual_link(cam1, arm)
        self.assertEqual(v.lid_ready(), (True, ""))
        self.assertEqual(v.lid_source(), "arm_cam")

        def feed():
            time.sleep(0.05)
            cam1.push_verdict(status="paper_cup_with_lid", is_cup=True, has_lid=True, lid_removed=False,
                              confidence=0.72, probs={"closed": 0.72, "open": 0.20, "empty": 0.08})
            time.sleep(0.05)
            arm.push_verdict(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True,
                             confidence=0.91, probs={"open": 0.91, "closed": 0.06, "empty": 0.03})

        t = threading.Thread(target=feed, daemon=True)
        t.start()
        verdict = v.lid_verdict(timeout=1.5, poll=0.02)
        t.join(timeout=1.0)
        self.assertEqual(verdict["source"], "arm_cam")
        self.assertEqual(verdict["result"], "open")
        self.assertAlmostEqual(verdict["confidence"], 0.91, places=4)
        self.assertEqual(arm.lid_voter.resets, 1)
        self.assertEqual(cam1.lid_voter.resets, 1)

    def test_offline_arm_falls_back_immediately_to_cam1(self):
        """암캠이 연결되지 않았거나 오류가 있으면 대기 없이 CAM 1 백업 판정을 즉시 반환한다."""
        cam1 = FakeLidPanel()
        arm = FakeLidPanel(has_cam=False, cam_error="카메라를 열 수 없습니다: index=3")
        v = make_dual_link(cam1, arm)
        self.assertEqual(v.lid_ready(), (True, ""))
        self.assertEqual(v.lid_source(), "cam1")

        def feed():
            time.sleep(0.04)
            cam1.push_verdict(status="paper_cup_no_lid", is_cup=True, has_lid=False, lid_removed=True,
                              confidence=0.85, probs={"open": 0.85, "closed": 0.07, "empty": 0.08})

        t = threading.Thread(target=feed, daemon=True)
        t.start()
        t0 = time.time()
        verdict = v.lid_verdict(timeout=2.0, poll=0.02)
        elapsed = time.time() - t0
        t.join(timeout=1.0)
        self.assertEqual(verdict["source"], "cam1")
        self.assertEqual(verdict["result"], "open")
        self.assertLess(elapsed, 0.8)   # 유예 시간(1.5초)을 기다리지 않고 즉시 백업 채택

    def test_arm_unknown_past_grace_falls_back_to_cam1(self):
        """암캠이 유예 시간 동안 판정을 못 내리면(MOVING/UNKNOWN) CAM 1 백업 판정으로 자동 전환된다."""
        cam1 = FakeLidPanel()
        arm = FakeLidPanel()
        v = make_dual_link(cam1, arm)

        def feed():
            time.sleep(0.04)
            cam1.push_verdict(status="paper_cup_with_lid", is_cup=True, has_lid=True, lid_removed=False,
                              confidence=0.83, probs={"closed": 0.83, "open": 0.10, "empty": 0.07})
            arm.push_verdict(status="MOVING", is_cup=False, has_lid=None, lid_removed=False,
                             confidence=0.0, probs={}, moving=True, stable=False)

        with mock.patch.object(vision_link, "ARM_PRIMARY_GRACE_SEC", 0.15):
            t = threading.Thread(target=feed, daemon=True)
            t.start()
            verdict = v.lid_verdict(timeout=1.0, poll=0.02)
            t.join(timeout=1.0)
        self.assertEqual(verdict["source"], "cam1")
        self.assertEqual(verdict["result"], "closed")

    def test_same_camera_index_rejected_and_disable_works(self):
        """CAM 1 과 같은 번호를 암캠으로 지정하면 차단하고, -1 로 끄면 CAM 1 백업으로 전환된다."""
        cam1 = FakeLidPanel()
        arm = FakeLidPanel()
        v = make_dual_link(cam1, arm, camera=2, arm_camera=3)
        with self.assertRaises(ValueError):
            v.switch_arm_camera(2)
        with self.assertRaises(ValueError):
            v.switch_camera(3)

        res = v.switch_arm_camera(-1)
        self.assertIsNone(res["arm_camera"])
        self.assertIsNone(v.arm_panel)
        self.assertEqual(v.lid_source(), "cam1")


if __name__ == "__main__":
    unittest.main()
