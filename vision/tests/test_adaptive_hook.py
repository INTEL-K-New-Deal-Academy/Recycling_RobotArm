"""무게 변화 대응 걸쇠 보정 + 실패 시 시행착오 자가학습(`vision/adaptive_hook.py`) 단위 시험."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision.adaptive_hook import (
    AdaptiveHookConfig,
    AdaptiveHookController,
    WeightCompRLS,
    WeightReading,
    make_arm_cam_lid_checker,
    measure_cup_weight,
)
from vision.vision_client import FakeVisionClient


class _MockBot:
    def __init__(self) -> None:
        self.real = False
        self._poses = {
            name: {"angles": {1: 0.0, 2: -40.0, 3: 35.0, 4: 10.0, 5: 0.0}}
            for name in (
                "home",
                "approach_cup",
                "grip_cup",
                "lift_cup",
                "hook_ready",
                "hook_engage",
                "hook_pull",
                "hook_clear",
                "board_start",
                "board_end",
                "board_bypass",
                "check_lid",
                "pour_ready",
                "pour_tilt",
                "paper_bin",
            )
        }
        self._actual_angles: Dict[int, float] = {1: 0.0, 2: -40.0, 3: 35.0, 4: 10.0, 5: 0.0}
        self._loads: Dict[int, int] = {2: 0, 3: 0, 4: 0}
        self.moved_angles: List[Dict[int, float]] = []

    def poses(self):
        return self._poses

    def angles(self):
        return dict(self._actual_angles)

    def status(self):
        return {j: {"load": v} for j, v in self._loads.items()}

    def move_all(self, angles: Dict[int, float], speed: int = 50):
        self.moved_angles.append(dict(angles))

    def wait_until_settled(self, timeout: float = 10.0):
        pass


class _MockCupArm:
    def __init__(self) -> None:
        self.bot = _MockBot()
        self.cfg = {
            "poses": {k: k for k in self.bot._poses},
            "wait": {"lid_drop_sec": 0.0, "board_drop_sec": 0.0, "pour_sec": 0.0},
        }
        self.speed_normal = 200
        self.speed_carry = 80
        self.speed_hook = 50
        self.speed_board = 50
        self.timeout = 5.0
        self.log: List[str] = []

    def go(self, key: str, speed: int = 80) -> None:
        self.log.append(f"go:{key}")

    def grip(self, key: str) -> None:
        self.log.append(f"grip:{key}")

    def pick_cup(self) -> None:
        self.log.append("pick_cup")

    def pass_board(self) -> None:
        self.log.append("pass_board")

    def _straight_to(self, key: str, speed: int = 50) -> None:
        self.log.append(f"straight:{key}")

    def pour(self) -> None:
        self.log.append("pour")

    def drop_cup(self) -> None:
        self.log.append("drop_cup")

    def home(self) -> None:
        self.log.append("home")


class TestAdaptiveHook(unittest.TestCase):
    def test_measure_cup_weight_reads_sag_and_present_load(self) -> None:
        arm = _MockCupArm()
        # 빈 컵: 처짐 0, 부하 0 -> weight_index == 0.0
        wr_empty = measure_cup_weight(arm)
        self.assertEqual(wr_empty.weight_index, 0.0)

        # 무거운 팥 컵: 어깨(2) -4° 처짐(-40 -> -44) + 부하 400 -> weight_index == 1.0
        arm.bot._actual_angles[2] = -44.0
        arm.bot._loads[2] = 400
        wr_heavy = measure_cup_weight(arm)
        self.assertAlmostEqual(wr_heavy.weight_index, 1.0, places=2)
        self.assertAlmostEqual(wr_heavy.sag_deg[2], 4.0, places=2)

    def test_trial_and_error_learns_heavy_cup_and_generalizes_to_mid_weight(self) -> None:
        """1회차 무거운 컵 실패 → 자동 재시도 학습 → 2회차 첫 시도 성공 + 처음 보는 중간 무게 보간 성공 검증."""
        arm = _MockCupArm()
        cfg = AdaptiveHookConfig(
            max_corr_deg=6.0,
            settle_measure_sec=0.0,
            lid_check_wait_sec=0.0,
            retry_step_offsets_deg=(2.0, -2.0, 4.0),
        )
        with tempfile.TemporaryDirectory() as td:
            rls_path = Path(td) / "hook_rls.json"
            ctrl = AdaptiveHookController(arm, rls_path=rls_path, cfg=cfg)

            # 물리 법칙 시뮬: 필요한 걸쇠 보정각 = 4.0 * w (±0.9° 이내면 뚜껑 제거 성공)
            def _physics_ok(w: float):
                needed = 4.0 * w
                return lambda _att, delta: abs(delta - needed) <= 0.9

            # 1) 빈 컵(w=0.0) -> 기본 티칭각(0.0°)으로 1트 성공
            wr0 = WeightReading(weight_index=0.0, sag_deg={2: 0.0, 3: 0.0, 4: 0.0}, load_raw={2: 0.0, 3: 0.0, 4: 0.0})
            r0 = ctrl.process_cup_adaptive(_physics_ok(0.0), has_lid=True, weight_override=wr0)
            self.assertIsNotNone(r0)
            self.assertTrue(r0.succeeded)
            self.assertEqual(r0.attempts, 1)

            # 2) 무거운 컵(w=1.0, 필요 보정 +4.0°) 첫 등장 -> 0° 실패 → board_bypass → +2° 실패 → -2° 실패 → +4° 성공!
            wr1 = WeightReading(weight_index=1.0, sag_deg={2: 4.0, 3: 0.0, 4: 0.0}, load_raw={2: 400.0, 3: 0.0, 4: 0.0})
            r1 = ctrl.process_cup_adaptive(_physics_ok(1.0), has_lid=True, weight_override=wr1)
            self.assertIsNotNone(r1)
            self.assertTrue(r1.succeeded)
            self.assertGreater(r1.attempts, 1)
            self.assertIn("go:board_bypass", arm.log)
            self.assertTrue(rls_path.exists())

            # 3) 파일 복원 후 무거운 컵(w=1.0) 재등장 -> 학습된 RLS가 미리 보정해 1트 만에 성공!
            ctrl2 = AdaptiveHookController(arm, rls_path=rls_path, cfg=cfg)
            r2 = ctrl2.process_cup_adaptive(_physics_ok(1.0), has_lid=True, weight_override=wr1)
            self.assertIsNotNone(r2)
            self.assertTrue(r2.succeeded)
            self.assertEqual(r2.attempts, 1, msg=f"expected 1-shot success after learning, got {r2}")

            # 4) 한 번도 안 본 중간 무게 팥 컵(w=0.5, 필요 보정 +2.0°) -> RLS 선형 보간으로 1트 성공!
            wr_mid = WeightReading(weight_index=0.5, sag_deg={2: 2.0, 3: 0.0, 4: 0.0}, load_raw={2: 200.0, 3: 0.0, 4: 0.0})
            r_mid = ctrl2.process_cup_adaptive(_physics_ok(0.5), has_lid=True, weight_override=wr_mid)
            self.assertIsNotNone(r_mid)
            self.assertTrue(r_mid.succeeded)
            self.assertEqual(r_mid.attempts, 1, msg=f"expected interpolated 1-shot success, got {r_mid}")

            # 5) 안전 클램프(±6°) & 스냅백(0.0) 확인
            ctrl2.rls.update(1.0, 99.0)
            self.assertLessEqual(abs(ctrl2.rls.predict(5.0)), 6.0)
            self.assertEqual(ctrl2.rls.reset(), 0.0)
            self.assertEqual(ctrl2.rls.predict(1.0), 0.0)

    def test_arm_cam_lid_checker_integration(self) -> None:
        fake_cam = FakeVisionClient()
        checker = make_arm_cam_lid_checker(fake_cam, timeout_sec=0.35)

        # 뚜껑이 아직 붙어 있음 -> False(실패, 재시도 필요)
        fake_cam.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True)
        self.assertFalse(checker(0, 0.0))

        # 뚜껑이 깔끔하게 떨어짐 -> True(성공!)
        fake_cam.set(status="paper_cup_no_lid", is_cup=True, has_lid=False, stable=True)
        self.assertTrue(checker(1, 2.0))

    def test_bspline_hook_and_pour_zero_overshoot_with_weight_offset(self) -> None:
        """DTRA 3차 B-스플라인(MonotoneJointSpline) 궤적이 무게 보정각을 반영하면서도 오버슈트 0을 보장하는지 검증."""
        arm = _MockCupArm()
        # 뚜껑 따기 구간에 실제 관절 변화 부여
        arm.bot._poses["hook_ready"]["angles"] = {1: 10.0, 2: -30.0, 3: 30.0, 4: 5.0, 5: 0.0}
        arm.bot._poses["hook_engage"]["angles"] = {1: 15.0, 2: -25.0, 3: 25.0, 4: 8.0, 5: 0.0}
        arm.bot._poses["hook_pull"]["angles"] = {1: 20.0, 2: -18.0, 3: 20.0, 4: 15.0, 5: 12.0}
        arm.bot._poses["hook_clear"]["angles"] = {1: 25.0, 2: -35.0, 3: 35.0, 4: 5.0, 5: 10.0}
        arm.bot._actual_angles = {1: 0.0, 2: -40.0, 3: 35.0, 4: 10.0, 5: 0.0}

        cfg = AdaptiveHookConfig(use_bspline=True, settle_measure_sec=0.0, lid_check_wait_sec=0.0)
        ctrl = AdaptiveHookController(arm, rls_path=None, cfg=cfg)
        ok = ctrl._run_bspline_path(
            ("hook_ready", "hook_engage", "hook_pull", "hook_clear"),
            speed=50,
            lift_delta_deg=3.0,
            comp_keys=("hook_engage", "hook_pull"),
        )
        self.assertTrue(ok)
        self.assertGreater(len(arm.bot.moved_angles), 4)

        # 관절 1은 0° -> 10° -> 15° -> 20° -> 25° 단조 증가 -> 모든 경유점이 [0°, 25°] 범위 내(오버슈트 0!)
        j1_traj = [m[1] for m in arm.bot.moved_angles]
        self.assertGreaterEqual(min(j1_traj), -1e-6)
        self.assertLessEqual(max(j1_traj), 25.0 + 1e-6)
        self.assertAlmostEqual(j1_traj[-1], 25.0, places=3)

        # 무게 보정(+3.0°)이 적용된 hook_pull의 어깨(2) 최대치(-18 + 3 = -15°)에 도달하되 넘치지 않음
        j2_traj = [m[2] for m in arm.bot.moved_angles]
        self.assertGreater(max(j2_traj), -18.0)  # 무게 보정(+3°) 실제 반영 확인
        self.assertLessEqual(max(j2_traj), -15.0 + 1e-6)  # 오버슈트 0 확인


if __name__ == "__main__":
    unittest.main()
