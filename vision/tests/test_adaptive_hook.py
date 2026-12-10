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
    PiWeightMonitor,
    WeightCompRLS,
    WeightReading,
    _go_pose_with_lift_offset,
    compute_joint_lift_deltas,
    detect_pose_from_arm_log,
    estimate_weight_from_arm_state,
    main as adaptive_hook_main,
    make_arm_cam_lid_checker,
    measure_cup_weight,
    parse_arm_ui_state,
    run_conveyor_loop,
)
from vision.vision_client import FakeVisionClient


class _MockBot:
    def __init__(self) -> None:
        self.real = False
        # 실제 arm.bot.poses()처럼 6번(그리퍼) 각도까지 포함된 티칭 데이터 모사
        self._poses = {
            name: {"angles": {1: 0.0, 2: -40.0, 3: 35.0, 4: 10.0, 5: 0.0, 6: 0.42}}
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
        self._actual_angles: Dict[int, float] = {1: 0.0, 2: -40.0, 3: 35.0, 4: 10.0, 5: 0.0, 6: 0.47}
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

    def wait_until_settled(self, timeout: float = 10.0, tolerance_deg: float = 1.0):
        pass


class _MockCupArm:
    def __init__(self) -> None:
        self.bot = _MockBot()
        self.cfg = {
            "poses": {k: k for k in self.bot._poses},
            "wait": {"lid_drop_sec": 0.0, "board_drop_sec": 0.0, "pour_sec": 0.0},
            "board": {"step_mm": 15.0, "waypoint_tol_deg": 3.0},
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
        self.assertTrue(wr_empty.sensor_ok)

        # 무거운 팥 컵: 어깨(2) -4° 처짐(-40 -> -44) + 부하 400 -> weight_index == 1.0
        arm.bot._actual_angles[2] = -44.0
        arm.bot._loads[2] = 400
        wr_heavy = measure_cup_weight(arm)
        self.assertAlmostEqual(wr_heavy.weight_index, 1.0, places=2)
        self.assertAlmostEqual(wr_heavy.sag_deg[2], 4.0, places=2)

    def test_lift_offset_never_commands_gripper_joint6_and_uses_so101_upward_sign(self) -> None:
        """그리퍼(6번) 각도가 절대 move_all로 덮어써지지 않으며, +Δθ가 SO-101 상승 방향(J2-, J3-, J4+)인지 검증."""
        arm = _MockCupArm()
        cfg = AdaptiveHookConfig()
        _go_pose_with_lift_offset(arm, "hook_engage", 4.0, 50, cfg)
        self.assertEqual(len(arm.bot.moved_angles), 1)
        cmd = arm.bot.moved_angles[0]
        self.assertNotIn(6, cmd, "그리퍼 6번 관절이 보정 이동에 포함되면 컵이 떨어집니다!")
        # 기본 비율 {2: -0.5, 3: -0.5, 4: +1.0} @ +4°
        self.assertAlmostEqual(cmd[2], -40.0 - 2.0, places=4)
        self.assertAlmostEqual(cmd[3], 35.0 - 2.0, places=4)
        self.assertAlmostEqual(cmd[4], 10.0 + 4.0, places=4)

    def test_rls_heavy_update_preserves_near_zero_empty_prediction_and_recovers_corrupt_json(self) -> None:
        """무거운 컵만 먼저 학습해도 빈 컵(w=0) 오프셋이 과도하게 오염되지 않고, 손상된 JSON도 안전 복구하는지 검증."""
        rls = WeightCompRLS()
        rls.update(1.0, 4.0)
        self.assertLess(abs(rls.predict(0.0)), 0.5)
        self.assertGreater(rls.predict(1.0), 3.0)

        with tempfile.TemporaryDirectory() as td:
            bad = Path(td) / "corrupt.json"
            bad.write_text("{broken json", encoding="utf-8")
            loaded = WeightCompRLS.load(bad)
            self.assertEqual(loaded.predict(1.0), 0.0)

    def test_trial_and_error_learns_heavy_cup_and_generalizes_to_mid_weight(self) -> None:
        """1회차 무거운 컵 실패 → 자동 재시도 학습 → 2회차 첫 시도 성공 + 처음 보는 중간 무게 보간 성공 검증."""
        arm = _MockCupArm()
        cfg = AdaptiveHookConfig(
            max_corr_deg=6.0,
            settle_measure_sec=0.0,
            lid_check_wait_sec=0.0,
            retry_step_offsets_deg=(2.0, -2.0, 4.0),
            skip_board=False,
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
            # 단 한 번도 6번 그리퍼를 move_all로 덮어쓰지 않았는지 검증
            for cmd in arm.bot.moved_angles:
                self.assertNotIn(6, cmd)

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

    def test_retry_exhaustion_routes_via_board_bypass_before_home(self) -> None:
        """모든 재시도가 실패했을 때 판자를 뚫지 않고 반드시 board_bypass를 경유한 뒤 home으로 복귀하는지 검증."""
        arm = _MockCupArm()
        cfg = AdaptiveHookConfig(max_retries=1, settle_measure_sec=0.0, lid_check_wait_sec=0.0, skip_board=False)
        ctrl = AdaptiveHookController(arm, rls_path=None, cfg=cfg)
        wr = WeightReading(weight_index=1.0, sag_deg={2: 4.0, 3: 0.0, 4: 0.0}, load_raw={2: 400.0, 3: 0.0, 4: 0.0})
        res = ctrl.process_cup_adaptive(lambda _a, _d: False, has_lid=True, weight_override=wr)
        self.assertIsNotNone(res)
        self.assertFalse(res.succeeded)
        self.assertEqual(arm.log[-2:], ["go:board_bypass", "home"])

    def test_arm_cam_lid_checker_integration_and_stale_rejection(self) -> None:
        fake_cam = FakeVisionClient()
        checker = make_arm_cam_lid_checker(fake_cam, timeout_sec=0.25, max_age_sec=0.5)

        # 오래된(stale) 프레임은 stable=True여도 무시하고 실패 처리
        fake_cam.set(status="paper_cup_no_lid", is_cup=True, has_lid=False, stable=True, age_sec=2.0)
        self.assertFalse(checker(0, 0.0))

        # 신선한 프레임 + 뚜껑 있음 -> False(실패, 재시도 필요)
        fake_cam.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True, age_sec=0.1)
        self.assertFalse(checker(0, 0.0))

        # 신선한 프레임 + 뚜껑 없음 -> True(성공!)
        fake_cam.set(status="paper_cup_no_lid", is_cup=True, has_lid=False, stable=True, age_sec=0.1)
        self.assertTrue(checker(1, 2.0))

    def test_bspline_hook_and_pour_zero_overshoot_with_weight_offset(self) -> None:
        """DTRA 3차 B-스플라인(MonotoneJointSpline) 궤적이 무게 보정각을 반영하면서도 오버슈트 0을 보장하는지 검증."""
        arm = _MockCupArm()
        # 뚜껑 따기 구간에 실제 관절 변화 부여 (6번 그리퍼 포함)
        arm.bot._poses["hook_ready"]["angles"] = {1: 10.0, 2: -30.0, 3: 30.0, 4: 5.0, 5: 0.0, 6: 0.42}
        arm.bot._poses["hook_engage"]["angles"] = {1: 15.0, 2: -25.0, 3: 25.0, 4: 8.0, 5: 0.0, 6: 0.42}
        arm.bot._poses["hook_pull"]["angles"] = {1: 20.0, 2: -18.0, 3: 20.0, 4: 15.0, 5: 12.0, 6: 0.42}
        arm.bot._poses["hook_clear"]["angles"] = {1: 25.0, 2: -35.0, 3: 35.0, 4: 5.0, 5: 10.0, 6: 0.42}
        arm.bot._actual_angles = {1: 0.0, 2: -40.0, 3: 35.0, 4: 10.0, 5: 0.0, 6: 0.47}

        cfg = AdaptiveHookConfig(use_bspline=True, settle_measure_sec=0.0, lid_check_wait_sec=0.0)
        ctrl = AdaptiveHookController(arm, rls_path=None, cfg=cfg)
        ok = ctrl._run_bspline_path(
            ("hook_engage", "hook_pull", "hook_clear"),
            speed=50,
            lift_delta_deg=4.0,
            comp_keys=("hook_engage", "hook_pull"),
        )
        self.assertTrue(ok)
        self.assertGreater(len(arm.bot.moved_angles), 3)
        for cmd in arm.bot.moved_angles:
            self.assertNotIn(6, cmd)

        # 관절 1은 0° -> 15° -> 20° -> 25° 단조 증가 -> 모든 경유점이 [0°, 25°] 범위 내(오버슈트 0!)
        j1_traj = [m[1] for m in arm.bot.moved_angles]
        self.assertGreaterEqual(min(j1_traj), -1e-6)
        self.assertLessEqual(max(j1_traj), 25.0 + 1e-6)
        self.assertAlmostEqual(j1_traj[-1], 25.0, places=3)

        # 무게 보정(+4.0°, J4 비율 +1.0)이 적용된 hook_pull의 손목피치(4) 목표(15 + 4 = 19°)에 도달하되 넘치지 않음
        j4_traj = [m[4] for m in arm.bot.moved_angles]
        self.assertGreater(max(j4_traj), 15.0)
        self.assertLessEqual(max(j4_traj), 19.0 + 1e-6)

    def test_strainer_no_board_mode_and_conveyor_loop(self) -> None:
        """기본 거름망 모드(skip_board=True 기본값)에서 판자 통과 생략 + cam1/Pi 벨트 연속 통합 루프 검증."""
        arm = _MockCupArm()
        cfg = AdaptiveHookConfig(settle_measure_sec=0.0, lid_check_wait_sec=0.0)
        self.assertTrue(cfg.skip_board)
        ctrl = AdaptiveHookController(arm, rls_path=None, cfg=cfg)

        class _FakePi:
            def __init__(self) -> None:
                self.events: List[str] = []

            def belt_on(self) -> str:
                self.events.append("ON")
                return "ok"

            def belt_off(self) -> str:
                self.events.append("OFF")
                return "ok"

        cam1 = FakeVisionClient()
        cam1.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True, seq=1, age_sec=0.05)
        pi = _FakePi()
        done = run_conveyor_loop(ctrl, cam1, lambda _a, _d: True, pi_client=pi, max_cycles=1, poll_sec=0.01)
        self.assertEqual(done, 1)
        self.assertEqual(pi.events, ["ON", "OFF", "OFF"])
        # 거름망 모드이므로 board_start / board_end / pass_board 는 절대 호출되지 않아야 함
        self.assertNotIn("go:board_start", arm.log)
        self.assertNotIn("straight:board_end", arm.log)
        self.assertNotIn("pass_board", arm.log)
        self.assertIn("go:hook_ready", arm.log)
        self.assertIn("grip:release", arm.log)

    def test_pi_state_parsing_and_weight_estimation_load_only_and_with_ref(self) -> None:
        """Pi :8001 /api/state 파싱(부호 포함 부하·자세 로그)과 기준각 유무별 무게 추정을 검증한다."""
        raw_state = {
            "real": True,
            "ok": True,
            "connected": True,
            "busy": "pick",
            "joints": [
                {"id": 1, "name": "허리", "deg": 0.0, "torque": True, "load": 15, "temp": 34},
                {"id": 2, "name": "어깨", "deg": -44.0, "torque": True, "load": -400, "temp": 38},
                {"id": 3, "name": "팔꿈치", "deg": 35.0, "torque": True, "load": 0, "temp": 36},
                {"id": 4, "name": "손목(위아래)", "deg": 10.0, "torque": True, "load": 20, "temp": 35},
                {"id": 6, "name": "집게", "deg": 19.0, "torque": True, "load": 180, "temp": 35},
            ],
            "log": ["09:19:01 === pick 시작 ===", "09:19:03 자세 이동: lift_cup"],
        }
        parsed = parse_arm_ui_state(raw_state)
        self.assertTrue(parsed["ok"])
        self.assertEqual(parsed["pose"], "lift_cup")
        self.assertEqual(parsed["loads_raw"][2], 400.0)
        self.assertEqual(parsed["temps_c"][2], 38.0)

        # 1) 기준각 없이도 Present_Load만으로 무게 지수(400/400 = 1.0) 산출
        wr_load_only = estimate_weight_from_arm_state(raw_state)
        self.assertTrue(wr_load_only.sensor_ok)
        self.assertAlmostEqual(wr_load_only.weight_index, 1.0, places=3)

        # 2) 기준각({2: -40.0, 3: 35.0}) 제공 시 처짐(4°/4°=1.0) + 부하(400/400=1.0) 결합 = 1.0
        wr_both = estimate_weight_from_arm_state(raw_state, target_angles_deg={2: -40.0, 3: 35.0, 4: 10.0})
        self.assertTrue(wr_both.sensor_ok)
        self.assertAlmostEqual(wr_both.sag_deg[2], 4.0, places=3)
        self.assertAlmostEqual(wr_both.weight_index, 1.0, places=3)

        # 3) 연결 끊김 상태는 sensor_ok=False
        disconnected = dict(raw_state, connected=False)
        wr_off = estimate_weight_from_arm_state(disconnected)
        self.assertFalse(wr_off.sensor_ok)
        self.assertEqual(wr_off.weight_index, 0.0)

        # 4) 관절 분배에 6번 그리퍼 절대 미포함 & ±max_corr_deg 클램프 검증
        jd = compute_joint_lift_deltas(99.0)
        self.assertNotIn(6, jd)
        self.assertAlmostEqual(jd[2], -3.0, places=3)
        self.assertAlmostEqual(jd[3], -3.0, places=3)
        self.assertAlmostEqual(jd[4], 6.0, places=3)

        # 5) 자세 로그 파서 edge case
        self.assertEqual(detect_pose_from_arm_log(["10:00:00 완료"]), (None, None))

    def test_pi_weight_monitor_calibrate_events_feedback_and_jsonl(self) -> None:
        """PiWeightMonitor의 읽기 전용 영점 보정·lift_cup 이벤트·RLS 피드백·JSONL 로그 저장을 검증한다."""
        import json

        class _ReadOnlyPiArm:
            def __init__(self, states):
                self._states = list(states)
                self._idx = 0

            def state(self):
                s = self._states[min(self._idx, len(self._states) - 1)]
                self._idx += 1
                return s

        def _mk_state(pose: str, j2: float, load2: int, ts_tag: str):
            return {
                "real": True,
                "ok": True,
                "connected": True,
                "busy": "pick" if pose == "lift_cup" else False,
                "joints": [
                    {"id": 2, "name": "어깨", "deg": j2, "torque": True, "load": load2, "temp": 36},
                    {"id": 3, "name": "팔꿈치", "deg": 35.0, "torque": True, "load": 60, "temp": 35},
                    {"id": 4, "name": "손목(위아래)", "deg": 10.0, "torque": True, "load": 20, "temp": 34},
                    {"id": 6, "name": "집게", "deg": 19.0, "torque": True, "load": 140, "temp": 34},
                ],
                "log": [f"{ts_tag} 자세 이동: {pose}"],
            }

        with tempfile.TemporaryDirectory() as td:
            rls_path = Path(td) / "hook_rls.json"
            log_path = Path(td) / "weight.jsonl"
            cfg = AdaptiveHookConfig(weight_samples=2, weight_sample_interval_sec=0.0)

            # 1) 빈 컵 영점 보정 (J2=-40°, load2=120, load3=60 -> load_base=150)
            empty_pi = _ReadOnlyPiArm([_mk_state("lift_cup", -40.0, 120, "09:10:01")])
            mon_cal = PiWeightMonitor(empty_pi, rls_path=rls_path, cfg=cfg, log_path=log_path, label="empty_0g")
            wr_cal = mon_cal.calibrate_empty(save_rls=True)
            self.assertTrue(wr_cal.sensor_ok)
            self.assertAlmostEqual(wr_cal.weight_index, 0.0, places=3)
            self.assertAlmostEqual(mon_cal.cfg.empty_load_baseline, 150.0, places=2)
            self.assertAlmostEqual(mon_cal.cfg.empty_ref_angles_deg[2], -40.0, places=2)

            # 2) 파일 복원 후 무거운 컵(J2=-44° -> sag=4°, load2=520 -> eff_load=400 -> w=1.0) 모니터링
            heavy_pi = _ReadOnlyPiArm([
                _mk_state("home", -40.0, 40, "09:15:00"),
                _mk_state("lift_cup", -44.0, 520, "09:15:05"),
                _mk_state("lift_cup", -44.1, 520, "09:15:05"),
            ])
            mon = PiWeightMonitor(heavy_pi, rls_path=rls_path, cfg=cfg, log_path=log_path, label="beans_300g")
            r0 = mon.sample_once()
            self.assertEqual(r0["event"], "sample")
            r1 = mon.sample_once()
            self.assertEqual(r1["event"], "lift_cup_start")
            self.assertAlmostEqual(r1["weight_index"], 1.0, places=2)
            self.assertNotIn("6", r1["joint_deltas_deg"])
            r2 = mon.sample_once()
            self.assertEqual(r2["event"], "lift_cup_hold")
            self.assertTrue(r2["settled"])

            # 3) 실패 피드백은 RLS를 오염시키지 않고, 성공 피드백은 즉시 학습·저장됨
            fb_fail = mon.record_feedback(1.0, 2.0, succeeded=False)
            self.assertEqual(fb_fail["rls_updates"], 0)
            fb_ok = mon.record_feedback(1.0, 4.0, succeeded=True)
            self.assertEqual(fb_ok["rls_updates"], 1)
            self.assertGreater(fb_ok["pred_after_deg"], 3.0)

            r3 = mon.sample_once()
            self.assertGreater(r3["recommended_delta_deg"], 3.0)
            self.assertLess(r3["joint_deltas_deg"]["2"], -1.5)
            self.assertGreater(r3["joint_deltas_deg"]["4"], 3.0)

            # 4) JSONL 파일이 유효한 JSON 줄들로 기록됐는지 검증
            lines = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 6)  # sample 4 + feedback 2
            self.assertEqual(lines[1]["label"], "beans_300g")
            self.assertEqual(lines[1]["event"], "lift_cup_start")

            # 5) CLI --pi-monitor --pi-fake 동작 검증 (시리얼 포트 미사용)
            rc = adaptive_hook_main([
                "--pi-monitor",
                "--pi-fake",
                "--no-log",
                "--rls-path",
                str(rls_path),
                "--poll-sec",
                "0",
                "--max-samples",
                "4",
            ])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
