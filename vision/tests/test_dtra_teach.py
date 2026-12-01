"""티칭 자세 → DTRA 스킬 등록 → 구동 시험 (이슈 #33). 가상 팔(port="fake")만 쓴다.

    python -m unittest vision/tests/test_dtra_teach.py -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for p in (str(_REPO), str(_REPO / "arm")):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    import serial  # noqa: F401
    import yaml  # noqa: F401

    _HAS_DEPS = True
except ImportError:  # pragma: no cover
    _HAS_DEPS = False

if _HAS_DEPS:
    from vision import dtra_skills as ds


def _fresh_fake_bus():
    from soarm.fake import FOLDED, FakeBus, FakeSerial

    FakeSerial.bus = FakeBus(present=FOLDED)


@unittest.skipUnless(_HAS_DEPS, "pyserial / pyyaml 필요")
class SplineTest(unittest.TestCase):
    def test_passes_keyframes_without_overshoot(self):
        t = [0.0, 1.0, 2.5, 3.0]
        y = np.array([[0, 0], [10, -5], [10, 20], [4, 20]], dtype=float)
        s = ds.MonotoneJointSpline(t, y)
        for ti, yi in zip(t, y):
            np.testing.assert_allclose(s(ti), yi, atol=1e-9)
        ts = np.linspace(0, 3, 601)
        q = np.stack([s(x) for x in ts])
        for i in range(len(t) - 1):
            m = (ts >= t[i]) & (ts <= t[i + 1])
            lo, hi = np.minimum(y[i], y[i + 1]), np.maximum(y[i], y[i + 1])
            self.assertTrue(np.all(q[m] >= lo - 1e-9) and np.all(q[m] <= hi + 1e-9), f"구간 {i} 오버슈트")
        # 시작·끝은 멈춘 상태 (속도 0)
        np.testing.assert_allclose(s(1e-4) - s(0), 0, atol=1e-5)
        np.testing.assert_allclose(s(3) - s(3 - 1e-4), 0, atol=1e-5)

    def test_plan_segment_respects_speed(self):
        seg = ds.plan_segment(np.zeros(5), [np.array([30, 0, 0, 0, 0.0])], vel_deg_s=10.0, slack=1.5)
        self.assertAlmostEqual(seg.duration, 4.5)


@unittest.skipUnless(_HAS_DEPS, "pyserial / pyyaml 필요")
class RLSTest(unittest.TestCase):
    def test_learns_constant_sag_with_cap_and_gate(self):
        rls = ds.JointBiasRLS(forget=0.9, gate_deg=8.0, max_corr_deg=3.0)
        target = np.array([10.0, -40, 50, 20, 0])
        sag = np.array([0.0, 2.0, -1.0, 0.0, 0.0])          # 어깨가 늘 2° 덜 올라감
        for _ in range(30):
            cmd = target + rls.correction("grip_cup")
            rls.update("grip_cup", cmd, cmd - sag, target)
        np.testing.assert_allclose(rls.correction("grip_cup"), sag, atol=0.05)
        # 상한: 5° 처짐이어도 보정은 3° 까지
        big = ds.JointBiasRLS(max_corr_deg=3.0, gate_deg=8.0)
        for _ in range(30):
            cmd = target + big.correction("x")
            big.update("x", cmd, cmd - np.array([5.0, 0, 0, 0, 0]), target)
        self.assertLessEqual(np.max(np.abs(big.correction("x"))), 3.0 + 1e-9)
        # 게이트: 부딪혀서 20° 어긋나면 배우지 않음
        before = rls.correction("grip_cup").copy()
        self.assertFalse(rls.update("grip_cup", target, target - 20, target))
        np.testing.assert_array_equal(rls.correction("grip_cup"), before)
        rls.reset()
        np.testing.assert_array_equal(rls.correction("grip_cup"), np.zeros(5))

    def test_save_load_snaps_back_when_poses_change(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "rls.json"
            r = ds.JointBiasRLS()
            r.update("home", np.ones(5), np.zeros(5), np.ones(5) * 0.5)
            r.save(p, digest="aaa")
            self.assertTrue(ds.JointBiasRLS().load(p, digest="aaa"))
            self.assertFalse(ds.JointBiasRLS().load(p, digest="bbb"))


@unittest.skipUnless(_HAS_DEPS, "pyserial / pyyaml 필요")
class RegisterTest(unittest.TestCase):
    def setUp(self):
        from cup_arm import load_config

        self.arm_cfg = load_config()
        self.teach_cfg = ds.load_teach_config()

    def test_reads_arm_teach_format(self):
        """arm/teach.py 가 저장하는 형식(0~1 비율)을 SDK 와 같은 각도로 푼다."""
        from soarm.driver_sdk import JOINT_LIMITS, window_fraction
        from soarm.robot import deg_to_pos, pos_to_deg

        want = {1: 12.0, 2: -40.0, 3: 55.0, 4: 30.0, 5: -10.0, 6: 5.0}
        entry = {"positions": {str(j): window_fraction(deg_to_pos(a), JOINT_LIMITS[j]) for j, a in want.items()},
                 "format": "normalized"}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "poses.json"
            p.write_text(json.dumps({"home": entry}), encoding="utf-8")
            got = ds.load_taught_poses(p)["home"]
        expect = [pos_to_deg(deg_to_pos(want[j])) for j in ds.ARM_JOINTS]
        np.testing.assert_allclose(got, expect, atol=0.2)

    def test_register_requires_all_poses_and_locks(self):
        with tempfile.TemporaryDirectory() as d:
            poses = ds.load_taught_poses(ds.make_fake_poses(Path(d) / "fake.json"))
            partial = {k: v for k, v in poses.items() if k != "hook_pull"}
            with self.assertRaises(KeyError):
                ds.SkillBank.register(partial, self.teach_cfg, self.arm_cfg)
            bank = ds.SkillBank.register(poses, self.teach_cfg, self.arm_cfg)
            with self.assertRaises(ValueError):
                bank.keyframes["home"][0] = 1.0              # 등록된 기억은 잠김
            out = bank.save(Path(d) / "bank.npz")
            back = ds.SkillBank.load(out)
            self.assertEqual(back.digest, bank.digest)
            self.assertEqual(list(back.skills), ["pick", "lid", "pour", "drop", "home"])


@unittest.skipUnless(_HAS_DEPS, "pyserial / pyyaml 필요")
class TransportTest(unittest.TestCase):
    def test_cup_offset_moves_claw_by_offset(self):
        tr = ds.CupOffsetTransport([1, 1, 1, 1, 1], [0, 0, 0, 0, 0], max_shift_m=0.06)
        q = np.array([10.0, -20.0, 30.0, 40.0, 0.0])
        np.testing.assert_allclose(tr.shift(q, (0, 0)), q)
        q2 = tr.shift(q, (0.02, -0.01))
        moved = tr.claw_xyz(q2) - tr.claw_xyz(q)
        np.testing.assert_allclose(moved, [0.02, -0.01, 0.0], atol=2e-3)
        with self.assertRaises(ValueError):
            tr.shift(q, (0.1, 0.0))


@unittest.skipUnless(_HAS_DEPS, "pyserial / pyyaml 필요")
class EndToEndFakeArmTest(unittest.TestCase):
    """teach_dtra → run_dtra_arm 를 가상 팔로 끝까지. 저장소 파일은 건드리지 않는다(임시 폴더에서 실행)."""

    def setUp(self):
        _fresh_fake_bus()
        self._cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)

    def tearDown(self):
        os.chdir(self._cwd)
        self._tmp.cleanup()

    def test_teach_then_run_full_cup(self):
        from vision import run_dtra_arm, teach_dtra

        self.assertEqual(teach_dtra.main(["--port", "fake"]), 0)
        self.assertTrue(Path("robot_state/memory/dtra_skills.npz").exists())
        with self.assertLogs("dtra_teach", level="INFO") as logs:
            rc = run_dtra_arm.main(["--port", "fake", "--time-scale", "20"])
        self.assertEqual(rc, 0)
        done = [m for m in logs.output if "완료 |" in m]
        self.assertTrue(done and "폴백 없음" in done[0], logs.output)
        self.assertIn("토크 끔", "\n".join(logs.output))
        rls = json.loads(Path("robot_state/memory/dtra_rls.json").read_text(encoding="utf-8"))
        self.assertGreater(rls["n_write"], 0)

    def test_falls_back_to_pose_replay(self):
        from vision import run_dtra_arm, teach_dtra

        teach_dtra.main(["--port", "fake"])
        real = ds.DTRASkillExecutor.run_skill

        def flaky(self_, skill):
            if skill == "lid":
                raise RuntimeError("시험용 오류")
            return real(self_, skill)

        with mock.patch.object(ds.DTRASkillExecutor, "run_skill", flaky), \
                mock.patch("cup_arm.CupArm.remove_lid") as replay, \
                self.assertLogs("dtra_teach", level="INFO") as logs:
            rc = run_dtra_arm.main(["--port", "fake", "--time-scale", "20"])
        self.assertEqual(rc, 0)
        replay.assert_called_once()
        self.assertTrue(any("자세 재생" in m for m in logs.output))

    def test_run_without_bank_tells_what_to_do(self):
        from vision import run_dtra_arm

        self.assertEqual(run_dtra_arm.main(["--port", "fake"]), 1)


@unittest.skipUnless(_HAS_DEPS, "pyserial / pyyaml 필요")
class SeeRoutingTest(unittest.TestCase):
    """보고 판단해서 행동 고르기: 뚜껑 없으면 뚜껑 단계 생략, 모르는 물건은 집지 않음."""

    ROUTES = {"paper_cup_with_lid": ["pick", "lid", "pour", "drop", "home"],
              "paper_cup_no_lid": ["pick", "pour", "drop", "home"], "OTHER_TRASH": []}

    def test_voter_needs_repeats_and_confidence(self):
        from vision.dtra_see import StableVoter

        v = StableVoter(n=3, min_conf=0.5)
        self.assertIsNone(v.feed("paper_cup_with_lid", 0.9))
        self.assertIsNone(v.feed("paper_cup_no_lid", 0.9))          # 바뀌면 처음부터
        self.assertIsNone(v.feed("paper_cup_no_lid", 0.9))
        self.assertEqual(v.feed("paper_cup_no_lid", 0.9), "paper_cup_no_lid")
        v.reset()
        for _ in range(2):
            v.feed("paper_cup_with_lid", 0.2)                        # 확신 낮음 → 모르는 물건
        self.assertEqual(v.feed("paper_cup_with_lid", 0.2), "OTHER_TRASH")

    def test_plan_for(self):
        from vision.dtra_see import plan_for

        self.assertEqual(plan_for("paper_cup_no_lid", self.ROUTES), ["pick", "pour", "drop", "home"])
        self.assertEqual(plan_for("popcorn_bucket", self.ROUTES), [])   # 등록 안 된 것 → 집지 않음

    def test_see_loop_rejects_then_picks_without_lid_step(self):
        from types import SimpleNamespace

        from vision import run_dtra_arm

        script = ["OTHER_TRASH"] * 3 + ["EMPTY"] * 3 + ["paper_cup_no_lid"] * 3

        class StubWatcher:
            paused, decision = True, ""

            def __init__(self):
                self.i, self.t = 0, 0.0

            def reset_background(self):
                return True

            def latest(self):
                lab = script[min(self.i, len(script) - 1)]
                self.i += 1
                self.t += 1.0
                return SimpleNamespace(status=lab, confidence=0.9), self.t

        ran = []
        ex = SimpleNamespace(run_skill=lambda s: ran.append(("skill", s)))
        cfg = {"routes": self.ROUTES, "persistence": 3, "min_confidence": 0.5}
        with mock.patch("vision.dtra_see.time.sleep"):
            run_dtra_arm.see_loop(ex, StubWatcher(), cfg, 1, lambda seq: ran.append(("seq", seq)), ask=lambda _m: "")
        self.assertEqual(ran, [("skill", "home"), ("seq", ["pick", "pour", "drop", "home"])])


@unittest.skipUnless(_HAS_DEPS, "pyserial / pyyaml 필요")
class BabbleLearnTest(unittest.TestCase):
    """옹알이 학습: 예측 오차가 줄고, 배운 보정을 쓰면 처음 보는 자세에서 더 정확해야 한다."""

    def test_sag_rls_learns_pose_dependent_sag(self):
        from vision.babble_learn import SagRLS, features

        rng = np.random.default_rng(1)
        true_w = rng.normal(0, 0.5, size=(4, 7))
        m = SagRLS()
        errs = []
        for _ in range(60):
            q = rng.uniform(-60, 60, size=5)
            sag = true_w @ features(q)
            errs.append(np.mean(np.abs(sag - m.predict(q))))
            m.update(q, sag)
        self.assertLess(np.mean(errs[-10:]), 0.05 * np.mean(errs[:3]))

    def test_fake_arm_end_to_end_report(self):
        from vision import babble_learn

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                rc = babble_learn.main(["--port", "fake", "--moves", "10", "--tests", "3", "--speed", "3000", "--yes"])
                self.assertEqual(rc, 0)
                out = sorted(Path("robot_state/babble").iterdir())[-1]
                res = json.loads((out / "report.json").read_text(encoding="utf-8"))
                self.assertTrue((out / "summary.txt").exists())
            finally:
                os.chdir(cwd)
        self.assertLess(res["pred_err_last_deg"], res["pred_err_first_deg"])
        self.assertLess(res["arrive_comp_mean_deg"], res["arrive_raw_mean_deg"])


class RoiTest(unittest.TestCase):
    """판별 구역: 저장·불러오기, 잘라 내기, 너무 작은 구역 거절."""

    def test_roi_roundtrip_and_crop(self):
        from vision import roi as R

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                self.assertIsNone(R.load_roi(1))
                saved = R.save_roi(1, [0.75, 0.6, 0.25, 0.1])          # 순서 뒤집혀도 정리됨
                self.assertEqual(saved, (0.25, 0.1, 0.75, 0.6))
                self.assertEqual(R.load_roi(1), saved)
                frame = np.zeros((100, 200, 3), np.uint8)
                c, (ox, oy) = R.crop(frame, saved)
                self.assertEqual((c.shape[1], c.shape[0], ox, oy), (100, 50, 50, 10))
                with self.assertRaises(ValueError):
                    R.save_roi(1, [0.1, 0.1, 0.12, 0.5])
                R.save_roi(1, None)
                self.assertIsNone(R.load_roi(1))
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
