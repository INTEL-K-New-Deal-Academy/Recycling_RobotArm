"""벨트가 멈춘 뒤 뚜껑 유무를 다시 확인하는 시험 (#192, 팔·카메라 없이).

    python -m unittest main/tests/test_arrival_lid.py -v
"""
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main.console import runner as runner_mod  # noqa: E402
from main.console.runner import Runner, Stopped  # noqa: E402

FRAME = 0.1     # 비전 판정 간격 (약 10Hz)


class FakeArm:
    def belt_on(self): pass
    def belt_off(self): pass

    def status(self):
        steps = ["pick", "lid", "pour", "drop"]
        return {"steps": steps, "step_poses": {s: [s] for s in steps}, "teach": {"belt_delay": 0.0}}


class FakeStore:
    def names(self): return {}


class FakeVision:
    """verdict(만든 뒤 지난 초) → True | False | None(컵으로 안 보임). FRAME 마다 새 판정이 나온다"""
    def __init__(self, verdict):
        self.verdict, self.t0 = verdict, time.monotonic()

    def recognition(self, names):
        t = time.monotonic() - self.t0
        made = int(t / FRAME) * FRAME
        lid = self.verdict(made)
        return {"ok": True, "kind": "unknown" if lid is None else "target", "label": "컵", "has_lid": lid,
                "cup": {"is_cup": lid is not None, "stable": True, "seq": 1, "age_sec": round(t - made, 2)}}


class ArrivalLidTest(unittest.TestCase):
    def setUp(self):
        for k, v in {"ARRIVAL_SETTLE_SEC": 0.2, "ARRIVAL_LID_SEC": 0.8}.items():
            p = mock.patch.object(runner_mod, k, v)
            p.start()
            self.addCleanup(p.stop)
        self.notes = []

    def run_cup(self, verdict, first, seq=1):
        r = Runner(FakeArm(), FakeVision(verdict), FakeStore(), self.notes.append)
        ran = []
        r._run_steps = lambda run, *a, **k: ran.append(run[0])
        r._lid_with_retry = lambda *a, **k: ran.append("lid")
        r.belt = True
        ev = {"kind": "target", "label": "컵", "has_lid": first, "seq": seq}
        r._stop_belt_for_cup(ev)
        r._handle_cup(ev)
        return ran

    def test_moving_lid_then_nolid_skips_hook(self):
        """이번 버그: 움직일 때 '있음', 멈춘 뒤 '없음' → 걸쇠를 건너뛴다"""
        self.assertEqual(self.run_cup(lambda t: t < 0.15, True), ["pick", "pour", "drop"])
        self.assertTrue(any("바뀜" in n for n in self.notes))

    def test_moving_nolid_then_lid_opens(self):
        self.assertEqual(self.run_cup(lambda t: t >= 0.15, False), ["pick", "lid", "pour", "drop"])

    def test_same_verdict_kept(self):
        self.assertIn("lid", self.run_cup(lambda t: True, True))
        self.assertNotIn("lid", self.run_cup(lambda t: False, False))

    def test_flickering_or_hidden_keeps_first(self):
        flicker = lambda t: round(t / FRAME) % 2 == 0   # noqa: E731
        for verdict in (flicker, lambda t: None):
            self.assertIn("lid", self.run_cup(verdict, True))
            self.assertNotIn("lid", self.run_cup(verdict, False))
        self.assertTrue(any("확인하지 못함" in n for n in self.notes))

    def test_frozen_vision_is_not_counted(self):
        """비전이 멈춰 같은 판정만 남아 있으면 새 판정으로 세지 않는다"""
        r = Runner(FakeArm(), FakeVision(lambda t: False), FakeStore(), self.notes.append)
        made = time.monotonic()
        r.vision.recognition = lambda names: {
            "ok": True, "kind": "target", "has_lid": False,
            "cup": {"is_cup": True, "age_sec": round(time.monotonic() - made, 2)}}
        self.assertIs(r._recheck_has_lid({"label": "컵", "has_lid": True, "seq": 1}), True)

    def test_virtual_cup_skips_recheck(self):
        self.assertNotIn("lid", self.run_cup(lambda t: True, False, seq=None))

    def test_stop_while_rechecking(self):
        r = Runner(FakeArm(), FakeVision(lambda t: True), FakeStore(), self.notes.append)
        r._stop.set()
        with self.assertRaises(Stopped):
            r._recheck_has_lid({"label": "컵", "has_lid": True, "seq": 1})


if __name__ == "__main__":
    unittest.main()
