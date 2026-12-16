"""모터 경고(main/console/motor_watch.py) 시험.

    python -m pytest main/tests/test_motor_watch.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main.console.motor_watch import MotorWatch  # noqa: E402
from main.console.pi_link import FakeArm, _norm  # noqa: E402


def arm(connected=True, **change):
    """change: j3={"temp": 55} 처럼 관절 하나의 값만 바꾼다"""
    joints = [{"id": i, "name": f"{i}번", "deg": 0.0, "torque": True, "temp": 33, "load": 0} for i in range(1, 7)]
    for k, v in change.items():
        joints[int(k[1:]) - 1].update(v)
    return _norm({"ok": True, "connected": connected, "joints": joints})["arm"]


def feed(w, a, n, running=True):
    for _ in range(n):
        w.update(a, running)
    return w.alerts()


def test_normal_has_no_alert():
    assert feed(MotorWatch(), arm(j3={"load": 324}), 10) == []      # 300 g 컵을 들었을 때 실측값


def test_temperature_levels_and_clear():
    notes = []
    w = MotorWatch(notes.append)
    assert feed(w, arm(j6={"temp": 50}), 1) == []                    # 한 번 튄 값은 무시
    assert feed(w, arm(j6={"temp": 51}), 1)[0]["level"] == "warn"
    assert feed(w, arm(j6={"temp": 60}), 1)[0]["level"] == "danger"
    assert feed(w, arm(j6={"temp": 58}), 5)[0]["level"] == "danger"  # 기준 근처에서 깜빡이지 않음
    assert feed(w, arm(j6={"temp": 56}), 1)[0]["level"] == "warn"
    assert feed(w, arm(j6={"temp": 48}), 5)[0]["level"] == "warn"
    assert feed(w, arm(j6={"temp": 46}), 2) != []
    assert feed(w, arm(j6={"temp": 46}), 1) == []
    assert len(notes) == 4                                           # 주의 → 위험 → 주의 → 해제, 되풀이해 남기지 않음


def test_load_needs_to_last_and_skips_gripper():
    w = MotorWatch()
    assert feed(w, arm(j2={"load": -900}), 2) == []                  # 움직이는 순간의 큰 부하
    assert feed(w, arm(), 1) == []
    assert feed(w, arm(j2={"load": -900}), 2) == []                  # 끊겼으면 처음부터 다시 센다
    assert "90%" in feed(w, arm(j2={"load": -900}), 1)[0]["title"]
    assert feed(MotorWatch(), arm(j6={"load": 1000}), 10) == []


def test_offline_one_and_all():
    got = feed(MotorWatch(), arm(j4={"deg": None, "temp": None, "load": None}), 3)
    assert len(got) == 1 and "4번" in got[0]["title"] and got[0]["level"] == "danger"
    got = feed(MotorWatch(), arm(**{f"j{i}": {"deg": None, "torque": False} for i in range(1, 7)}), 3)
    assert len(got) == 1 and "USB" in got[0]["hint"]                 # 12/16 USB 다시 꽂았을 때와 같은 모양


def test_torque_off_only_while_running():
    assert feed(MotorWatch(), arm(j2={"torque": False}), 5, running=False) == []
    assert "풀렸" in feed(MotorWatch(), arm(j2={"torque": False}), 2)[0]["title"]


def test_disconnected_resets():
    w = MotorWatch()
    assert feed(w, arm(j1={"temp": 65}), 2)
    assert feed(w, arm(connected=False), 1) == []


def test_fake_arm_reports_temp_and_load():
    f = FakeArm()
    f.ensure_connected()
    f.temps[6] = 62
    assert feed(MotorWatch(), f.status()["arm"], 2, running=False)[0]["level"] == "danger"


def test_note_runs_outside_lock():
    """알림을 남기는 중에도 화면 요청(alerts)이 기다리지 않는다"""
    free = []

    def note(_msg):
        free.append(w._lock.acquire(timeout=1))
        if free[-1]:
            w._lock.release()

    w = MotorWatch(note)
    feed(w, arm(j1={"temp": 65}), 2)
    feed(w, arm(), 3)
    assert free == [True, True]                                      # 경고, 해제
