"""컵 도착 위치 보정 IK 방식 (pick_offset_ik.py, #167) 시험 — 가상 팔 + 가짜 팔캠으로 손끝 이동·닫힌 루프·축 맞추기를 확인한다.

가짜 팔캠: 컵이 기준 자리에서 cup_cm 만큼 벗어나 있고, 손끝이 기준 자세(approach_grip)에서 s 만큼 옮겨 가 있으면
화면 속 차이는 J_TRUE · (cup_cm - s) 로 보인다 (손목 카메라라 축이 돌아가 있고 축척도 다르다고 가정).

    cd arm && python -m pytest tests -q
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

ARM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARM_DIR))

import soarm.robot as soarm_robot  # noqa: E402
from soarm import RobotError  # noqa: E402
from soarm.fake import FOLDED, FakeBus, FakeSerial  # noqa: E402
from soarm.kinematics import fk  # noqa: E402
from soarm.robot import deg_to_pos, pos_to_deg  # noqa: E402

import cup_arm  # noqa: E402
import pick_offset_ik  # noqa: E402
from board_pass import servo_to_urdf_deg, tool_pitch, urdf_deg_to_servo  # noqa: E402
from cup_arm import CupArm, load_config  # noqa: E402
from pick_offset_ik import PickOffsetIK, shift_pose  # noqa: E402

PICK = ["approach_cup", "approach_grip", "grip_cup", "lift_cup"]
# 팔을 앞으로 뻗은 자세들 (URDF 각도, 도). approach_grip → grip_cup 은 조금 더 앞으로, lift_cup 은 위로
Q = {
    "approach_cup": [0.0, -30.0, 40.0, 60.0, 0.0],
    "approach_grip": [0.0, -20.0, 30.0, 60.0, 0.0],
    "grip_cup": [0.0, -15.0, 25.0, 60.0, 0.0],
    "lift_cup": [0.0, -25.0, 25.0, 60.0, 0.0],
}
J_TRUE = np.array([[0.0, -1.3], [1.1, 0.2]])      # 컵 1 cm → 팔캠 차이 (cm). 축이 돌아가 있음
J_ARM = -J_TRUE                                    # 손끝 1 cm → 팔캠 차이. 축 맞추기가 재는 값 (손끝을 옮기면 반대로 보임)


def tip_xy(arm, name=None):
    pos = arm.bot.positions() if name is None else {s: deg_to_pos(a) for s, a in arm.bot.poses()[name]["angles"].items()}
    return fk(servo_to_urdf_deg(pos))[:2] * 100       # cm


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["port"] = "fake"
    c["speed"] = {k: 4000 for k in c["speed"]}
    c["wait"] = {k: 0 for k in c["wait"]}
    c["weight_comp"] = {**c["weight_comp"], "enabled": False}
    c["poses"]["approach_grip"] = "approach_grip"
    c["pick_offset"] = {**c["pick_offset"], "enabled": False}      # 티칭 보간(#162)은 끔
    c["pick_offset_ik"] = {**c["pick_offset_ik"], "enabled": True, "settle_sec": 0, "read_timeout_sec": 0.3,
                        "state_file": str(tmp_path / "pick_offset.json")}
    return c


@pytest.fixture
def arm(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(soarm_robot, "POSES_FILE", tmp_path / "poses.json")
    pick_offset_ik._SHARED.clear()
    FakeSerial.bus = FakeBus(present=FOLDED)
    monkeypatch.setattr(cup_arm, "load_config", lambda *_a, **_k: cfg)
    a = CupArm.from_config(config_path=tmp_path / "config.yaml")
    for name, q in Q.items():
        a.bot.move_all({sid: pos_to_deg(p) for sid, p in urdf_deg_to_servo(np.array(q)).items()})
        a.bot.wait_until_settled(timeout=2)
        a.bot.save_pose(name)
    yield a
    pick_offset_ik._SHARED.clear()


def fake_cam(arm, cup_cm, ok=True):
    ref = tip_xy(arm, "approach_grip")

    def read():
        if not ok:
            return {"ok": False, "reason": "컵 미감지", "dx_cm": None, "dy_cm": None}
        o = J_TRUE @ (np.asarray(cup_cm, float) - (tip_xy(arm) - ref))
        return {"ok": True, "dx_cm": round(float(o[0]), 2), "dy_cm": round(float(o[1]), 2), "age_sec": 0.0}
    arm.offset.reader = read
    return ref


def run_pick(arm):
    arm.grip("open")
    for k in PICK:
        arm.go(k)
        if k == "grip_cup":
            arm.grip("hold")


def test_shift_pose_moves_tip_flat():
    """손끝만 수평으로 옮기고 높이·기울기·손목 회전은 그대로"""
    target = {sid: pos_to_deg(p) for sid, p in urdf_deg_to_servo(np.array(Q["grip_cup"])).items()}
    q0 = servo_to_urdf_deg({s: deg_to_pos(target[s]) for s in range(1, 6)})
    out = shift_pose(target, (0.015, -0.01))
    q1 = servo_to_urdf_deg({s: deg_to_pos(out[s]) for s in range(1, 6)})
    d = fk(q1) - fk(q0)
    assert d[:2] == pytest.approx([0.015, -0.01], abs=1.5e-3)
    assert d[2] == pytest.approx(0.0, abs=1.5e-3)
    assert tool_pitch(q1) == pytest.approx(tool_pitch(q0), abs=0.01)
    assert out[5] == target[5]
    assert shift_pose(target, (0.0002, 0.0)) == target


def test_pick_corrects_and_shifts_grip(arm):
    """컵이 벗어나 있으면 approach_grip 에서 맞추고, grip_cup·lift_cup 도 같은 만큼 옮겨 간다"""
    arm.offset.J = J_ARM * 0.85                      # 축 맞추기 값이 조금 틀려도 수렴
    cup = np.array([1.5, -1.0])
    fake_cam(arm, cup)
    grip_ref = tip_xy(arm, "grip_cup")
    lift_ref = tip_xy(arm, "lift_cup")
    seen = {}
    real_go = arm.go

    def spy(k, *a, **kw):
        real_go(k, *a, **kw)
        seen[k] = tip_xy(arm)
    arm.go = spy
    run_pick(arm)
    L = arm.offset.last
    assert L["err_cm"] <= arm.offset.tol_cm
    assert np.asarray(L["shift_cm"]) == pytest.approx(cup, abs=0.4)
    assert seen["grip_cup"] - grip_ref == pytest.approx(cup, abs=0.4)
    assert seen["lift_cup"] - lift_ref == pytest.approx(cup, abs=0.4)
    arm.grip("open")                                 # 컵을 놓으면 이동량은 지운다
    assert not np.any(arm.offset.shift_cm)


def test_cup_in_place_moves_nothing(arm):
    arm.offset.J = J_ARM
    fake_cam(arm, [0.05, 0.0])
    run_pick(arm)
    assert arm.offset.last["iters"] == 0
    assert arm.offset.target_for("grip_cup", arm.bot.poses()["grip_cup"]["angles"]) is None


def test_calibrate_finds_axes(arm):
    """컵을 그대로 두고 손끝을 X·Y 로 옮겨 보면 J 를 잰다 (손끝을 옮기면 화면 속 차이는 반대로 바뀜)"""
    fake_cam(arm, [0.3, 0.2])
    with arm.offset.override(False):
        for k in PICK[:2]:                           # approach_grip 까지만 (패널 「축 맞추기」와 같게)
            arm.go(k)
    target = arm.bot.poses()["approach_grip"]["angles"]
    J = arm.offset.calibrate(arm, "approach_grip", target, 4000)
    assert J == pytest.approx(J_ARM, abs=0.15)
    assert tip_xy(arm) == pytest.approx(tip_xy(arm, "approach_grip"), abs=0.15)   # 티칭 자세로 돌아옴
    again = PickOffsetIK(arm.cfg["pick_offset_ik"])       # 파일에 남아 재시작해도 그대로
    assert again.J == pytest.approx(J, abs=1e-3)


def test_needs_calibration_first(arm):
    fake_cam(arm, [1.0, 0.0])
    with pytest.raises(RobotError, match="축 맞추기"):
        run_pick(arm)


def test_stops_when_camera_cannot_see(arm):
    arm.offset.J = J_ARM
    fake_cam(arm, [1.0, 0.0], ok=False)
    with pytest.raises(RobotError, match="컵 미감지"):
        run_pick(arm)


def test_stops_when_too_far(arm):
    arm.offset.J = J_ARM
    fake_cam(arm, [4.0, 0.0])
    with pytest.raises(RobotError, match="한도"):
        run_pick(arm)


def test_disabled_keeps_teaching(arm):
    arm.offset.J = J_ARM
    arm.offset.enabled = False
    calls = []
    arm.offset.reader = lambda: calls.append(1) or {}
    run_pick(arm)
    assert not calls and arm.offset.last is None


def test_stops_when_both_methods_on(arm):
    """티칭 보간(pick_offset, #162)과 IK 를 함께 켜면 컵을 잡으러 가지 않는다"""
    arm.offset.J = J_ARM
    fake_cam(arm, [1.0, 0.0])
    arm.pick_off.enabled = True
    with pytest.raises(RobotError, match="두 방식"):
        run_pick(arm)


def test_panel_state_and_both_on_guard(arm, monkeypatch):
    """팔 시험 패널: 상태에 pick_offset_ik 가 붙고, 티칭 보간이 켜져 있으면 IK 를 켜지 못한다"""
    import arm_ui as A
    ui = A.ArmUI("fake", None, connect=False)
    ui.cfg = arm.cfg
    st = ui.state()
    assert st["pick_offset_ik"]["look_pose"] == "approach_grip" and st["pick_offset_ik"]["in_pick"]
    ui.cfg = {**arm.cfg, "pick_offset": {**arm.cfg["pick_offset"], "enabled": True}}
    with pytest.raises(RobotError, match="티칭 보간"):
        ui.cmd("pick_offset_set", {"enabled": True})


def test_http_error_shows_panel_reason(monkeypatch):
    """팔캠 패널이 400 으로 거절하면 본문의 이유를 그대로 보여 준다 (12/16 실기: 컵 미등록)"""
    import io
    import urllib.error
    import pick_offset_ik

    def fake_urlopen(req, timeout=0):
        body = io.BytesIO('{"ok": false, "error": "먼저 컵을 등록하세요"}'.encode())
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, body)
    monkeypatch.setattr(pick_offset_ik.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RobotError, match="먼저 컵을 등록하세요"):
        pick_offset_ik._http_json("http://127.0.0.1:9/pickup-ref", {})
