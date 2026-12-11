"""arm_ui 시험 — 두 팔 캘리브레이션, 전체 속도 저장, 자세 추가·삭제, 멈춤 신호 풀기 (2026-12-07).

가상 팔·가상 리드암으로, 실제 data/ 파일은 건드리지 않는다.

    cd arm && python -m pytest tests -q
"""
import json
import shutil
import sys
import time
from pathlib import Path

import pytest

ARM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARM_DIR))

import soarm.robot as soarm_robot  # noqa: E402

import arm_ui as A  # noqa: E402


@pytest.fixture
def ui(tmp_path, monkeypatch):
    """data/ 아래 파일을 모두 임시 폴더로 바꾼 가상 시험 화면"""
    monkeypatch.setattr(soarm_robot, "POSES_FILE", tmp_path / "poses.json")
    shutil.copy(ARM_DIR / "data" / "calibration.json", tmp_path / "calibration.json")
    monkeypatch.setattr(A, "DATA_DIR", tmp_path)
    monkeypatch.setattr(A, "LEADER_CAL_FILE", tmp_path / "leader_calibration.json")
    monkeypatch.setattr(A, "SPEED_FILE", tmp_path / "speed.json")
    monkeypatch.setattr(A, "SEQ_FILE", tmp_path / "step_sequence.json")
    monkeypatch.setattr(A, "POSE_SPEEDS_FILE", tmp_path / "pose_speeds.json")
    for s in A.JOINT_LIMITS:                       # 가동범위 저장 시험이 다른 시험에 새지 않게
        monkeypatch.setitem(A.JOINT_LIMITS, s, dict(A.JOINT_LIMITS[s]))
    for s in A.SEQ_STEPS:
        monkeypatch.setitem(A.STEP_POSES, s, list(A.SEQ_DEFAULT[s]))
    u = A.ArmUI("fake", "fake")
    u.connect()
    yield u
    u.cancel.set()
    A._CAL["active"] = False
    time.sleep(0.15)


def _wait_idle(u, sec=3.0):
    end = time.time() + sec
    while u.busy and time.time() < end:
        time.sleep(0.05)
    assert not u.busy


def _calibrate(u):
    """두 팔이 같은 자세라고 맞추고 기준 자세를 저장한다"""
    u.cmd("cal_start", {})
    f = u.bot.positions()
    u.leader.pos.update({s: v for s, v in f.items() if v is not None})
    u.cmd("cal_mid", {})
    u.cmd("cal_save", {})
    _wait_idle(u)
    return f


# ── 두 팔 캘리브레이션 ──────────────────────────────────────────────────
def test_calibration_needs_start_and_mid(ui):
    with pytest.raises(A.RobotError, match="캘리브레이션 시작"):
        ui.cmd("cal_save", {})
    ui.cmd("cal_start", {})
    with pytest.raises(A.RobotError, match="실행 중"):
        ui.cmd("follow", {})                       # 재는 동안 다른 동작은 막힌다
    with pytest.raises(A.RobotError, match="기준 자세"):
        ui.cmd("cal_save", {})


def test_follow_moves_same_angle_from_reference(ui):
    f0 = _calibrate(ui)
    assert A.load_leader_cal()["follower_mid"]["1"] == f0[1]
    ui.cmd("follow", {})
    ui.leader.pos[1] += 100                        # 리드암 베이스 약 8.8°
    time.sleep(1.0)
    assert abs(ui.bot.positions()[1] - (f0[1] + 100)) <= 5
    ui.cmd("follow_stop", {})
    _wait_idle(ui)


def test_invert_reverses_joint(ui):
    f0 = _calibrate(ui)
    ui.cmd("cal_invert", {"joint": 1, "on": True})
    ui.leader.pos[1] += 100
    goal = A._cal_goal(A.load_leader_cal(), ui.leader.get_all_positions())
    assert goal[1] == f0[1] - 100


def test_follow_refuses_big_jump(ui):
    f0 = _calibrate(ui)
    ui.leader.pos[1] += 800                        # 약 70° 차이 — 갑자기 크게 움직이지 않게 거절
    with pytest.raises(A.RobotError, match="많이 달라"):
        ui.cmd("follow", {})
    assert ui.bot.positions()[1] == f0[1]


def test_range_save_needs_full_motion_and_backs_up(ui, tmp_path):
    ui.cmd("cal_start", {})
    ui.cmd("cal_mid", {})
    with pytest.raises(A.RobotError, match="끝까지 움직이지 않은"):
        ui.cmd("cal_save", {"ranges": True})
    A._CAL["f"].update({1: (700, 3480), 2: (850, 3300), 3: (800, 3120), 4: (780, 3200)})
    ui.cmd("cal_save", {"ranges": True})
    cal = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))["joints"]
    assert (cal["2"]["min"], cal["2"]["max"]) == (850 + A.CAL_MARGIN, 3300 - A.CAL_MARGIN)
    assert cal["6"]["min"] == 1518                 # 그리퍼는 안 잰다
    assert list(tmp_path.glob("calibration.json.bak-*"))


# ── 전체 속도 저장 ──────────────────────────────────────────────────────
def test_speed_is_saved_and_reloaded(ui):
    ui.cmd("set_speed", {"pct": 20})
    assert A._load_speed_pct() == 20               # 다시 켜면 이 값으로 시작
    ui.cmd("set_speed", {"pct": "config"})
    assert A._load_speed_pct() is None
    A.SPEED_FILE.write_text("garbage", encoding="utf-8")
    assert A._load_speed_pct() is None             # 깨진 파일은 기본값


# ── 자세 추가·삭제 ─────────────────────────────────────────────────────
def test_add_and_delete_pose(ui):
    ui.cmd("seq_add", {"name": "lift_high", "step": "pick", "after": "lift_cup"})
    ui.cmd("seq_add", {"name": "pre_grip", "step": "pick", "after": "approach_cup"})
    assert A.STEP_POSES["pick"] == ["approach_cup", "pre_grip", "approach_grip", "grip_cup", "lift_cup", "lift_high"]
    assert "lift_high" in ui.state()["poses"]      # 화면에 「지금 자세 저장」이 생긴다
    ui.cmd("seq_delete", {"keys": ["approach_cup"]})
    assert "approach_cup" not in A.STEP_POSES["pick"]
    assert json.loads(A.SEQ_FILE.read_text(encoding="utf-8"))["pick"][0] == "pre_grip"   # 재시작해도 남음
    ui.cmd("seq_reset", {})
    assert A.STEP_POSES["pick"] == ["approach_cup", "approach_grip", "grip_cup", "lift_cup"]


@pytest.mark.parametrize("body, msg", [
    ({"name": "bad name", "step": "pick"}, "띄어쓰기"),
    ({"name": "x", "step": "board"}, "단계는"),
    ({"name": "grip_cup", "step": "pick"}, "이미"),
])
def test_add_pose_rejects(ui, body, msg):
    with pytest.raises(A.RobotError, match=msg):
        ui.cmd("seq_add", body)


def test_protected_poses_cannot_be_deleted(ui):
    with pytest.raises(A.RobotError, match="지울 수 없습니다"):
        ui.cmd("seq_delete", {"keys": ["grip_cup"]})


def test_run_order_follows_list_and_keeps_gripper(ui, monkeypatch):
    """기본 목록이면 예전 동작 순서·속도 그대로, 추가한 자세는 그 자리에서 실행"""
    ui.cmd("seq_add", {"name": "lift_high", "step": "pick", "after": "lift_cup"})
    calls = []
    monkeypatch.setattr(A.CupArm, "go", lambda self, k, speed=None: calls.append(("go", k, speed)))
    monkeypatch.setattr(A.CupArm, "grip", lambda self, k: calls.append(("grip", k)))
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    arm = A.CupArm(ui.bot, ui.cfg)
    for s in ("pick", "lid", "pour", "drop"):
        A.STEPS[s](arm)
    c, h = arm.speed_carry, arm.speed_hook
    assert calls == [
        ("grip", "open"), ("go", "approach_cup", None), ("go", "approach_grip", None), ("go", "grip_cup", None),
        ("grip", "hold"), ("go", "lift_cup", c), ("go", "lift_high", c),
        ("go", "hook_ready", c), ("go", "hook_engage", h), ("go", "hook_pull", h), ("go", "hook_clear", h),
        ("go", "pour_pre_ready", c), ("go", "pour_ready", c), ("go", "pour_tilt", c), ("go", "pour_ready", None),
        ("go", "paper_bin", None), ("grip", "release"), ("go", "cup_drop", None), ("go", "come_back_home", None),
    ]


def test_seq_add_first(ui):
    """「맨 앞에」로 단계의 첫 자세 앞에 넣는다 (#149)"""
    msg = ui.cmd("seq_add", {"name": "pre_approach", "step": "pick", "after": A.SEQ_FIRST})
    assert "맨 앞" in msg
    assert A.STEP_POSES["pick"] == ["pre_approach", "approach_cup", "approach_grip", "grip_cup", "lift_cup"]
    ui.cmd("seq_add", {"name": "tail", "step": "pick", "after": ""})          # 빈 값은 예전처럼 맨 끝
    assert A.STEP_POSES["pick"][-1] == "tail"


def test_front_pose_keeps_lid_speed_and_pour_return(ui, monkeypatch):
    """뚜껑·붓기 단계 맨 앞에 넣어도 hook_ready 는 컵 든 속도, 붓기 끝은 pour_ready 로 돌아온다 (#149)"""
    ui.cmd("seq_add", {"name": "to_hook", "step": "lid", "after": A.SEQ_FIRST})
    ui.cmd("seq_add", {"name": "to_pour", "step": "pour", "after": A.SEQ_FIRST})
    calls = []
    monkeypatch.setattr(A.CupArm, "go", lambda self, k, speed=None: calls.append((k, speed)))
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    arm = A.CupArm(ui.bot, ui.cfg)
    A.STEPS["lid"](arm)
    A.STEPS["pour"](arm)
    c, h = arm.speed_carry, arm.speed_hook
    assert calls == [
        ("to_hook", c), ("hook_ready", c), ("hook_engage", h), ("hook_pull", h), ("hook_clear", h),
        ("to_pour", c), ("pour_pre_ready", c), ("pour_ready", c), ("pour_tilt", c), ("pour_ready", None),
    ]


# ── 멈춤 신호 ─────────────────────────────────────────────────────────
def test_stop_during_run_does_not_block_jog(ui):
    """실행 중 「멈춤」 뒤에도 미세 조정이 거절되지 않는다 (2026-12-07: 빈 메시지로 계속 거절됨)"""
    def run(arm):
        ui.cancel.set()                            # 실행 중에 「멈춤」을 누른 것과 같다
        raise A.Cancelled()
    ui._start("시험", run, ["home"], slow=False)
    _wait_idle(ui)
    assert not ui.cancel.is_set()
    ui.cmd("torque", {"on": True})
    assert "목표" in ui.cmd("jog", {"joint": 1, "deg": 1})


def _make_set(ui, tmp_path, name="세트A"):
    ui.bot.save_pose("home")
    ui.bot.save_pose("lift_cup")
    d = tmp_path / "pose_sets"
    d.mkdir(exist_ok=True)
    shutil.copy(tmp_path / "poses.json", d / f"{name}.json")
    return d


def test_set_edit_saves_only_changed_joint_as_new_set(ui, tmp_path):
    """세트 자세 관절각 고치기 (#130): 바꾼 관절만 바뀌고, 원래 세트·poses.json 은 그대로"""
    d = _make_set(ui, tmp_path)
    before = A.set_detail("세트A")["poses"]
    lift = next(p for p in before if p["name"] == "lift_cup")
    new_deg = round(lift["deg"]["3"] + 5.0, 1)
    msg = ui.cmd("set_edit_save", {"name": "세트A", "changes": {"lift_cup": {"3": new_deg}}, "save_as": "세트A_수정"})
    assert "세트A_수정" in msg
    after = {p["name"]: p for p in A.set_detail("세트A_수정")["poses"]}
    assert after["lift_cup"]["deg"]["3"] == pytest.approx(new_deg, abs=0.2)
    for sid in ("1", "2", "4", "5", "6"):
        assert after["lift_cup"]["deg"][sid] == lift["deg"][sid]
    assert after["lift_cup"]["edited"]
    assert A.set_detail("세트A")["poses"] == before                 # 원래 세트 그대로
    assert json.loads((d / "세트A.json").read_text(encoding="utf-8")) == \
        json.loads((tmp_path / "poses.json").read_text(encoding="utf-8"))


def test_set_edit_overwrite_backs_up_and_protected_refused(ui, tmp_path):
    d = _make_set(ui, tmp_path)
    ui.cmd("set_edit_save", {"name": "세트A", "changes": {"home": {"2": 1.0}}})
    assert list(d.glob("세트A.json.bak-edit-*"))
    _make_set(ui, tmp_path, name="새시도4_2단계_후크_개선_")
    with pytest.raises(ValueError, match="보호"):
        ui.cmd("set_edit_save", {"name": "새시도4_2단계_후크_개선_", "changes": {"home": {"2": 1.0}}})
