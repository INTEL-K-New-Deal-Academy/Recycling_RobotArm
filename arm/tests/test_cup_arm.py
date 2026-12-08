"""cup_arm 시험 — 가상 팔(port="fake")로, 실물 없이 동작 순서와 안전 정지를 확인한다.

    cd arm && python -m pytest tests -q
"""
import copy
import sys
from pathlib import Path

import pytest

ARM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARM_DIR))

import soarm.robot as soarm_robot  # noqa: E402
from soarm.fake import FOLDED, FakeBus, FakeSerial  # noqa: E402

import cup_arm  # noqa: E402
from cup_arm import CupArm, load_config  # noqa: E402


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["port"] = "fake"
    c["speed"] = {k: 4000 for k in c["speed"]}   # 시험은 빠르게
    c["wait"] = {k: 0 for k in c["wait"]}
    return c


@pytest.fixture
def poses_file(tmp_path, monkeypatch):
    """실제 data/poses.json 을 건드리지 않도록 임시 파일로 바꾼다"""
    p = tmp_path / "poses.json"
    monkeypatch.setattr(soarm_robot, "POSES_FILE", p)
    return p


@pytest.fixture
def make_arm(cfg, poses_file, monkeypatch):
    def _make(teach_all=True):
        FakeSerial.bus = FakeBus(present=FOLDED)       # 시험마다 새 가상 팔
        cfg_path = poses_file.parent / "config.yaml"
        monkeypatch.setattr(cup_arm, "load_config", lambda *_a, **_k: cfg)
        arm = CupArm.from_config(config_path=cfg_path)
        if teach_all:
            for i, name in enumerate(cfg["poses"].values()):
                arm.bot.move_all({"base": -10 + 2 * i, "elbow": 5 + i})   # 자세마다 다른 각도
                arm.bot.wait_until_settled(timeout=2)
                arm.bot.save_pose(name)
            arm.bot.go_pose(cfg["poses"]["home"], timeout=2)
        return arm
    return _make


def record_moves(arm, monkeypatch):
    visited = []
    real = arm.bot.go_pose

    def spy(name, *a, **k):
        visited.append(name)
        return real(name, *a, **k)

    monkeypatch.setattr(arm.bot, "go_pose", spy)
    return visited


def test_process_cup_order(make_arm, monkeypatch, cfg):
    """판자를 켜면 걸쇠 다음 판자 밑을 지나간다"""
    cfg["board"]["enabled"] = True
    arm = make_arm()
    visited = record_moves(arm, monkeypatch)
    arm.process_cup()
    assert visited == [
        "approach_cup", "grip_cup", "lift_cup",
        "hook_ready", "hook_engage", "hook_pull", "hook_clear",
        "board_start", "board_end",
        "pour_ready", "pour_tilt", "pour_ready",
        "paper_bin", "home",
    ]


def test_process_cup_skips_board_when_disabled(make_arm, monkeypatch, cfg):
    """12/4 회의: 판자를 끄면 걸쇠로 뚜껑을 연 뒤 바로 붓기로 간다 (config.yaml 기본값)"""
    assert load_config()["board"]["enabled"] is False
    cfg["board"]["enabled"] = False
    arm = make_arm()
    visited = record_moves(arm, monkeypatch)
    arm.process_cup()
    assert "board_start" not in visited and "board_end" not in visited
    assert visited[visited.index("hook_clear") + 1] == "pour_ready"


def test_arrives_at_taught_pose(make_arm):
    arm = make_arm()
    target = arm.bot.poses()["pour_tilt"]["angles"]
    arm.go("pour_tilt")
    now = arm.bot.angles()
    for sid in range(1, 6):                     # 그리퍼(6) 제외
        assert now[sid] == pytest.approx(target[sid], abs=1.0)


def test_safe_stop_goes_home_then_torque_off(make_arm, monkeypatch):
    arm = make_arm()
    arm.go("pour_tilt")
    visited = record_moves(arm, monkeypatch)
    arm.safe_stop()
    assert visited == ["home"]
    assert not any(arm.bot.driver.get_torque(s) for s in range(1, 7))


def test_safe_stop_turns_torque_off_even_if_home_fails(make_arm, monkeypatch):
    arm = make_arm()

    def boom(*_a, **_k):
        raise RuntimeError("이동 실패")

    monkeypatch.setattr(arm.bot, "go_pose", boom)
    arm.safe_stop()
    assert not any(arm.bot.driver.get_torque(s) for s in range(1, 7))


def test_fake_skips_untaught_poses(make_arm, cfg):
    arm = make_arm(teach_all=False)
    assert set(arm.missing_poses()) == set(cfg["poses"].values())
    arm.process_cup()                           # 자세가 없어도 가상 팔은 끝까지 돈다


def test_pick_opens_then_holds(make_arm, monkeypatch):
    arm = make_arm()
    sent = []
    monkeypatch.setattr(arm.bot, "gripper", lambda pct, *a, **k: sent.append(pct))
    arm.pick_cup()
    g = arm.cfg["gripper"]
    assert sent == [g["open"], g["hold"]]       # 누르기(squeeze) 없이 잡기만


def test_hook_moves_are_slow(make_arm, monkeypatch):
    """고리에 걸고 당기는 구간은 hook 속도로 움직인다"""
    arm = make_arm()
    arm.speed_hook = 123
    speeds = {}
    real = arm.bot.go_pose

    def spy(name, *a, speed=None, **k):
        speeds[name] = speed
        return real(name, *a, speed=speed, **k)

    monkeypatch.setattr(arm.bot, "go_pose", spy)
    arm.remove_lid()
    assert [speeds[n] for n in ("hook_engage", "hook_pull", "hook_clear")] == [123] * 3


def test_slow_option_never_speeds_up_hook():
    cfg = {"speed": {"normal": 200, "slow": 80, "test": 60, "hook": 50, "board": 40}}
    arm = CupArm(robot=None, config=cfg, slow=True)
    assert arm.speed_hook == 50                 # --slow 여도 hook 속도보다 빨라지지 않음
    assert arm.speed_board == 40                # 판자 통과도 마찬가지


def test_timeout_grows_with_distance(make_arm):
    """느린 속도로 멀리 가면 고정 10초보다 오래 기다린다 (2026-12-03: 도착 전에 다음 자세로 넘어감)"""
    arm = make_arm()
    now = arm.bot.angles()
    far = {s: (a + 90 if s == 1 else a) for s, a in now.items()}
    assert arm._move_timeout(far, 60) == pytest.approx(90 / 360 * 4095 / 60 * 1.5 + 2, abs=0.5)
    assert arm._move_timeout(now, 60) == arm.timeout              # 가까우면 최소값


def test_go_stops_when_not_arrived(make_arm, monkeypatch):
    """제시간에 도착하지 못하면 다음 자세로 가지 않고 그 자리에서 멈춘다"""
    arm = make_arm()
    stopped = []
    monkeypatch.setattr(arm.bot, "wait_until_settled", lambda **_: False)
    monkeypatch.setattr(arm.bot, "stop", lambda: stopped.append(True))
    with pytest.raises(cup_arm.RobotError, match="도착하지 못해"):
        arm.go("approach_cup")
    assert stopped


# ── 자세 사이 이동 (#120) ─────────────────────────────────────────────────
def test_sync_speeds_proportional(make_arm):
    """가장 많이 도는 관절이 speed, 나머지는 회전량에 비례. 아주 조금 도는 관절도 0(=최고 속도)이 되지 않는다"""
    arm = make_arm()
    now = arm.bot.positions()
    goals = {1: now[1] + 1000, 2: now[2] - 250, 3: now[3] + 1, 4: now[4]}
    sp = arm.bot._sync_speeds(goals, 200)
    assert sp[1] == 200 and sp[2] == 50
    assert sp[3] == soarm_robot.SYNC_MIN_SPEED and sp[4] == soarm_robot.SYNC_MIN_SPEED


def test_sync_move_arrives_together(make_arm):
    """sync 이동: 도중에 재 보면 관절마다 간 비율이 비슷하다 (예전 방식은 조금 도는 관절이 먼저 끝남)"""
    import time
    arm = make_arm()
    start = arm.bot.positions()
    goals = {1: start[1] + 800, 2: start[2] + 200, 3: start[3] - 400}
    arm.bot._move_positions(goals, 400, sync=True)
    time.sleep(1.0)                                   # 800틱 / 400틱·초 = 2초 중 절반쯤
    mid = arm.bot.positions()
    frac = [abs(mid[s] - start[s]) / abs(goals[s] - start[s]) for s in goals]
    assert 0.2 < min(frac) and max(frac) - min(frac) < 0.15
    assert arm.bot.wait_until_settled(timeout=5)


def test_go_uses_sync_from_config(make_arm, monkeypatch):
    arm = make_arm()
    assert load_config()["motion"]["sync_joints"] is True
    got = {}
    real = arm.bot.go_pose

    def spy(name, *a, **k):
        got[name] = k.get("sync")
        return real(name, *a, **k)

    monkeypatch.setattr(arm.bot, "go_pose", spy)
    arm.go("pour_tilt")
    assert got["pour_tilt"] is True
    arm.sync = False
    arm.go("pour_ready")
    assert got["pour_ready"] is False


def test_home_folds_arm_before_base(make_arm, monkeypatch):
    """대기 자세: 베이스는 그대로 두고 팔을 먼저 접은 뒤(1단계) 대기 자세로 (2단계)"""
    arm = make_arm()
    arm.go("paper_bin")
    base_before = arm.bot.angles()[1]
    home = arm.bot.poses()["home"]["angles"]
    assert abs(home[1] - base_before) >= arm.fold_min_base_deg
    calls = []
    real_move_all, real_go = arm.bot.move_all, arm.bot.go_pose
    monkeypatch.setattr(arm.bot, "move_all", lambda ang, *a, **k: (
        calls.append(("fold", set(ang), arm.bot.angles()[1])), real_move_all(ang, *a, **k)))
    monkeypatch.setattr(arm.bot, "go_pose", lambda n, *a, **k: (
        calls.append(("go", n, arm.bot.angles())), real_go(n, *a, **k)))
    arm.home()
    assert [c[0] for c in calls] == ["fold", "go"]
    assert 1 not in calls[0][1]                       # 1단계에서 베이스는 안 움직임
    folded = calls[1][2]                              # 2단계 직전: 베이스는 그대로, 팔은 대기 자세 값
    assert folded[1] == pytest.approx(base_before, abs=1.0)
    for sid in arm.fold_joints:
        assert folded[sid] == pytest.approx(home[sid], abs=1.0)
    now = arm.bot.angles()
    for sid in range(1, 6):
        assert now[sid] == pytest.approx(home[sid], abs=1.0)


def test_home_goes_at_once_when_base_close(make_arm, monkeypatch):
    arm = make_arm()
    arm.go("approach_cup")
    arm.fold_min_base_deg = 360                       # 베이스가 거의 안 도는 경우와 같게
    folded = []
    monkeypatch.setattr(arm.bot, "move_all", lambda *a, **k: folded.append(True))
    arm.home()
    assert not folded


def test_safe_stop_also_folds(make_arm, monkeypatch):
    arm = make_arm()
    arm.go("paper_bin")
    folded = []
    real = arm.bot.move_all
    monkeypatch.setattr(arm.bot, "move_all", lambda ang, *a, **k: (folded.append(set(ang)), real(ang, *a, **k)))
    arm.safe_stop()
    assert folded and 1 not in folded[0]


def test_lid_moves_keep_old_style(make_arm, monkeypatch):
    """뚜껑 열기(걸쇠) 자세는 예전 방식(관절마다 같은 속도)으로 간다 (#120, 12/8)"""
    arm = make_arm()
    assert set(load_config()["motion"]["no_sync_poses"]) == {"hook_ready", "hook_engage", "hook_pull", "hook_clear"}
    got = {}
    real = arm.bot.go_pose
    monkeypatch.setattr(arm.bot, "go_pose", lambda n, *a, **k: (got.__setitem__(n, k.get("sync")), real(n, *a, **k)))
    arm.remove_lid()
    assert got == {"hook_ready": False, "hook_engage": False, "hook_pull": False, "hook_clear": False}
