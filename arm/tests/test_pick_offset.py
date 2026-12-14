"""팔캠 위치 차이만큼 집기 자세 보정 — 티칭 보간 시험 (#111). 가상 팔 + 가짜 팔캠 응답

    cd arm && python -m pytest tests -q
"""
import pytest

import pick_offset
from pick_offset import PickOffset, PickOffsetError
from soarm import RobotError
from test_cup_arm import cfg, make_arm, poses_file, record_moves  # noqa: F401  (fixture 재사용)


def offset(dx, ok=True, stable=True, reason=None):
    return {"ok": ok, "dx_cm": dx, "dy_cm": 0.0, "stable": stable, "seq": 7, "confidence": 0.9,
            "reason": reason}


@pytest.fixture
def cam(monkeypatch, cfg):  # noqa: F811
    """pick_offset 을 켜고 팔캠 응답을 가짜로. cam.replies 에 넣은 순서대로 돌려준다 (마지막 것은 계속)"""
    class Cam:
        replies = [offset(0.0)]
        calls = 0

        def __call__(self, url):
            self.calls += 1
            r = self.replies[min(self.calls - 1, len(self.replies) - 1)]
            if isinstance(r, Exception):
                raise r
            return r

    c = Cam()
    monkeypatch.setattr(pick_offset, "http_get_json", c)
    cfg["pick_offset"].update(enabled=True, url="http://fake/offset", settle_sec=0, read_interval_sec=0)
    return c


def record_goals(arm, monkeypatch):
    """move_all 로 보낸 목표 각도 기록 (보간 자세는 go_pose 가 아니라 move_all 로 간다)"""
    goals = []
    real = arm.bot.move_all

    def spy(angles, *a, **k):
        goals.append(dict(angles))
        return real(angles, *a, **k)

    monkeypatch.setattr(arm.bot, "move_all", spy)
    return goals


def teach_sides(arm):
    """±2 cm 자세(config.yaml poses: 에 없음)를 기준 자세와 다른 각도로 저장해 둔다"""
    for i, name in enumerate(arm.pick_off.side_names()):
        arm.bot.move_all({"base": 20 + 3 * i, "elbow": -8 - i})
        arm.bot.wait_until_settled(timeout=2)
        arm.bot.save_pose(name)
    arm.bot.go_pose(arm.cfg["poses"]["home"], timeout=2)
    return arm


def saved(arm, name):
    return arm.bot.poses()[name]["angles"]


def test_off_by_default_goes_to_teaching_poses(make_arm, monkeypatch):  # noqa: F811
    arm = teach_sides(make_arm())
    assert not arm.pick_off.enabled
    visited = record_moves(arm, monkeypatch)
    arm.pick_cup()
    assert visited == ["approach_cup", "approach_grip", "grip_cup", "lift_cup"]


def test_plus_one_cm_goes_halfway_to_p2(make_arm, monkeypatch, cam):  # noqa: F811
    cam.replies = [offset(1.0)]
    arm = teach_sides(make_arm())
    visited = record_moves(arm, monkeypatch)
    goals = record_goals(arm, monkeypatch)
    arm.pick_cup()
    assert visited == ["approach_cup", "approach_grip"]           # 잡기·들기는 보간 각도로 (move_all)
    base, p2 = saved(arm, "grip_cup"), saved(arm, "grip_cup_p2")
    grip_goal = goals[0]                                          # grip, lift 순서
    for sid in (1, 3):
        assert grip_goal[sid] == pytest.approx((base[sid] + p2[sid]) / 2)
    assert 6 not in grip_goal                                     # 그리퍼는 grip() 이 따로
    assert arm.pick_dx is None                                    # 다음 컵은 다시 본다
    assert pick_offset._LAST["v"]["dx_cm"] == 1.0


def test_minus_two_cm_uses_m2_pose(make_arm, monkeypatch, cam):  # noqa: F811
    cam.replies = [offset(-2.0)]
    arm = teach_sides(make_arm())
    goals = record_goals(arm, monkeypatch)
    arm.pick_cup()
    m2 = saved(arm, "grip_cup_m2")
    assert goals[0][1] == pytest.approx(m2[1]) and goals[0][3] == pytest.approx(m2[3])


def test_tiny_offset_keeps_teaching_poses(make_arm, monkeypatch, cam):  # noqa: F811
    cam.replies = [offset(0.1)]
    arm = teach_sides(make_arm())
    visited = record_moves(arm, monkeypatch)
    arm.pick_cup()
    assert visited == ["approach_cup", "approach_grip", "grip_cup", "lift_cup"]


def test_waits_for_usable_result(make_arm, monkeypatch, cam):  # noqa: F811
    """서버 오류·불안정 결과는 다시 읽는다"""
    cam.replies = [OSError("down"), offset(1.0, stable=False), offset(0.5)]
    arm = teach_sides(make_arm())
    arm.pick_cup()
    assert cam.calls == 3
    assert pick_offset._LAST["v"]["dx_cm"] == 0.5


@pytest.mark.parametrize("reply, words", [
    (offset(None, ok=False, reason="컵 미감지"), "컵 미감지"),
    (offset(3.5, ok=False), "범위 초과"),
    (offset(2.4), "범위 초과"),                                   # 서버는 ok 여도 팔 쪽 한도(±2 cm)를 넘으면 안 집음
    (OSError("refused"), "응답 없음"),
])
def test_no_usable_result_stops_before_grabbing(make_arm, monkeypatch, cam, reply, words):  # noqa: F811
    cam.replies = [reply]
    arm = teach_sides(make_arm())
    visited = record_moves(arm, monkeypatch)
    with pytest.raises(RobotError, match=words):
        arm.pick_cup()
    assert visited == ["approach_cup", "approach_grip"]           # 컵을 감싸러 들어가지 않았다
    assert arm.pick_dx is None


def test_out_of_range_is_not_retried(make_arm, cam):  # noqa: F811
    cam.replies = [offset(3.0)]
    arm = teach_sides(make_arm())
    with pytest.raises(RobotError):
        arm.pick_cup()
    assert cam.calls == 1


def test_missing_side_pose_stops(make_arm, monkeypatch, cam, poses_file):  # noqa: F811
    import json
    cam.replies = [offset(1.5)]
    arm = teach_sides(make_arm())
    data = json.loads(poses_file.read_text(encoding="utf-8"))
    del data["grip_cup_p2"]
    poses_file.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RobotError, match="grip_cup_p2"):
        arm.pick_cup()


def test_panel_pick_step_also_locates(make_arm, monkeypatch, cam):  # noqa: F811
    """팔 시험 패널의 pick 단계(자세 목록을 화면에서 바꿀 수 있는 것)도 approach_grip 에서 컵 위치를 본다"""
    import arm_ui
    cam.replies = [offset(-1.0)]
    arm = teach_sides(make_arm())
    visited = record_moves(arm, monkeypatch)
    arm_ui._step_pick(arm)
    assert visited == ["approach_cup", "approach_grip"] and arm.pick_dx is None
    assert pick_offset._LAST["v"]["dx_cm"] == -1.0


def test_panel_pick_without_look_pose_stops(make_arm, monkeypatch, cam):  # noqa: F811
    """화면에서 pick 순서에서 approach_grip 을 빼면, 보정을 켠 채로는 집지 않는다"""
    import arm_ui
    monkeypatch.setitem(arm_ui.STEP_POSES, "pick", ["approach_cup", "grip_cup", "lift_cup"])
    arm = teach_sides(make_arm())
    visited = record_moves(arm, monkeypatch)
    with pytest.raises(RobotError, match="approach_grip"):
        arm_ui._step_pick(arm)
    assert visited == []


def test_side_poses_stay_out_of_config_poses(cfg):  # noqa: F811
    """±2 cm 자세는 config.yaml poses: 에 넣지 않는다 (#158 안 쓰는 자세 검사와 맞춤)"""
    names = PickOffset(cfg).side_names()
    assert names == ["grip_cup_p2", "lift_cup_p2", "grip_cup_m2", "lift_cup_m2"]
    assert not set(names) & set(cfg["poses"])
    assert PickOffset(cfg).look_pose in cfg["poses"]


def test_blend_and_side_pose():
    po = PickOffset({"pick_offset": {"step_cm": 2.0}})
    assert po.side_pose("grip_cup", 0.5) == "grip_cup_p2" and po.side_pose("grip_cup", -0.5) == "grip_cup_m2"
    assert po.blend({1: 10.0, 3: 0.0, 6: 50.0}, {1: 14.0, 3: -4.0, 6: 0.0}, -1.5) == {1: 13.0, 3: -3.0}
    with pytest.raises(PickOffsetError):
        po.blend({1: 0.0, 2: 0.0}, {1: 1.0}, 1.0)
