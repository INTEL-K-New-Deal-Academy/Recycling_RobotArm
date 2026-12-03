"""어깨 안전 한계 시험 — 음료 컵을 든 채 어깨가 -22.8° 보다 + 쪽(테이블 쪽)으로 가지 않는다

    cd arm && python -m pytest tests -q
"""
import pytest

from soarm import Robot, RobotError
from soarm.fake import FOLDED, GOAL, FakeBus, FakeSerial
from soarm.robot import SAFE_MAX_DEG, clamp_safe, deg_to_pos, safe_violations
from test_cup_arm import poses_file  # noqa: F401  (fixture 재사용)

CAP = deg_to_pos(SAFE_MAX_DEG[2])          # 어깨 한계 원시값


def make_bot(present=None):
    FakeSerial.bus = FakeBus(present={**FOLDED, **(present or {})})
    bot = Robot("fake")
    bot.torque(True)
    return bot


def test_clamp_safe():
    assert clamp_safe(2, CAP + 300) == CAP
    assert clamp_safe(2, CAP - 300) == CAP - 300      # 접힌 쪽(-)은 그대로
    assert clamp_safe(3, 4000) == 4000                 # 한계 없는 관절은 그대로


def test_moves_stop_at_shoulder_limit():
    bot = make_bot()
    bot.move("shoulder", 30)                           # 테이블 쪽으로 크게
    assert bot._goals[2] == CAP
    bot.move_all({"shoulder": 0, "elbow": 10})
    assert bot._goals[2] == CAP
    bot.move_raw(2, CAP + 50)                          # 패널 ± 버튼이 쓰는 길
    assert bot._goals[2] == CAP
    bot.move("shoulder", -60)                          # 한계 안쪽은 그대로
    assert bot._goals[2] == deg_to_pos(-60)


def test_torque_on_does_not_jump():
    """한계를 넘은 채 토크를 켜도 그 자리를 지킨다 (갑자기 튀지 않음)"""
    bot = make_bot({2: CAP + 200})
    assert FakeSerial.bus.servos[2].get16(GOAL) == CAP + 200


def test_save_pose_refuses_past_limit(poses_file):  # noqa: F811
    bot = make_bot({2: CAP + 200})
    assert list(safe_violations(bot.positions())) == ["Shoulder"]
    with pytest.raises(RobotError):
        bot.save_pose("too_low")
    assert not poses_file.exists()
