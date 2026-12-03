"""판자 밑 직선 통과 시험 (#60) — 경로 계산(board_pass)과 CupArm.pass_board 를 가상 팔로 확인한다.

    cd arm && python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ARM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARM_DIR))

from board_pass import (  # noqa: E402
    PathError, servo_to_urdf_deg, straight_waypoints, tool_pitch, urdf_deg_to_servo,
)
from soarm.kinematics import fk  # noqa: E402
from soarm.robot import pos_to_deg  # noqa: E402

from test_cup_arm import cfg, make_arm, poses_file  # noqa: E402,F401  (fixture 재사용)

# 팔을 앞으로 뻗어 컵을 세워 든 듯한 자세 (URDF 각도, 도)
# 어깨는 안전 한계(soarm.robot.SAFE_MAX_DEG, 패널 -22.8° ≈ URDF -21°)보다 접힌 쪽
Q_FRONT = np.array([0.0, -30.0, 40.0, 60.0, 0.0])


def servo(q):
    return urdf_deg_to_servo(q)


def test_angle_conversion_round_trip():
    back = servo_to_urdf_deg(servo(Q_FRONT))
    assert back == pytest.approx(Q_FRONT, abs=0.2)      # 서보 1틱 ≈ 0.09°


def test_path_keeps_height_and_tilt():
    """옆으로 지나가는 동안 손끝 높이와 컵 기울기가 시작 자세와 같다"""
    end_q = Q_FRONT.copy()
    end_q[0] = 25                                       # 어깨를 돌려 옆으로
    start, end = servo(Q_FRONT), servo(end_q)
    path = straight_waypoints(start, end, step_m=0.01)

    p0, p1 = fk(servo_to_urdf_deg(start)), fk(servo_to_urdf_deg(end))
    pitch0 = tool_pitch(servo_to_urdf_deg(start))
    assert len(path) >= 5
    assert path[-1] == {sid: end[sid] for sid in range(1, 6)}
    for wp in path:
        q = servo_to_urdf_deg(wp)
        p = fk(q)
        off_line = np.linalg.norm(np.cross(p - p0, p1 - p0)) / np.linalg.norm(p1 - p0)
        assert off_line < 0.002                         # 직선에서 2mm 안
        assert p[2] == pytest.approx(p0[2], abs=0.002)  # 높이 출렁임 2mm 안
        assert tool_pitch(q) == pytest.approx(pitch0, abs=0.01)


def test_path_past_shoulder_limit_raises():
    """어깨를 안전 한계보다 테이블 쪽으로 내리는 경로는 움직이기 전에 PathError"""
    low = np.array([0.0, -20.0, 30.0, 60.0, 0.0])      # 패널 각도로 약 -21.5°
    end = low.copy()
    end[0] = 25
    with pytest.raises(PathError, match="안전 한계"):
        straight_waypoints(servo(low), servo(end), step_m=0.01)


def test_unreachable_path_raises_before_moving():
    far = servo(Q_FRONT)
    q = Q_FRONT.copy()
    q[1], q[2] = 90, -90                                # 전혀 다른 곳: 직선 위가 팔 길이를 넘는다
    with pytest.raises(PathError):
        straight_waypoints(far, servo(q), step_m=0.01)


def test_pass_board_goes_straight_and_slow(make_arm, monkeypatch):
    """board_start 로 간 뒤 경유점마다 board 속도로 움직이고, 마지막은 board_end 자세"""
    arm = make_arm()
    for name, q0 in (("board_start", 0), ("board_end", 25)):
        q = Q_FRONT.copy()
        q[0] = q0
        arm.bot.move_all({sid: pos_to_deg(p) for sid, p in servo(q).items()})
        arm.bot.wait_until_settled(timeout=2)
        arm.bot.save_pose(name)
    arm.speed_board = 77
    moves, poses = [], []
    real_move_all, real_go = arm.bot.move_all, arm.bot.go_pose
    monkeypatch.setattr(arm.bot, "move_all", lambda a, speed=None: (moves.append(speed), real_move_all(a, speed=speed)))
    monkeypatch.setattr(arm.bot, "go_pose", lambda n, *a, **k: (poses.append((n, k.get("speed"))), real_go(n, *a, **k)))

    arm.pass_board()
    assert poses[0][0] == "board_start"
    assert poses[-1] == ("board_end", 77)
    assert len(moves) >= 4 and set(moves) == {77}
