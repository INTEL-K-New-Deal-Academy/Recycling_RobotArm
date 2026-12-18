"""IK 도우미(board_pass) 시험 — 각도 변환과 손끝 위치·기울기 IK. 컵 위치 보정(#111)이 이 함수들을 쓴다.

(판자 밑 직선 통과 #60 의 경로·동작 시험은 판자를 지우면서 뺐다, #157)

    cd arm && python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ARM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARM_DIR))

from board_pass import _solve, servo_to_urdf_deg, tool_pitch, urdf_deg_to_servo  # noqa: E402
from soarm.kinematics import fk  # noqa: E402

# 팔을 앞으로 뻗어 컵을 세워 든 듯한 자세 (URDF 각도, 도)
Q_FRONT = np.array([0.0, -20.0, 30.0, 60.0, 0.0])


def servo(q):
    return urdf_deg_to_servo(q)


def test_angle_conversion_round_trip():
    back = servo_to_urdf_deg(servo(Q_FRONT))
    assert back == pytest.approx(Q_FRONT, abs=0.2)      # 서보 1틱 ≈ 0.09°


def test_solve_moves_tip_keeping_tilt():
    """손끝을 옆으로 2cm 옮기는 해를 찾고, 컵 기울기는 그대로다"""
    p0, pitch0 = fk(Q_FRONT), tool_pitch(Q_FRONT)
    target = p0 + np.array([0.0, 0.02, 0.0])
    q = _solve(target, pitch0, Q_FRONT)
    assert q is not None
    assert fk(q) == pytest.approx(target, abs=0.001)
    assert tool_pitch(q) == pytest.approx(pitch0, abs=0.01)


def test_solve_unreachable_returns_none():
    far = fk(Q_FRONT) + np.array([2.0, 0.0, 0.0])      # 팔 길이를 한참 넘는 곳
    assert _solve(far, tool_pitch(Q_FRONT), Q_FRONT) is None
