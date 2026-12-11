"""서보 원시값 ↔ URDF 관절 각도 변환과 손끝 위치·기울기 IK (역기구학).

처음에는 판자 밑 직선 통과(#60)의 경유점 계산용으로 만들었다. 판자는 12/4부터 쓰지 않아 12/11 경로 계산은 지웠고(#157),
컵 위치 보정(#111, arm/pick_offset.py)이 아래 변환·IK 함수를 가져다 쓰므로 이 부분만 남긴다.
파일 이름은 그 코드가 import 하고 있어 그대로 둔다.

각도 기준이 두 가지라 바꿔 가며 쓴다.
- 서보 원시값 0~4095 (Robot.positions(), poses.json)
- URDF 관절 각도 (soarm.kinematics 의 fk·IK). Robot.joint_radians() 와 같은 식으로 바꾼다
TODO: 실기 확인 필요 — 관절 부호·0점이 URDF 와 맞는지 아직 재지 않았다.
"""
from __future__ import annotations

import math

import numpy as np

from soarm.driver_sdk import JOINT_LIMITS, POS_CENTER, position_from_fraction, window_fraction
from soarm.kinematics import LIMITS_DEG, fk, frames

ARM_JOINTS = (1, 2, 3, 4, 5)       # 서보 id. 그리퍼(6)는 건드리지 않는다
MAX_JOINT_STEP_DEG = 15.0           # IK 한 번에 관절이 이보다 많이 돌면 이상한 해로 튄 것 (pick_offset 이 쓴다)


# ── 각도 변환 ────────────────────────────────────────────────────────────
def servo_to_urdf_deg(positions: dict) -> np.ndarray:
    """서보 원시값 {id: 0~4095} → URDF 관절 각도 5개 (도). Robot.joint_radians() 와 같은 식"""
    out = []
    for sid in ARM_JOINTS:
        pos, lim = positions[sid], JOINT_LIMITS.get(sid) or {}
        t = window_fraction(pos, lim)
        if t is not None and "rad_min" in lim and "rad_max" in lim:
            rad = lim["rad_min"] + t * (lim["rad_max"] - lim["rad_min"])
        else:
            rad = (pos - POS_CENTER) / 4095 * 2 * math.pi
        out.append(-rad if lim.get("invert") else rad)
    return np.degrees(out)


def urdf_deg_to_servo(q_deg) -> dict[int, int]:
    """servo_to_urdf_deg 의 반대. URDF 관절 각도 5개 (도) → 서보 원시값 {id: 0~4095}"""
    out = {}
    for sid, deg in zip(ARM_JOINTS, q_deg):
        lim = JOINT_LIMITS.get(sid) or {}
        rad = math.radians(deg)
        if lim.get("invert"):
            rad = -rad
        if "rad_min" in lim and "rad_max" in lim and "min" in lim and "max" in lim:
            t = (rad - lim["rad_min"]) / (lim["rad_max"] - lim["rad_min"])
            out[sid] = position_from_fraction(t, lim)
        else:
            out[sid] = int(round(POS_CENTER + rad / (2 * math.pi) * 4095)) % 4096
    return out


# ── 기구학 ───────────────────────────────────────────────────────────────
def tool_pitch(q_deg) -> float:
    """손끝 방향(그리퍼가 향하는 축)의 위아래 성분. 이 값이 같으면 컵 기울기가 같다"""
    return float(frames(q_deg)[-1][1][2, 2])


def _solve(target, pitch, q0, iters=200, tol=1e-4, w_pitch=0.05, damping=0.01):
    """손끝 위치(3) + 기울기(1) 를 관절 4개(회전·어깨·팔꿈치·손목 굽힘)로 맞춘다. 손목 회전은 그대로.
    w_pitch: 기울기 오차를 위치 오차(m)와 비슷한 크기로 맞추는 가중치. 못 풀면 None"""
    q = np.asarray(q0, float).copy()
    use = [0, 1, 2, 3]
    h = 1e-6

    def err(qq):
        return np.append(target - fk(qq), w_pitch * (pitch - tool_pitch(qq)))

    for _ in range(iters):
        e = err(q)
        if np.linalg.norm(e[:3]) < tol and abs(e[3]) < tol:
            return q
        J = np.zeros((4, 4))
        for col, i in enumerate(use):
            dq = q.copy()
            dq[i] += np.degrees(h)
            J[:, col] = (e - err(dq)) / h          # e 가 줄어드는 방향
        step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(4), e)
        q[use] += np.degrees(step)
        q = np.clip(q, LIMITS_DEG[:, 0], LIMITS_DEG[:, 1])
    e = err(q)
    return q if np.linalg.norm(e[:3]) < 1e-3 and abs(e[3]) < 1e-3 else None
