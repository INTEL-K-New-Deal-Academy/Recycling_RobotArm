"""판자 밑 직선 통과 경로 (#60).

시작·끝 자세만 티칭해서 가면 관절이 따로따로 움직여 중간에 컵 높이가 출렁인다.
그래서 두 자세 사이를 짧은 간격의 경유점으로 나누고, 각 경유점을 IK(역기구학)로 풀어
**손끝이 직선 위에 있고 컵 기울기(손끝 방향의 위아래 각도)가 시작 자세와 같도록** 한다.

    from board_pass import straight_waypoints
    path = straight_waypoints(start_positions, end_positions, step_m=0.01)
    # → [{1: 2010, 2: 1500, ...}, ...]  서보 원시값. 마지막은 끝 자세

각도 기준이 두 가지라 바꿔 가며 쓴다.
- 서보 원시값 0~4095 (Robot.positions(), poses.json)
- URDF 관절 각도 (soarm.kinematics 의 fk·IK). Robot.joint_radians() 와 같은 식으로 바꾼다
TODO: 실기 확인 필요 — 관절 부호·0점이 URDF 와 맞는지 아직 재지 않았다. 처음엔 --slow 로, 손을 팔 옆에 두고 시험한다.
"""
from __future__ import annotations

import math

import numpy as np

from soarm.driver_sdk import JOINT_LIMITS, POS_CENTER, position_from_fraction, window_fraction
from soarm.kinematics import LIMITS_DEG, fk, frames
from soarm.robot import safe_violations

ARM_JOINTS = (1, 2, 3, 4, 5)       # 서보 id. 그리퍼(6)는 경로에서 건드리지 않는다
MAX_JOINT_STEP_DEG = 15.0           # 경유점 사이에 관절이 이보다 많이 돌면 IK 가 이상한 해로 튄 것


class PathError(RuntimeError):
    """직선 경로를 만들 수 없음 (닿지 않거나, 관절이 크게 튐). 팔은 움직이지 않은 상태"""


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


def straight_waypoints(start: dict, end: dict, step_m: float = 0.01) -> list[dict[int, int]]:
    """시작 자세 → 끝 자세를 손끝 직선 + 일정한 기울기로 잇는 경유점 (서보 원시값 목록, 마지막 = 끝 자세).

    start, end: 서보 원시값 {id: 0~4095} (poses.json 의 자세)
    못 만들면 PathError — 팔을 움직이기 전에 경로 전체를 먼저 계산한다.
    """
    q_start, q_end = servo_to_urdf_deg(start), servo_to_urdf_deg(end)
    p0, p1 = fk(q_start), fk(q_end)
    pitch = tool_pitch(q_start)
    n = max(1, math.ceil(np.linalg.norm(p1 - p0) / step_m))

    path, q = [], q_start
    for i in range(1, n + 1):
        target = p0 + (p1 - p0) * i / n
        q_next = _solve(target, pitch, q)
        if q_next is None:
            raise PathError(f"경유점 {i}/{n} ({np.round(target, 3)} m) 에 손끝이 닿지 않습니다")
        jump = float(np.max(np.abs(q_next - q)))
        if jump > MAX_JOINT_STEP_DEG:
            raise PathError(f"경유점 {i}/{n} 에서 관절이 {jump:.0f}° 튑니다 (IK 해가 바뀜)")
        q_next[4] = q_start[4]                      # 손목 회전은 시작 자세 그대로
        wp = urdf_deg_to_servo(q_next)
        bad = safe_violations(wp)
        if bad:                                     # 잘려서 직선이 깨지느니 움직이기 전에 멈춘다
            raise PathError(f"경유점 {i}/{n} 이 안전 한계를 넘습니다: {bad}")
        path.append(wp)
        q = q_next
    path[-1] = {sid: end[sid] for sid in ARM_JOINTS}   # 끝은 티칭한 자세 그대로
    return path
