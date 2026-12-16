"""컵 도착 위치 보정 — IK 손끝 이동 방식 (#167, #111) — 컵이 티칭 위치에서 벗어나 서도 집기 자세를 그만큼 옮겨 잡는다.

12/11 C 결정. 티칭 보간 방식(pick_offset.py, PR #162)과 둘 중 하나만 켠다 (config.yaml pick_offset / pick_offset_ik):
    approach_grip 에 도착한 직후 팔캠(승준 님 vision/cam_panel.py `GET /offset`, #110)을 읽고,
    컵이 기준 사진(`POST /pickup-ref`, 같은 자세에서 저장)과 같은 자리에 보이도록 손끝을 IK 로 옮긴다.
    손끝 높이·컵 기울기·손목 회전은 그대로 두고 수평(베이스 기준 X·Y)으로만 옮긴다 (board_pass._solve).
    옮긴 만큼 grip_cup·lift_cup 도 같이 옮긴다. 그리퍼를 열면(다음 컵) 이동량을 지운다.

    approach_cup → approach_grip ─(팔캠 읽기 → 손끝 이동 → 다시 읽기, 몇 번)→ grip_cup(+이동) → lift_cup(+이동)

팔캠이 손목에 붙어 있어서, 손끝을 옮기면 화면 속 컵도 따라 움직인다. 그래서 "1 cm 옮기면 화면 속 컵이 얼마나
움직이는지"(2×2 행렬 J)를 한 번 재 두고(「축 맞추기」), 매번 읽은 차이가 0 이 되도록 J 의 역행렬로 이동량을 정한다.
팔캠 cm 축과 팔 베이스 축의 방향·부호·축척을 따로 맞출 필요가 없다. 한 번에 다 옮기지 않고(gain < 1)
다시 읽어 맞추므로 J 가 조금 틀려도 수렴한다.

    o_new ≈ o + J·s   (o: 팔캠 차이 cm, s: 손끝 이동 cm)  →  s = -gain · J⁻¹ · o

설정값은 config.yaml pick_offset_ik, 잰 J·켜짐 여부·팔캠 주소는 data/pick_offset.json (Git 에 안 올림).
TODO: 실기 확인 필요 — URDF 관절 부호·0점(board_pass 와 같음), approach_grip 에서 팔캠이 컵을 등록 컵으로 보는지.
"""
from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from board_pass import MAX_JOINT_STEP_DEG, _solve, servo_to_urdf_deg, tool_pitch, urdf_deg_to_servo
from soarm import RobotError
from soarm.kinematics import fk
from soarm.robot import deg_to_pos, pos_to_deg

log = logging.getLogger("arm")

HERE = Path(__file__).resolve().parent
ARM_JOINTS = (1, 2, 3, 4, 5)

_SHARED: dict = {}
_LOCK = threading.Lock()


def _http_json(url: str, body: Optional[dict] = None, timeout: float = 1.5) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:      # 팔캠 패널이 거절한 이유(본문 error·msg)를 그대로 보여 준다
        try:
            d = json.loads(e.read() or b"{}")
            why = d.get("error") or d.get("msg") or d.get("reason") or ""
        except (ValueError, OSError):
            why = ""
        raise RobotError(f"팔캠이 거절했습니다 (HTTP {e.code}): {why or e.reason}") from None


def shift_pose(target: dict, shift_m, max_jump_deg: float = MAX_JOINT_STEP_DEG) -> dict:
    """티칭한 자세(관절 각도 {id: 도})의 손끝을 베이스 기준 수평으로 shift_m=(x, y) 미터 옮긴 자세.
    손끝 높이·기울기·손목 회전·그리퍼는 그대로. 닿지 않거나 관절이 크게 튀면 RobotError"""
    sx, sy = float(shift_m[0]), float(shift_m[1])
    if abs(sx) < 5e-4 and abs(sy) < 5e-4:          # 0.5 mm 미만은 티칭값 그대로 (각도 변환 반올림으로 흔들리지 않게)
        return dict(target)
    q0 = servo_to_urdf_deg({sid: deg_to_pos(target[sid]) for sid in ARM_JOINTS})
    goal = fk(q0) + np.array([sx, sy, 0.0])
    q = _solve(goal, tool_pitch(q0), q0)
    if q is None:
        raise RobotError(f"손끝을 ({sx * 100:+.1f}, {sy * 100:+.1f}) cm 옮긴 자리에 팔이 닿지 않습니다")
    jump = float(np.max(np.abs(q[:4] - q0[:4])))
    if jump > max_jump_deg:
        raise RobotError(f"손끝을 ({sx * 100:+.1f}, {sy * 100:+.1f}) cm 옮기려면 관절이 {jump:.0f}° 돌아야 해서 멈췄습니다")
    q[4] = q0[4]
    servo = urdf_deg_to_servo(q)
    out = dict(target)
    for sid in ARM_JOINTS:
        out[sid] = pos_to_deg(servo[sid])
    return out


class PickOffsetIK:
    """팔캠 차이 → 손끝 이동. 팔 시험 패널이 실행마다 CupArm 을 새로 만들어도 J·이동량이 남도록 shared() 로 하나만"""

    def __init__(self, section: Optional[dict] = None):
        s = section or {}
        self.default_enabled = bool(s.get("enabled", False))
        self.default_url = str(s.get("url", "")).rstrip("/")
        self.look_pose = str(s.get("look_pose", "approach_grip"))
        self.apply_poses = [str(p) for p in (s.get("apply_poses") or ["grip_cup", "lift_cup"])]
        self.tol_cm = float(s.get("tol_cm", 0.3))
        self.fail_cm = float(s.get("fail_cm", 1.0))
        self.gain = float(s.get("gain", 0.8))
        self.max_iters = int(s.get("max_iters", 4))
        self.max_shift_cm = float(s.get("max_shift_cm", 3.0))
        self.settle_sec = float(s.get("settle_sec", 0.3))
        self.read_timeout_sec = float(s.get("read_timeout_sec", 3.0))
        self.calib_step_cm = float(s.get("calib_step_cm", 1.0))
        self.min_gain_cm = float(s.get("min_calib_gain", 0.2))
        f = Path(s.get("state_file", "data/pick_offset.json"))
        self.state_path = f if f.is_absolute() else HERE / f
        self.enabled = self.default_enabled
        self.url = self.default_url
        self.J: Optional[np.ndarray] = None
        self.J_time: Optional[str] = None
        self.shift_cm = np.zeros(2)                 # 지금 잡으러 가는 컵의 손끝 이동량 (베이스 X·Y, cm)
        self.last: Optional[dict] = None            # 마지막 보정 결과 (화면용)
        self.reader: Callable[[], dict] = self._read_http    # 시험에서 가짜 팔캠으로 바꿔 끼운다
        self._force: Optional[bool] = None          # 패널 시험 동작 중에만 켜짐 여부를 잠깐 바꾼다
        self._load()

    @classmethod
    def shared(cls, config: dict) -> "PickOffsetIK":
        section = config.get("pick_offset_ik") or {}
        key = repr(sorted(section.items()))
        with _LOCK:
            if key not in _SHARED:
                _SHARED.clear()
                _SHARED[key] = cls(section)
            return _SHARED[key]

    # ── 저장 ─────────────────────────────────────────────────────────────
    def _load(self) -> None:
        try:
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        self.enabled = bool(d.get("enabled", self.enabled))
        self.url = str(d.get("url") or self.url).rstrip("/")
        J = d.get("J")
        if isinstance(J, list) and np.shape(J) == (2, 2):
            self.J = np.asarray(J, float)
            self.J_time = d.get("J_time")

    def _save(self) -> None:
        d = {"enabled": self.enabled, "url": self.url,
             "J": None if self.J is None else np.round(self.J, 4).tolist(), "J_time": self.J_time}
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def set(self, enabled: Optional[bool] = None, url: Optional[str] = None) -> str:
        if url is not None:
            url = str(url).strip().rstrip("/")
            if url and not url.startswith("http"):
                raise ValueError("팔캠 주소는 http:// 로 시작해야 합니다 (예: http://192.168.0.61:8766)")
            self.url = url
        if enabled is not None:
            self.enabled = bool(enabled)
        self._save()
        return f"컵 위치 보정 {'켬' if self.enabled else '끔'} (팔캠 {self.url or '주소 없음'})"

    # ── 팔캠 ─────────────────────────────────────────────────────────────
    def _read_http(self) -> dict:
        if not self.url:
            raise RobotError("팔캠 주소가 없습니다 (팔 시험 패널 「컵 위치 보정 (IK)」에서 넣으세요)")
        return _http_json(self.url + "/offset")

    def save_ref(self) -> dict:
        """팔캠 패널에 지금 화면의 컵 자리를 기준점으로 저장 (POST /pickup-ref)"""
        if not self.url:
            raise RobotError("팔캠 주소가 없습니다")
        return _http_json(self.url + "/pickup-ref", {})

    def read(self, after: float) -> np.ndarray:
        """after(시각) 이후에 찍힌 팔캠 결과의 (dx_cm, dy_cm). read_timeout_sec 안에 못 받으면 RobotError"""
        deadline = time.time() + self.read_timeout_sec
        reason = "응답 없음"
        while True:
            try:
                d = self.reader()
                age = d.get("age_sec")
                fresh = age is None or float(age) <= max(0.0, time.time() - after)
                if not d.get("ok"):
                    reason = d.get("reason") or "팔캠이 컵을 확정하지 못함"
                elif d.get("dx_cm") is None or d.get("dy_cm") is None:
                    reason = "위치 차이 값 없음"
                elif not fresh:
                    reason = "팔이 멈춘 뒤 찍은 화면을 기다리는 중"
                else:
                    return np.array([float(d["dx_cm"]), float(d["dy_cm"])])
            except RobotError:
                raise
            except Exception as e:      # noqa: BLE001  연결 끊김 등 — 시간 안에서 다시
                reason = f"팔캠 연결 실패: {e}"
            if time.time() >= deadline:
                raise RobotError(f"팔캠으로 컵 위치를 읽지 못해 멈췄습니다: {reason}")
            time.sleep(0.1)

    # ── 실행 중 ──────────────────────────────────────────────────────────
    def clear(self) -> None:
        """그리퍼를 열었을 때 (다음 컵을 잡으러 가거나 컵을 놓음)"""
        self.shift_cm = np.zeros(2)

    def target_for(self, key: str, target: dict) -> Optional[dict]:
        """key 자세에 지금 이동량을 더한 자세. 옮길 자세가 아니거나 이동량이 없으면 None"""
        if key not in self.apply_poses or not np.any(np.abs(self.shift_cm) >= 0.05) or not target:
            return None
        return shift_pose(target, self.shift_cm / 100)

    def wants(self, key: str) -> bool:
        on = self.enabled if self._force is None else self._force
        return on and key == self.look_pose

    @contextmanager
    def override(self, on: bool):
        """이 안에서는 켜짐 여부를 on 으로 (기준 사진·축 맞추기는 끄고, 보정 시험은 켜고 간다)"""
        self._force = on
        try:
            yield
        finally:
            self._force = None

    def correct(self, arm, name: str, target: dict, speed: int) -> dict:
        """look_pose(approach_grip) 에 티칭값 그대로 도착한 직후: 팔캠 차이가 tol_cm 안으로 들어올 때까지 손끝을 옮긴다"""
        if self.J is None:
            raise RobotError("컵 위치 보정: 「축 맞추기」를 먼저 하세요 (팔 시험 패널 「컵 위치 보정 (IK)」)")
        Jinv = np.linalg.inv(self.J)
        self.clear()
        shift = np.zeros(2)
        history = []
        settled = time.time()
        o = np.zeros(2)
        for i in range(self.max_iters + 1):
            time.sleep(self.settle_sec)
            o = self.read(after=settled + self.settle_sec)
            history.append({"dx_cm": round(float(o[0]), 2), "dy_cm": round(float(o[1]), 2),
                            "shift_cm": np.round(shift, 2).tolist()})
            log.info("  └ 컵 위치 %d: 팔캠 차이 (%+.2f, %+.2f) cm, 손끝 이동 (%+.2f, %+.2f) cm",
                     i, o[0], o[1], shift[0], shift[1])
            if np.linalg.norm(o) <= self.tol_cm or i == self.max_iters:
                break
            new = shift - self.gain * (Jinv @ o)
            n = float(np.linalg.norm(new))
            if n > self.max_shift_cm:
                raise RobotError(f"컵 위치 보정: 손끝을 {n:.1f} cm 옮겨야 해서 멈췄습니다 (한도 {self.max_shift_cm:.1f} cm). "
                                 "컵 위치를 확인하세요")
            goal = shift_pose(target, new / 100)
            arm._go_goal(f"{name} (위치 보정)", goal, speed)
            shift = new
            settled = time.time()
        err = float(np.linalg.norm(o))
        self.shift_cm = shift
        self.last = {"time": time.strftime("%H:%M:%S"), "shift_cm": np.round(shift, 2).tolist(),
                     "err_cm": round(err, 2), "iters": len(history) - 1, "history": history}
        if err > self.fail_cm:
            raise RobotError(f"컵 위치 보정: {len(history) - 1}번 옮겨도 {err:.1f} cm 남아 멈췄습니다 (허용 {self.fail_cm:.1f} cm)")
        log.info("컵 위치 보정: 손끝 (%+.2f, %+.2f) cm 이동, 남은 차이 %.2f cm", shift[0], shift[1], err)
        return self.last

    def calibrate(self, arm, name: str, target: dict, speed: int) -> np.ndarray:
        """look_pose 에서 손끝을 베이스 X·Y 로 calib_step_cm 씩 옮겨 보고 팔캠 차이가 얼마나 바뀌는지 잰다 (J).
        컵은 벨트 위에 가만히 둔다 (기준 자리 근처). 끝나면 티칭 자세로 돌아온다"""
        step = self.calib_step_cm
        self.clear()
        settled = time.time()
        time.sleep(self.settle_sec)
        o0 = self.read(after=settled + self.settle_sec)
        cols = []
        for axis in (0, 1):
            s = np.zeros(2)
            s[axis] = step
            arm._go_goal(f"{name} (축 맞추기 {'XY'[axis]}+{step:g}cm)", shift_pose(target, s / 100), speed)
            settled = time.time()
            time.sleep(self.settle_sec)
            o = self.read(after=settled + self.settle_sec)
            cols.append((o - o0) / step)
            log.info("  └ 축 맞추기 %s+%g cm: 팔캠 차이 (%+.2f, %+.2f) → (%+.2f, %+.2f)",
                     "XY"[axis], step, o0[0], o0[1], o[0], o[1])
            arm._go_goal(f"{name} (축 맞추기 복귀)", target, speed)
        J = np.column_stack(cols)
        gains = np.linalg.norm(J, axis=0)
        if np.any(gains < self.min_gain_cm):
            raise RobotError(f"축 맞추기 실패: 손끝을 옮겨도 팔캠 차이가 거의 안 바뀝니다 ({np.round(gains, 2).tolist()} cm/cm). "
                             "팔캠이 컵을 보고 있는지 확인하세요")
        det = float(np.linalg.det(J))
        if abs(det) < self.min_gain_cm ** 2:
            raise RobotError(f"축 맞추기 실패: X·Y 로 옮긴 결과가 거의 같은 방향입니다 (det {det:.3f})")
        self.J = J
        self.J_time = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save()
        log.info("축 맞추기 끝: J = %s", np.round(J, 3).tolist())
        return J

    def state(self) -> dict:
        return {"enabled": self.enabled, "url": self.url, "look_pose": self.look_pose,
                "apply_poses": self.apply_poses, "tol_cm": self.tol_cm,
                "J": None if self.J is None else np.round(self.J, 3).tolist(), "J_time": self.J_time,
                "shift_cm": np.round(self.shift_cm, 2).tolist(), "last": self.last}
