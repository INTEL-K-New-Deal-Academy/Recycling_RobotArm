"""컵 도착 위치 보정 — IK 손끝 이동 방식 (#167, #111) — 컵이 티칭 위치에서 벗어나 서도 집기 자세를 그만큼 옮겨 잡는다.

12/11 C 결정. 티칭 보간 방식(pick_offset.py, PR #162)과 둘 중 하나만 켠다 (config.yaml pick_offset / pick_offset_ik):
    approach_grip 에 도착한 직후 팔캠(승준 님 vision/cam_panel.py `GET /offset`, #110)을 읽고,
    컵이 기준 사진(`POST /pickup-ref`, 같은 자세에서 저장)과 같은 자리에 보이도록 손끝을 IK 로 옮긴다.
    손끝 높이·컵 기울기·손목 회전은 그대로 두고 수평으로만 옮긴다 (board_pass._solve).
    옮긴 만큼 grip_cup·lift_cup 도 같이 옮긴다. 그리퍼를 열면(다음 컵) 이동량을 지운다.

    approach_cup → approach_grip ─(미리 당기기 → 팔캠 읽기 → 손끝 이동 → 다시 읽기)→ grip_cup(+이동) → lift_cup(+이동)

벨트 한 방향만 맞춘다 (12/16 실기). approach_grip 에서는 팔캠이 컵에 아주 가까워서
    - 화면 세로·깊이 방향은 읽을 수 없고 (컵이 화면 위아래를 꽉 채움), 1 cm 만 다가가도 컵을 못 알아본다.
    - 벨트 방향은 화면 좌우와 같고, 컵은 진행 반대쪽으로만 0~2 cm 어긋난다 (진행 방향으로는 안 밀림).
그래서 팔캠 화면 좌우 차이(dx_cm) 하나만 쓴다.
    「축 맞추기」: 손끝을 베이스 X·Y 로 ±calib_step_cm(작게) 옮겨 보고, 화면 좌우가 얼마나 바뀌는지 g = (gx, gy) 를 잰다.
        g 방향(u = g/|g|)이 화면 좌우가 가장 많이 바뀌는 방향 = 벨트 방향, |g| 가 손끝 1 cm 당 화면 차이.
        깊이 쪽으로는 거의 안 움직이니 컵을 놓치지 않는다.
    보정: 손끝을 u 방향으로 t cm 옮기면 화면 차이 o ≈ o0 + |g|·t  →  t ← t − gain · o / |g|
    미리 당기기(pre_shift_cam_cm): 도착하자마자 화면 차이가 −pre_shift_cam_cm 만큼 바뀌도록 먼저 옮긴 뒤 본다.
        컵이 늘 한쪽(화면 +쪽)으로만 어긋나니, 0~−2 cm 가 화면에서는 가운데 근처(±)로 들어와 화면 끝에 걸리지 않는다.
    팔캠 패널은 화면 차이가 ±3 cm 를 넘으면 ok=false(허용 범위 초과)로 주지만 dx 는 같이 준다. 그 값으로 옮겨 다시 본다.

설정값은 config.yaml pick_offset_ik, 잰 g·켜짐 여부·팔캠 주소는 data/pick_offset.json (Git 에 안 올림).
TODO: 실기 확인 필요 — pre_shift_cam_cm 부호(컵이 어긋나면 화면 + 쪽으로 가는지), 판별 구역이 당긴 화면에서도 컵을 덮는지.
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
    """팔캠 차이 → 손끝 이동. 팔 시험 패널이 실행마다 CupArm 을 새로 만들어도 g·이동량이 남도록 shared() 로 하나만"""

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
        self.calib_step_cm = float(s.get("calib_step_cm", 0.4))
        self.min_gain_cm = float(s.get("min_calib_gain", 0.2))
        self.pre_shift_cam_cm = float(s.get("pre_shift_cam_cm", 0.0))
        f = Path(s.get("state_file", "data/pick_offset.json"))
        self.state_path = f if f.is_absolute() else HERE / f
        self.enabled = self.default_enabled
        self.url = self.default_url
        self.g: Optional[np.ndarray] = None         # 손끝 베이스 X·Y 1 cm 당 팔캠 화면 좌우 차이 (cm/cm)
        self.g_time: Optional[str] = None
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
        g = d.get("g")                               # 예전 2×2 J 는 버린다 (축 맞추기 다시)
        if isinstance(g, list) and np.shape(g) == (2,):
            self.g = np.asarray(g, float)
            self.g_time = d.get("g_time")

    def _save(self) -> None:
        d = {"enabled": self.enabled, "url": self.url,
             "g": None if self.g is None else np.round(self.g, 4).tolist(), "g_time": self.g_time}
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

    def read(self, after: float) -> float:
        """after(시각) 이후에 찍힌 팔캠 결과의 화면 좌우 차이 dx_cm. read_timeout_sec 안에 못 받으면 RobotError.
        패널이 「허용 범위 초과」로 거절해도 dx 가 있으면 쓴다 (컵 쪽으로 옮겨 다시 보면 범위 안으로 들어온다)"""
        deadline = time.time() + self.read_timeout_sec
        reason = "응답 없음"
        while True:
            try:
                d = self.reader()
                age = d.get("age_sec")
                fresh = age is None or float(age) <= max(0.0, time.time() - after)
                too_far = d.get("in_range_cm") is False and str(d.get("reason", "")).startswith("허용 범위")
                if not d.get("ok") and not too_far:
                    reason = d.get("reason") or "팔캠이 컵을 확정하지 못함"
                elif d.get("dx_cm") is None:
                    reason = "위치 차이 값 없음"
                elif not fresh:
                    reason = "팔이 멈춘 뒤 찍은 화면을 기다리는 중"
                else:
                    return float(d["dx_cm"])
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

    def _look(self, arm, name: str, target: dict, speed: int, shift: np.ndarray, label: str) -> float:
        """손끝을 shift(베이스 X·Y cm) 옮긴 자세로 가서, 멈춘 뒤 찍은 팔캠 화면 좌우 차이를 읽는다"""
        if np.any(np.abs(shift) >= 0.05):
            arm._go_goal(f"{name} ({label})", shift_pose(target, shift / 100), speed)
        else:
            arm._go_goal(f"{name} ({label})", target, speed)
        time.sleep(self.settle_sec)
        # 목표 = 지금 위치로 다시 잡아 고정한다. 12/16 실기: 목표 근처에서 서보가 미세하게 떨어(팔캠 「이동 중」)
        # 컵을 확정하지 못하다가, 오류로 멈춰 bot.stop() 이 불리자 바로 인식됐다
        arm.bot.stop()
        held = time.time()
        time.sleep(self.settle_sec)
        return self.read(after=held + self.settle_sec)

    def correct(self, arm, name: str, target: dict, speed: int) -> dict:
        """look_pose(approach_grip) 에 티칭값 그대로 도착한 직후: 벨트 방향으로 미리 당긴 뒤,
        팔캠 화면 좌우 차이가 tol_cm 안으로 들어올 때까지 손끝을 벨트 방향으로 옮긴다"""
        if self.g is None:
            raise RobotError("컵 위치 보정: 「축 맞추기」를 먼저 하세요 (팔 시험 패널 「컵 위치 보정 (IK)」)")
        k = float(np.linalg.norm(self.g))
        u = self.g / k
        self.clear()
        t = -self.pre_shift_cam_cm / k                # 미리 당기기 (벨트 방향 손끝 cm)
        history = []
        o = 0.0
        for i in range(self.max_iters + 1):
            if abs(t) > self.max_shift_cm:
                raise RobotError(f"컵 위치 보정: 손끝을 {abs(t):.1f} cm 옮겨야 해서 멈췄습니다 (한도 {self.max_shift_cm:.1f} cm). "
                                 "컵 위치를 확인하세요")
            if i == 0 and abs(t) < 0.05:
                time.sleep(self.settle_sec)
                arm.bot.stop()
                held = time.time()
                time.sleep(self.settle_sec)
                o = self.read(after=held + self.settle_sec)
            else:
                o = self._look(arm, name, target, speed, t * u, "위치 보정")
            history.append({"dx_cm": round(o, 2), "shift_cm": round(t, 2)})
            log.info("  └ 컵 위치 %d: 팔캠 좌우 차이 %+.2f cm, 손끝 벨트 방향 이동 %+.2f cm", i, o, t)
            if abs(o) <= self.tol_cm or i == self.max_iters:
                break
            t = t - self.gain * o / k
        self.shift_cm = t * u
        self.last = {"time": time.strftime("%H:%M:%S"), "shift_cm": np.round(self.shift_cm, 2).tolist(),
                     "belt_cm": round(t, 2), "err_cm": round(abs(o), 2), "iters": len(history) - 1, "history": history}
        if abs(o) > self.fail_cm:
            raise RobotError(f"컵 위치 보정: {len(history) - 1}번 옮겨도 {abs(o):.1f} cm 남아 멈췄습니다 (허용 {self.fail_cm:.1f} cm)")
        log.info("컵 위치 보정: 손끝 벨트 방향 %+.2f cm (X %+.2f, Y %+.2f) 이동, 남은 차이 %.2f cm",
                 t, self.shift_cm[0], self.shift_cm[1], abs(o))
        return self.last

    def calibrate(self, arm, name: str, target: dict, speed: int) -> np.ndarray:
        """look_pose 에서 손끝을 베이스 X·Y 로 ±calib_step_cm 씩 옮겨 보고 팔캠 화면 좌우 차이가 얼마나 바뀌는지 잰다 (g).
        컵은 기준 자리에 가만히 둔다. 작게 옮기므로 컵이 화면 밖으로 나가지 않는다. 끝나면 티칭 자세로 돌아온다"""
        step = self.calib_step_cm
        self.clear()
        g = np.zeros(2)
        for axis in (0, 1):
            vals = []
            for sign in (+1, -1):
                s = np.zeros(2)
                s[axis] = sign * step
                vals.append(self._look(arm, name, target, speed, s, f"축 맞추기 {'XY'[axis]}{sign * step:+g}cm"))
            g[axis] = (vals[0] - vals[1]) / (2 * step)
            log.info("  └ 축 맞추기 %s ±%g cm: 팔캠 좌우 차이 %+.2f / %+.2f → %+.2f cm/cm",
                     "XY"[axis], step, vals[0], vals[1], g[axis])
        arm._go_goal(f"{name} (축 맞추기 복귀)", target, speed)
        k = float(np.linalg.norm(g))
        if k < self.min_gain_cm:
            raise RobotError(f"축 맞추기 실패: 손끝을 옮겨도 팔캠 좌우 차이가 거의 안 바뀝니다 ({k:.2f} cm/cm). "
                             "팔캠이 컵을 보고 있는지 확인하세요")
        self.g = g
        self.g_time = time.strftime("%Y-%m-%d %H:%M:%S")
        self._save()
        log.info("축 맞추기 끝: 벨트 방향 (X %+.2f, Y %+.2f), 손끝 1 cm 당 화면 %.2f cm", g[0] / k, g[1] / k, k)
        return g

    def state(self) -> dict:
        return {"enabled": self.enabled, "url": self.url, "look_pose": self.look_pose,
                "apply_poses": self.apply_poses, "tol_cm": self.tol_cm,
                "g": None if self.g is None else np.round(self.g, 3).tolist(), "g_time": self.g_time,
                "pre_shift_cam_cm": self.pre_shift_cam_cm,
                "shift_cm": np.round(self.shift_cm, 2).tolist(), "last": self.last}
