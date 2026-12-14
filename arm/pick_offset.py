"""팔캠 위치 차이만큼 집기 자세 보정 — 티칭 보간 (#111).

컵이 벨트 위 티칭 위치에서 벨트 진행 방향으로 1~2 cm 어긋나 서도 잡을 수 있게 한다.
손-눈 캘리브레이션이나 기구학 계산 없이, 사람이 세 곳에서 티칭한 자세 사이를 관절 각도로 직선 보간한다.

    기준 자세        grip_cup · lift_cup           (컵이 티칭 위치에 있을 때)
    +2 cm 자세       grip_cup_p2 · lift_cup_p2     (벨트 진행 방향으로 2 cm 더 간 컵)
    −2 cm 자세       grip_cup_m2 · lift_cup_m2     (2 cm 덜 온 컵)

흐름 (pick: approach_cup → approach_grip → CupArm.locate_cup → grip_cup → lift_cup):
    1. approach_grip(look_pose)에 도착해 잠깐 멈춘 뒤 팔캠 서버(승준 님 vision/cam_panel.py, #110)의 GET /offset 을 읽는다.
    2. dx_cm(벨트 진행 방향 +) 가 +1 cm 면 기준 자세와 +2 cm 자세의 가운데 각도로 간다.
    3. 결과가 없거나(ok=false, 컵 못 찾음, 오래된 화면) 허용 범위를 넘으면 집지 않고 멈춘다 (작업자 확인).

config.yaml pick_offset 에서 켜고 끈다. 끄면 예전처럼 기준 자세 그대로 간다.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.request
from typing import Callable, Optional

log = logging.getLogger("arm")

GRIPPER_ID = 6
_LAST: dict = {"v": None}     # 마지막으로 읽은 결과 (CupArm 이 실행마다 새로 만들어져도 화면에 남게)


class PickOffsetError(RuntimeError):
    """팔캠 결과로 컵을 집을 수 없을 때 — 집지 않고 멈춘다"""


def http_get_json(url: str, timeout: float = 1.5) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


class PickOffset:
    """config.yaml pick_offset 설정과 보간 계산. 팔을 직접 움직이지 않는다 (CupArm 이 쓴다)"""

    def __init__(self, config: dict, fetch: Optional[Callable[[str], dict]] = None):
        s = config.get("pick_offset") or {}
        self.enabled = bool(s.get("enabled", False))
        self.url = str(s.get("url", ""))
        self.look_pose = str(s.get("look_pose", "approach_grip"))
        self.poses = list(s.get("poses", ["grip_cup", "lift_cup"]))
        self.step_cm = float(s.get("step_cm", 2.0))           # ± 자세를 티칭한 거리
        self.max_cm = float(s.get("max_cm", self.step_cm))    # 이보다 멀면 집지 않음. step_cm 보다 크면 그만큼 직선으로 늘려 간다
        self.min_cm = float(s.get("min_cm", 0.2))             # 이보다 가까우면 기준 자세 그대로
        self.settle_sec = float(s.get("settle_sec", 0.5))     # look_pose 도착 뒤 화면이 흔들림을 멈출 때까지
        self.read_tries = max(1, int(s.get("read_tries", 10)))
        self.read_interval_sec = float(s.get("read_interval_sec", 0.2))
        self.fetch = fetch or http_get_json

    # ── 팔캠 결과 읽기 ───────────────────────────────────────────────
    def read_dx(self, sleep: Callable[[float], None] = time.sleep) -> float:
        """팔캠 /offset 을 몇 번 읽어, 쓸 수 있는 결과가 나오면 dx_cm 을 돌려준다. 끝내 안 되면 PickOffsetError"""
        if not self.url:
            raise PickOffsetError("config.yaml pick_offset.url (팔캠 /offset 주소) 가 비어 있습니다")
        why = "결과 없음"
        for i in range(self.read_tries):
            if i:
                sleep(self.read_interval_sec)
            try:
                d = self.fetch(self.url)
            except Exception as e:                          # 서버 꺼짐·네트워크
                why = f"팔캠 서버 응답 없음 ({e})"
                continue
            why = self._why_unusable(d)
            if why is None:
                dx = float(d["dx_cm"])
                _LAST["v"] = {"dx_cm": dx, "dy_cm": d.get("dy_cm"), "seq": d.get("seq"),
                             "confidence": d.get("confidence"), "time": time.strftime("%H:%M:%S")}
                return dx
            if why.startswith("범위 초과"):                 # 같은 화면을 다시 읽어도 바뀌지 않는다
                break
        _LAST["v"] = {"error": why, "time": time.strftime("%H:%M:%S")}
        raise PickOffsetError(f"컵 위치를 확인하지 못해 집지 않고 멈췄습니다 — {why}")

    def _why_unusable(self, d: dict) -> Optional[str]:
        dx = d.get("dx_cm")
        if dx is None:
            return d.get("reason") or "컵 위치 없음"
        if abs(float(dx)) > self.max_cm:
            return f"범위 초과: 컵이 {float(dx):+.1f} cm 어긋남 (허용 ±{self.max_cm:g} cm)"
        if not d.get("ok", False):
            return d.get("reason") or "팔캠이 ok=false"
        if not d.get("stable", True):
            return "팔캠 결과가 아직 안정되지 않음"
        return None

    # ── 보간 ─────────────────────────────────────────────────────────
    def side_pose(self, name: str, dx: float) -> str:
        """dx 쪽 끝 자세 이름 (+면 _p2, −면 _m2)"""
        return f"{name}_{'p2' if dx >= 0 else 'm2'}"

    def blend(self, base: dict, side: dict, dx: float) -> dict:
        """기준 자세와 끝 자세 사이를 |dx|/step_cm 비율로 관절마다 직선 보간한 각도 (그리퍼 제외)"""
        t = abs(dx) / self.step_cm
        out = {}
        for sid, a in base.items():
            if sid == GRIPPER_ID or a is None:
                continue
            b = side.get(sid)
            if b is None:
                raise PickOffsetError(f"보정 자세에 {sid}번 관절 값이 없습니다")
            out[sid] = a + t * (b - a)
        return out

    def side_names(self) -> list[str]:
        """티칭해 둘 ±2 cm 자세 이름 (config.yaml poses: 에는 넣지 않는다, #158)"""
        return [f"{k}_{s}" for s in ("p2", "m2") for k in self.poses]

    def state(self) -> dict:
        return {"enabled": self.enabled, "url": self.url, "look_pose": self.look_pose, "poses": self.poses,
                "step_cm": self.step_cm, "max_cm": self.max_cm, "last": _LAST["v"]}
