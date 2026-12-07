"""Pi 팀 패널(panel/panel.py) 연결. 실물은 interfaces.pi_http.PiClient 만 쓴다 (CLAUDE.md 5절).

FakePi 는 Pi 없이 콘솔 화면·자동 운전 흐름을 확인할 때 쓴다 (CLAUDE.md 4.4).
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from interfaces.pi_http import PiClient, PiError  # noqa: F401 — PiError 는 다른 모듈에서 가져다 쓴다

SIM_FILE = Path(__file__).resolve().parents[2] / "panel" / "sim_sequence.json"


class FakePi:
    """PiClient 와 같은 함수만 흉내 낸다. 시뮬레이션 한 단계는 FAKE_STEP_SEC 걸린다"""
    FAKE_STEP_SEC = 0.9

    def __init__(self):
        self.base = "fake"
        try:
            steps = json.loads(SIM_FILE.read_text(encoding="utf-8"))["steps"]
        except (OSError, ValueError, KeyError):
            steps = [{"name": str(i)} for i in range(1, 13)]
        self.steps = [s.get("name") or str(i) for i, s in enumerate(steps, 1)]
        self.belt = False
        self.belt_since = time.time()
        self.torque_on = False
        self.sim = {"running": False, "step": 0, "total": len(self.steps), "name": ""}
        self._cancel = threading.Event()
        self.log: list[str] = []

    def _note(self, msg: str) -> str:
        self.log = (self.log + [time.strftime("%H:%M:%S ") + msg])[-40:]
        return msg

    def status(self) -> dict:
        return {"belt": {"on": self.belt, "since": self.belt_since, "fake": True},
                "arm": {"connected": True, "port": "fake", "error": "",
                        "joints": [{"id": i, "online": True, "torque_enabled": self.torque_on} for i in range(1, 7)]},
                "pi": {}, "sim": dict(self.sim), "log": self.log, "now": time.time()}

    def belt_on(self) -> str:
        if not self.belt:
            self.belt, self.belt_since = True, time.time()
        return self._note("벨트 켜기")

    def belt_off(self) -> str:
        if self.belt:
            self.belt, self.belt_since = False, time.time()
        return self._note("벨트 끄기")

    def arm_stop(self) -> str:
        self.sim_cancel()
        return self._note("그 자리에서 멈춤")

    def torque(self, on: bool, joint="all") -> str:
        self.torque_on = bool(on)
        return self._note(f"토크 {'켜기' if on else '끄기'}")

    def reconnect_arm(self) -> str:
        return self._note("팔 다시 연결")

    def sim_step(self, direction: int = 1, speed: int = 60) -> str:
        if self.sim["running"]:
            raise PiError("아직 이동 중입니다")
        if not self.torque_on:
            raise PiError("토크가 꺼진 관절이 있습니다. 먼저 토크를 켜 주세요")
        i = self.sim["step"] + (1 if direction >= 0 else -1)
        if not 1 <= i <= len(self.steps):
            raise PiError("마지막 단계입니다")
        self._cancel.clear()
        self.sim = {"running": True, "step": i, "total": len(self.steps), "name": self.steps[i - 1]}

        def run():
            if not self._cancel.wait(self.FAKE_STEP_SEC * (60 / max(speed, 1)) ** 0.5):
                pass
            self.sim = {**self.sim, "running": False}
        threading.Thread(target=run, daemon=True).start()
        return self._note(f"다음 자세로: {i}/{len(self.steps)}")

    def sim_reset(self) -> str:
        self.sim_cancel()
        self.sim = {"running": False, "step": 0, "total": len(self.steps), "name": ""}
        return self._note("시뮬레이션 처음으로")

    def sim_cancel(self) -> str:
        self._cancel.set()
        self.sim = {**self.sim, "running": False}
        return "이동 중지"


def make_pi(target: str):
    """'fake' → FakePi, 'host[:port]' 또는 '' (interfaces 기본 주소) → PiClient"""
    if target == "fake":
        return FakePi()
    if not target:
        return PiClient(timeout=2.0)
    host, _, port = target.partition(":")
    return PiClient(host=host, port=int(port or 8000), timeout=2.0)
