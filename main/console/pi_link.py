"""로봇팔·벨트 연결. 실물은 Pi 의 팔 시험 패널(arm/arm_ui.py, :8001)에 interfaces.pi_http.ArmTestClient 로만 명령한다.

콘솔은 팔 동작 값(자세·자세별 속도·전체 속도·그리퍼 힘·대기 시간)을 하나도 갖지 않는다.
「pick」 같은 단계 이름만 보내고, 값은 팔 시험 패널에 티칭·저장된 그대로 쓰인다 (2026-12-07 C 결정, #108).
동작을 바꾸려면 팔 시험 패널에서 티칭한다 — 콘솔에서는 바꿀 수 없다.

팔 시험 패널이 팔을 잡으면(「팔 연결」) 팀 패널(:8000)은 멈추고, 그동안 벨트도 팔 시험 패널이 켜고 끈다.

FakeArm 은 Pi 없이 콘솔 화면·자동 운전 흐름을 확인할 때 쓴다 (CLAUDE.md 4.4).
"""
from __future__ import annotations

import threading
import time

from interfaces.pi_http import ArmTestClient, PiError  # noqa: F401 — PiError 는 다른 모듈에서 가져다 쓴다

# 화면에 보일 자세 이름 (표시용. 자세 값은 팔 시험 패널에 있다). 모르는 자세는 key 그대로 보인다
POSE_KO = {
    "home": "대기 자세로",
    "approach_cup": "컵 쪽으로 다가가기", "approach_grip": "컵 잡기 직전 위치로", "grip_cup": "컵 잡기",
    "lift_cup": "컵 들어올리기",
    "hook_ready": "걸쇠 앞으로", "hook_engage": "걸쇠에 뚜껑 걸기", "hook_pull": "뚜껑 당겨 열기",
    "hook_clear": "걸쇠에서 빠지기",
    "pour_pre_ready": "거름망 통 쪽으로", "pour_ready": "거름망 통 위로", "pour_tilt": "컵 기울여 쏟기",
    "paper_bin": "쓰레기통에 컵 놓기", "cup_drop": "컵 놓고 빠지기", "come_back_home": "대기 자세로 돌아오기",
}
STEP_KO = {"home": "대기 자세", "pick": "컵 집기", "lid": "뚜껑 열기",
           "pour": "쏟기", "drop": "버리기"}
GRIPPER_ID = 6                    # SO-ARM101 그리퍼 모터 ID (arm_ui JOINT_KO 와 같음)
MOVE_MARK = "자세 이동:"          # arm/cup_arm.py CupArm.go 가 남기는 기록 (진행 표시에 쓴다)


def run_label(steps: list[str]) -> str:
    """arm_ui 가 실행 시작 때 남기는 이름 ("=== pick 시작 ===", drop 은 "drop → home")"""
    return " → ".join(steps)


def moves_since_start(log: list[str], label: str) -> int:
    """가장 최근 '=== {label} 시작' 뒤로 자세 이동이 몇 번 있었는지 (진행 표시용)"""
    start = None
    for i in range(len(log) - 1, -1, -1):
        if f"=== {label} 시작" in log[i]:
            start = i
            break
    if start is None:
        return 0
    return sum(1 for line in log[start + 1:] if MOVE_MARK in line)


def _norm(st: dict) -> dict:
    """팔 시험 패널 /api/state → 콘솔이 쓰는 모양"""
    ok = bool(st.get("ok"))
    joints = [{"id": j.get("id"), "name": j.get("name"), "online": ok and j.get("deg") is not None,
               "torque_enabled": j.get("torque") if ok else None,
               "temp": j.get("temp"), "load": j.get("load")} for j in st.get("joints") or []]
    step_poses = st.get("step_poses") or {}
    auto = st.get("auto") or {}
    return {
        "belt": {"on": bool(st.get("belt_on"))},
        # 팔 시험 패널 벨트 연결 감시 (#165): stops = 연락이 끊겨 Pi 가 스스로 벨트를 끈 횟수
        "belt_watch": st.get("belt_watch") or {},
        "arm": {"connected": bool(st.get("connected")), "joints": joints, "busy": st.get("busy")},
        "panel": st.get("panel"),                          # 팀 패널(:8000) 켜짐 여부 (팔 시험 패널이 팔을 잡으면 False)
        "steps": [s for s in step_poses if s != "home"],   # 화면 순서 = run_cup.STEPS 순서
        "step_poses": step_poses,
        "last_run": st.get("last_run"),
        "log": list(st.get("log") or []),
        # 아래는 화면에 '읽기 전용'으로 보여 주는 티칭 값 요약
        "teach": {"speed_pct": st.get("speed_pct"), "pose_speeds": st.get("pose_speeds") or {},
                  "gripper": st.get("gripper_cfg") or {}, "belt_delay": auto.get("delay"),
                  # 실행에 쓰는 자세 중 아직 저장 안 된 것
                  "missing": [k for k in dict.fromkeys(["home"] + [p for v in step_poses.values() for p in v])
                              if (st.get("poses") or {}).get(k, {}).get("saved") is False]},
    }


class ArmLink:
    """실물: 팔 시험 패널(:8001)"""

    def __init__(self, client: ArmTestClient):
        self.c = client
        self.base = client.base
        self._st: dict = {}

    def status(self) -> dict:
        self._st = _norm(self.c.state())
        return self._st

    def ensure_connected(self) -> None:
        """팔 시험 패널이 아직 팔을 잡지 않았으면 「팔 연결」 (팀 패널이 멈추고 벨트도 팔 시험 패널로 넘어온다)"""
        if not self.status()["arm"]["connected"]:
            self.c.connect()

    def _cached_connected(self) -> bool:
        """콘솔 poller(1초)·runner 가 마지막으로 받은 상태로 본 연결 여부 — 명령마다 상태를 다시 묻지 않으려고"""
        return bool(self._st.get("arm", {}).get("connected"))

    def belt_watch(self) -> dict:
        """마지막으로 받은 상태의 벨트 연결 감시 (#165). Pi 에 다시 묻지 않는다"""
        return dict(self._st.get("belt_watch") or {})

    def _send_connected(self, send):
        """마지막 상태가 '연결됨'이면 바로 보낸다. 그게 실패하거나 연결 전이면 예전처럼 확인(·연결) 뒤 보낸다"""
        if self._cached_connected():
            try:
                return send()
            except PiError:
                pass
        self.ensure_connected()
        return send()

    def belt_on(self) -> str:
        return self._send_connected(lambda: self.c.belt(True))

    def belt_off(self) -> str:
        if not self._st.get("arm", {}).get("connected") and not self.status()["arm"]["connected"]:
            return "벨트: 팔 시험 패널이 팔을 잡기 전이라 팀 패널이 벨트를 맡고 있습니다"
        return self.c.belt(False)

    def torque(self, on: bool, joint: int | None = None) -> str:
        """joint 를 안 주면 모든 관절. GRIPPER_ID 면 그리퍼만"""
        return self._send_connected(lambda: self.c.torque(on, joint))

    def arm_stop(self) -> str:
        if self._cached_connected():
            try:
                return self.c.stop()          # 정지는 확인 왕복 없이 바로 보낸다
            except PiError:
                pass
        if not self.status()["arm"]["connected"]:
            return "팔이 연결돼 있지 않습니다"
        return self.c.stop()

    def run(self, steps: list[str]) -> str:
        """단계 이름만 보낸다. 속도·자세·그리퍼는 팔 시험 패널 값. slow(느리게)는 끈다 — 자세별 속도가 그대로 쓰이게"""
        return self.c.run(steps, slow=False)


class FakeArm:
    """ArmLink 와 같은 함수만 흉내 낸다. 자세 하나에 FAKE_MOVE_SEC 걸린다"""
    FAKE_MOVE_SEC = 0.5
    STEP_POSES = {"home": ["home"], "pick": ["approach_cup", "grip_cup", "lift_cup"],
                  "lid": ["hook_ready", "hook_engage", "hook_pull", "hook_clear"],
                  "pour": ["pour_ready", "pour_tilt"], "drop": ["paper_bin"]}

    def __init__(self):
        self.base = "fake"
        self.connected = False
        self.belt = False
        self.torque_on = False
        self.grip_on = False
        self.busy: str | None = None
        self.last_run: dict | None = None
        self.log: list[str] = []
        self._cancel = threading.Event()
        self.temps = {i: 33 for i in range(1, 7)}    # 가상 모터 온도(℃)·부하. 모터 경고 시험 때 바꿔 쓴다
        self.loads = {i: 0 for i in range(1, 7)}

    def _note(self, msg: str) -> str:
        self.log = (self.log + [time.strftime("%H:%M:%S ") + msg])[-200:]
        return msg

    def status(self) -> dict:
        return _norm({"ok": self.connected, "connected": self.connected, "busy": self.busy, "belt_on": self.belt,
                      "joints": [{"id": i, "name": str(i), "deg": 0.0,
                                  "temp": self.temps[i], "load": self.loads[i],
                                  "torque": self.grip_on if i == GRIPPER_ID else self.torque_on} for i in range(1, 7)],
                      "step_poses": self.STEP_POSES, "last_run": self.last_run, "log": self.log, "panel": False,
                      "speed_pct": None, "pose_speeds": {"approach_cup": 30, "hook_ready": 10},
                      "gripper_cfg": {"open": 90, "hold": 47, "release": 90}, "auto": {"delay": 0.3},
                      "poses": {k: {"saved": True} for v in self.STEP_POSES.values() for k in v}})

    def ensure_connected(self) -> None:
        if not self.connected:
            self.connected = True
            self._note("팔 연결 (가상)")

    def belt_watch(self) -> dict:
        return {"sec": 0.0, "watching": False, "stops": 0, "last": None}   # 가상: 연결이 끊길 일이 없다

    def belt_on(self) -> str:
        self.ensure_connected()
        self.belt = True
        return self._note("벨트 켜기")

    def belt_off(self) -> str:
        self.belt = False
        return self._note("벨트 끄기")

    def torque(self, on: bool, joint: int | None = None) -> str:
        self.ensure_connected()
        if self.busy:
            raise PiError(f"'{self.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
        if joint != GRIPPER_ID:
            self.torque_on = bool(on)
        self.grip_on = bool(on)
        return self._note(("그리퍼 " if joint == GRIPPER_ID else "") + f"토크 {'켬' if on else '끔'}")

    def arm_stop(self) -> str:
        self._cancel.set()
        return self._note("멈춤")

    def run(self, steps: list[str]) -> str:
        if self.busy:
            raise PiError(f"'{self.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
        steps = [s for s in steps if s != "home"] + (["home"] if "drop" in steps or "home" in steps else [])
        label = run_label(steps)
        self._cancel.clear()
        self.busy = label
        self.torque_on = self.grip_on = True

        def work():
            self._note(f"=== {label} 시작 ===")
            end = "끝"
            for s in steps:
                for k in self.STEP_POSES[s]:
                    if self._cancel.wait(self.FAKE_MOVE_SEC):
                        end = "멈춤"
                        break
                    self._note(f"{MOVE_MARK} {k}")
                if end != "끝":
                    break
            self.last_run = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": label, "slow": False, "end": end}
            self.busy = None
        threading.Thread(target=work, daemon=True).start()
        return "시작"


def make_arm(target: str):
    """'fake' → FakeArm, 'host[:port]' 또는 '' (interfaces 기본 주소, :8001) → ArmLink"""
    if target == "fake":
        return FakeArm()
    if not target:
        return ArmLink(ArmTestClient(timeout=3.0))
    host, _, port = target.partition(":")
    return ArmLink(ArmTestClient(host=host, port=int(port or 8001), timeout=3.0))
