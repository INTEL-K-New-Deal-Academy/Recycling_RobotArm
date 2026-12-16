"""로봇팔 시험 화면 — 자세 저장(티칭)과 단계 실행을 브라우저 버튼으로 (#73).

PowerShell 명령 대신 버튼으로 teach.py · run_cup.py 와 같은 일을 한다.

    # Pi 에서는 arm-ui 서비스로 부팅 때 켜진다 (팔 포트는 한 프로그램만 연다). 브라우저: http://192.168.0.114:8001
    python3 arm_ui.py
    # 노트북에서 실물 없이 화면만 확인
    python arm_ui.py --port fake

- 자세 저장: 토크를 끄고 팔을 손으로 옮긴 뒤 「지금 자세 저장」
- 그리퍼 버튼: 그리퍼만 토크를 켜서 열기·잡기 (티칭할 때 컵을 쥐어 두기 좋다)
- 실행: 고른 단계를 이어서 (run_cup.py --step pick,lid 와 같다). 끝나면 그 자리에서 잡고 있다
- 멈춤: 그 자리에서 멈추고 다음 동작으로 가지 않는다. 토크는 켜 둔 채 (컵을 놓치지 않게)
- 미세 조정: 토크를 켠 채 관절을 0.5~5° 씩. 팔이 스스로 버티는 상태(실제 동작과 같은 부하)에서 자세를 맞춘다
  토크가 켜져 있으면 「지금 자세 저장」은 모터 목표 위치를 저장한다 — 다시 갈 때 처짐까지 같게 재현된다
- 리드암 따라하기: 리드암(손으로 움직이는 조종용 팔)을 움직인 만큼 로봇팔이 따라 한다. 시작한 순간 두 팔 자세를
  기준으로 「움직인 양」만 넘기므로 캘리브레이션이 필요 없고, 시작할 때 튀지 않는다. 멈췄다 다시 시작하면 기준을
  새로 잡는다 (리드암을 편한 자세로 옮길 때). 그리퍼도 따라 하되 hold(잡기)~92% 사이에서만 —
  리드암 그리퍼를 꽉 쥐어도 컵을 hold 보다 세게 쥐지 않는다
- 팔 연결/놓기: Pi 가 켜질 때 이 화면이 자동으로 켜지지만(arm-ui 서비스) 팔은 「팔 연결」을 누를 때 잡는다.
  팀 패널(8000)은 부팅 때 켜지지 않고 필요할 때 손으로 켠다 (#127). 팀 패널이 팔을 쓰고 있으면 「팔 연결」이
  팀 패널을 멈추고 팔을 잡는다. 「팔 놓기」는 토크를 끄고 팔 포트만 놓는다 (팀 패널은 켜지 않는다).
  팔과 벨트는 한 번에 한 프로그램만 잡는다.
  링크(http://192.168.0.114:8001)만 있으면 같은 와이파이의 팀원 누구나 쓸 수 있다
- 결과 기록: 실행이 끝나면 뚜껑·빨대가 떨어졌는지, 컵을 놓쳤는지 눌러 data/trials.jsonl 에 쌓는다 (#37·#73 기록용)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cup_arm import CupArm, load_config
from pick_offset import PickOffset
from run_cup import STEP_POSES, STEPS, needed_poses
from soarm import Robot, RobotError
from soarm import robot as R
from soarm.driver_sdk import ADDR_GOAL_POSITION
from soarm.driver_sdk import JOINT_IDS, JOINT_LIMITS, STS3215Driver, position_from_fraction
from soarm.robot import DATA_DIR

HERE = Path(__file__).resolve().parent
PI_ARM_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3D041078-if00"   # panel.py ARM_PORT 와 같다
PI_LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3D044806-if00"  # 리드암 (2026-12-03 연결)
WEB_PORT = 8001                     # 팀 패널(8000)과 겹치지 않게
JOINT_KO = {1: "베이스", 2: "어깨", 3: "팔꿈치", 4: "손목 굽힘", 5: "손목 회전", 6: "그리퍼"}
# 화면에서 고를 수 있는 단계
RUN_STEPS = [s for s in STEPS if s != "all"]
TRIALS_FILE = DATA_DIR / "trials.jsonl"     # 시험 결과 한 줄에 하나
FOLLOW_JOINTS = (1, 2, 3, 4, 5)     # 리드암을 따라 하는 관절 (그리퍼 제외)
FOLLOW_HZ = 20                      # 따라하기 갱신 횟수 (초당)
GRIP_OPEN_MAX_PCT = 92               # 새 그리퍼가 실제로 열리는 끝 (#72 실측). 이보다 더 열면 모터가 막힌 채 민다
FOLLOW_SPEED = 300                  # 따라 갈 때 서보 속도 (틱/초). 리드암을 휙 움직여도 이 속도 이상으로는 안 간다
JOG_STEPS = [0.5, 1, 2, 5]           # 미세 조정 한 번에 움직이는 각도 (°)
PANEL_SERVICE = "recycle-panel"      # 팀 패널(8000) systemd 서비스 — 팔 포트를 놓고 받으려고 멈추고 켠다

log = logging.getLogger("arm")


class Cancelled(Exception):
    """멈춤 버튼 — 다음 이동 명령을 보내지 않는다"""


class FakeLeader:
    """실물 없이 시험할 때의 리드암. /api/fake_leader 로 관절을 움직인다"""
    def __init__(self):
        self.pos = {1: 2048, 2: 900, 3: 3000, 4: 1000, 5: 2048, 6: 2048}

    def get_all_positions(self):
        return dict(self.pos)


def port_holders(port: str) -> list[str]:
    """그 포트(장치)를 열고 있는 다른 프로그램들 (리눅스 /proc 으로 찾는다). 두 프로그램이 같이 열면 명령이 뒤섞인다"""
    if port == "fake" or not Path("/proc").exists():
        return []
    dev = os.path.realpath(port)
    found = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
            if any(os.path.realpath(f"/proc/{pid}/fd/{fd}") == dev for fd in fds):
                cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                found.append(f"{pid} {cmd.strip()}")
        except OSError:
            continue
    return found


def panel_active() -> bool | None:
    """팀 패널 서비스가 켜져 있는지. systemd 가 없으면(노트북) None"""
    try:
        r = subprocess.run(["systemctl", "is-active", PANEL_SERVICE], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.strip() == "active"


PANEL_STATE_TTL = 3.0      # 화면 상태(state)에 보여 주는 팀 패널 켜짐 여부를 다시 묻는 간격(초)
_panel_cache: list = [0.0, None]   # [물어본 시각, 결과]


def panel_active_cached() -> bool | None:
    """state() 용. 폴링마다 systemctl 프로세스를 띄우지 않게 PANEL_STATE_TTL 동안 결과를 다시 쓴다.
    명령(연결·끊기 등)은 panel_active() 로 그때그때 묻는다"""
    now = time.monotonic()
    if now - _panel_cache[0] >= PANEL_STATE_TTL:
        _panel_cache[:] = [now, panel_active()]
    return _panel_cache[1]


_file_cache: dict = {}


def read_cached(path, parse, default):
    """파일이 바뀌었을 때만(수정 시각·크기) 다시 읽어 parse 한다. 없으면 default.
    상태 폴링마다 같은 파일을 다시 읽고 파싱하지 않으려고 쓴다 — 돌려받은 값은 고치지 말고 읽기만 한다"""
    p = Path(path)
    try:
        st = p.stat()
    except FileNotFoundError:
        _file_cache.pop(str(p), None)
        return default
    key = (st.st_mtime_ns, st.st_size)
    hit = _file_cache.get(str(p))
    if hit is not None and hit[0] == key:
        return hit[1]
    val = parse(p.read_text(encoding="utf-8"))
    _file_cache[str(p)] = (key, val)
    return val


def set_panel(on: bool) -> None:
    """팀 패널 켜기/끄기. 이 서비스 하나만 다룬다 (sudo 비밀번호 없이 되는 Pi 에서)"""
    _panel_cache[0] = 0.0        # 다음 state() 가 바로 다시 묻게
    r = subprocess.run(["sudo", "-n", "systemctl", "start" if on else "stop", PANEL_SERVICE],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RobotError(f"팀 패널 {'켜기' if on else '멈추기'} 실패: {(r.stderr or r.stdout).strip()}")


def _parse_trials(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def wrap_delta(now: int, start: int) -> int:
    """원시값 차이 (0/4095 경계를 넘어도 가까운 쪽으로)"""
    return (now - start + 2048) % 4096 - 2048


class ArmUI:
    def __init__(self, port: str, leader_port: str | None = None, connect: bool = True):
        self.cfg = load_config()
        self.port = port
        self.bot: Robot | None = None       # 「팔 연결」 전에는 None — 팀 패널이 팔을 쓰는 중일 수 있다
        self.logs: deque[str] = deque(maxlen=200)
        self.busy: str | None = None        # 실행 중인 일 이름
        self.cancel = threading.Event()
        self.last_run: dict | None = None   # 마지막 실행 (결과 기록에 붙인다)
        self._lock = threading.Lock()       # 연결·놓기를 두 사람이 동시에 누를 때
        if connect:
            self.connect()
        self.leader = None
        if leader_port == "fake":
            self.leader = FakeLeader()
        elif leader_port:
            d = STS3215Driver(port=leader_port)
            if d.connect():
                self.leader = d
                for sid in JOINT_IDS:             # 리드암은 손으로 움직이므로 힘을 뺀다
                    d.set_torque(sid, False)
            else:
                log.warning("리드암 연결 실패: %s", leader_port)
        self.following = False
        self._regrip = False                   # 따라 하는 중 그리퍼 버튼을 누르면 그리퍼 기준을 새로 잡는다

    # ── 팔 연결 / 놓기 ───────────────────────────────────────────────────
    @property
    def real(self) -> bool:
        return self.port != "fake"

    def connect(self, stop_panel: bool = False) -> str:
        with self._lock:
            if self.bot is not None:
                return "이미 연결돼 있습니다"
            holders = port_holders(self.port)
            if holders and stop_panel and panel_active():
                self.note("팀 패널(8000)을 잠시 멈춥니다")
                set_panel(False)
                for _ in range(20):               # 패널이 포트를 놓을 때까지
                    holders = port_holders(self.port)
                    if not holders:
                        break
                    time.sleep(0.25)
            if holders:
                who = "팀 패널(8000)" if any("panel" in h for h in holders) else "다른 프로그램"
                raise RobotError(f"{who}이 팔을 쓰고 있어 연결하지 않았습니다: {'; '.join(holders)}")
            self.bot = Robot(self.port, speed=self.cfg["speed"]["normal"])
            self._patch_moves()
            self.note(f"팔 연결: {self.bot!r}. 토크는 꺼진 그대로입니다")
            return "팔 연결됨"

    def disconnect(self, start_panel: bool = False) -> str:
        """팔 놓기. 팀 패널은 손으로 켜므로 기본은 켜지 않는다 (#127). start_panel=True 일 때만 켠다"""
        with self._lock:
            if self.busy:
                raise RobotError(f"'{self.busy}' 실행 중입니다. 멈춘 뒤에 누르세요")
            if self.bot is not None:
                try:
                    self.bot.stop()
                    self.bot.torque(False)
                finally:
                    self.bot.close()
                    self.bot = None
                self.note("팔 놓음 (토크 끔)")
            if start_panel and self.real and panel_active() is False:
                set_panel(True)
                self.note("팀 패널(8000)을 다시 켰습니다")
            return "팔 놓음"

    # ── 멈춤: 이동 명령마다 취소 여부를 본다 ──────────────────────────────
    def _patch_moves(self) -> None:
        bot = self.bot
        move_positions, move_raw = bot._move_positions, bot.move_raw

        def guarded_positions(*a, **k):
            if self.cancel.is_set():
                raise Cancelled()
            return move_positions(*a, **k)

        def guarded_raw(*a, **k):
            if self.cancel.is_set():
                raise Cancelled()
            return move_raw(*a, **k)

        bot._move_positions, bot.move_raw = guarded_positions, guarded_raw

    # ── 상태 ─────────────────────────────────────────────────────────────
    def state(self) -> dict:
        saved = read_cached(R.POSES_FILE, json.loads, {})
        poses = {}
        for key, name in self.cfg["poses"].items():
            e = saved.get(name)
            poses[key] = {"saved": e is not None, "time": e.get("timestamp") if e else None}
        for name in PickOffset(self.cfg).side_names():   # ±2 cm 자세 (#111) — 패널 1-1 에서 저장
            e = saved.get(name)
            poses.setdefault(name, {"saved": e is not None, "time": e.get("timestamp") if e else None})
        try:
            if self.bot is None:
                raise LookupError()
            angles = self.bot.angles()
            torque = {sid: self.bot.is_locked(sid) for sid in JOINT_IDS}
            load = {sid: self.bot.driver.get_load(sid) for sid in JOINT_IDS}
            temp = {sid: self.bot.driver.get_temperature(sid) for sid in JOINT_IDS}
            grip = self.bot.gripper_percent()
            ok = True
            self._state_err = None
        except Exception as e:      # 연결 전, 케이블이 빠진 경우 등
            angles, torque, grip, ok, load, temp = {}, {}, None, False, {}, {}
            # 같은 실패는 한 번만 남긴다 — 폴링마다 쌓이면 로그 200줄이 금방 밀려난다
            if self.bot is not None and str(e) != getattr(self, "_state_err", None):
                self._state_err = str(e)
                self.note(f"상태 읽기 실패: {e}")
        return {
            "real": self.real, "ok": ok, "busy": self.busy,
            "connected": self.bot is not None, "panel": panel_active_cached() if self.real else None,
            "joints": [{"id": s, "name": JOINT_KO[s], "deg": angles.get(s), "torque": torque.get(s),
                        "load": load.get(s), "temp": temp.get(s)} for s in JOINT_IDS],
            "gripper_pct": grip, "gripper_cfg": self.cfg["gripper"],
            "torque_joint": True,   # torque 명령이 joint(관절 하나)를 받는다 — 콘솔 「컵 꺼내기」가 이 표시를 보고 쓴다 (#108)
            "poses": poses, "step_poses": {s: STEP_POSES[s] for s in RUN_STEPS},
            "log": list(self.logs),
            "last_run": self.last_run, "jog_steps": JOG_STEPS,
            "leader": self.leader is not None, "following": self.following, "trials": self.trials()[-30:],
        }

    @staticmethod
    def trials() -> list[dict]:
        """시험 결과 전체. 파일이 바뀌었을 때만 다시 읽는다 (state() 가 폴링마다 부른다)"""
        if not TRIALS_FILE.exists():
            return []
        return list(read_cached(TRIALS_FILE, _parse_trials, []))

    def note(self, msg: str) -> None:
        self.logs.append(f"{time.strftime('%H:%M:%S')} {msg}")

    # ── 명령 ─────────────────────────────────────────────────────────────
    def cmd(self, name: str, body: dict) -> str:
        if name == "connect":
            return self.connect(stop_panel=bool(body.get("stop_panel")))
        if name == "disconnect":
            return self.disconnect(start_panel=bool(body.get("start_panel", False)))
        if name == "fake_leader" and isinstance(self.leader, FakeLeader):
            sid = int(body["joint"])
            self.leader.pos[sid] += round(float(body["deg"]) / 360 * 4095)
            return "ok"
        if self.bot is None:
            if name == "stop":
                return "팔이 연결돼 있지 않습니다"
            if name != "record":
                raise RobotError("팔이 연결돼 있지 않습니다. 위의 「팔 연결」을 먼저 누르세요")
        if name == "stop":
            self.cancel.set()
            self.bot.stop()
            if not self.busy:          # 실행 중인 게 없으면 바로 풀어 둔다 (안 그러면 다음 버튼이 막힘)
                self.cancel.clear()
            self.note("멈춤: 그 자리에서 멈췄습니다 (토크는 켜 둠)")
            return "멈춤"
        if name == "follow_stop":
            if self.following:
                self.cancel.set()
            return "따라하기 멈춤"
        if self.busy and not (self.following and name in ("save", "gripper")):
            raise RobotError(f"'{self.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
        if name == "follow":
            return self._follow()
        if name == "torque":
            on = bool(body.get("on"))
            joint = body.get("joint")       # 없으면 6개 모두. 6 = 그리퍼만 (사용자 콘솔 「컵 꺼내기」, #108)
            if joint not in (None, "all"):
                joint = int(joint)
                self.bot.torque(on, joint)
                self.note(f"{JOINT_KO.get(joint, joint)} 토크 {'켬' if on else '끔'}")
                return "ok"
            self.bot.torque(on)
            self.note("토크 켬 (지금 자세 그대로 잠금)" if on else "토크 끔 — 팔을 손으로 받쳐 주세요")
            return "ok"
        if name == "save":
            return self._save(body["key"])
        if name == "jog":
            return self._jog(int(body["joint"]), float(body["deg"]))
        if name == "gripper":
            key = body["key"]
            pct = float(self.cfg["gripper"][key])
            self.bot.torque(True, 6)
            self.bot.gripper(pct)
            if self.following:
                self._regrip = True
            self.note(f"그리퍼 {key}: {pct:.0f}% (그리퍼만 토크 켬)")
            return "ok"
        if name == "record":
            if not self.last_run:
                raise RobotError("기록할 실행이 없습니다. 먼저 실행하세요")
            row = {"no": len(self.trials()) + 1, **self.last_run,
                   **{k: body.get(k) for k in ("cup", "lid", "straw", "dropped", "memo")}}
            with open(TRIALS_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.note(f"결과 기록 {row['no']}번: {row['steps']} 뚜껑 {row['lid']} 빨대 {row['straw']} 놓침 {row['dropped']}")
            self.last_run = None
            return f"{row['no']}번 기록함"
        if name == "run":
            steps = [s for s in body.get("steps", []) if s in RUN_STEPS]
            if not steps:
                raise RobotError("실행할 단계를 고르세요")
            self._start(" → ".join(steps), lambda arm: [STEPS[s](arm) for s in steps],
                        steps, bool(body.get("slow", True)), record=True)
            return "시작"
        if name == "home":
            self._start("대기 자세로", CupArm.home, ["home"], bool(body.get("slow", True)))
            return "시작"
        raise RobotError(f"모르는 명령: {name}")

    def _goal(self, sid: int):
        """모터가 지금 가려는 목표 위치 (원시값). 토크가 켜진 채 무게로 처지면 지금 위치와 다르다"""
        return self.bot.driver._read_u16(sid, ADDR_GOAL_POSITION)

    def _jog(self, sid: int, deg: float) -> str:
        if not self.bot.is_locked(sid):
            raise RobotError(f"{JOINT_KO[sid]} 토크가 꺼져 있습니다. 「토크 켜기」를 먼저 누르세요")
        base = self._goal(sid)
        if base is None:
            base = self.bot.positions()[sid]
        want = base + round(deg / 360 * 4095)
        goal = self.bot._clamp(sid, want)
        self.bot.move_raw(sid, want, self.cfg["speed"]["test"])
        msg = f"{JOINT_KO[sid]} {deg:+g}° → 목표 {R.pos_to_deg(goal):.1f}°"
        if goal != want:
            msg += " (한계에서 멈춤)"
        self.note(msg)
        return msg

    def _save(self, key: str) -> str:
        """토크가 모두 켜져 있으면 목표 위치를, 아니면 지금 위치를 자세로 저장"""
        if key in self.cfg["poses"]:
            name = self.cfg["poses"][key]
        elif key in PickOffset(self.cfg).side_names():   # ±2 cm 자세 (#111) 는 이름 그대로 저장
            name = key
        else:
            raise RobotError(f"모르는 자세: {key}")
        now = self.bot.positions()
        arm_ids = [s for s in JOINT_IDS if s != 6]
        locked = all(self.bot.is_locked(s) for s in arm_ids)
        if locked:
            for sid in arm_ids:
                g = self._goal(sid)
                if g is not None:
                    now[sid] = g
        poses = R._load_json(R.POSES_FILE, {})
        poses[name] = {"positions": R._encode(now), "format": R.POSE_FORMAT, "robot": R.drv.CALIBRATION_LABEL,
                       "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        R._save_json(R.POSES_FILE, poses)
        how = "토크 켠 채 목표 위치" if locked else "지금 위치"
        self.note(f"자세 저장: {key} ({how})")
        return f"{key} 저장 ({how})"

    def _follow(self) -> str:
        if self.leader is None:
            raise RobotError("리드암이 연결돼 있지 않습니다")
        l0 = self.leader.get_all_positions()
        if any(l0.get(s) is None for s in FOLLOW_JOINTS):
            raise RobotError(f"리드암 관절이 응답하지 않습니다: {l0}")
        self.bot.torque(True)                         # 지금 자세 그대로 잠근 뒤 시작 (튀지 않음)
        f0 = self.bot.positions()
        speed = FOLLOW_SPEED
        lim6 = JOINT_LIMITS.get(6)
        a = position_from_fraction(float(self.cfg["gripper"]["hold"]) / 100, lim6)
        b = position_from_fraction(GRIP_OPEN_MAX_PCT / 100, lim6)
        grip_lo, grip_hi = min(a, b), max(a, b)
        self._regrip = False
        self.cancel.clear()
        self.busy, self.following = "리드암 따라하기", True

        def loop():
            self.note("=== 리드암 따라하기 시작 — 리드암을 움직인 만큼 따라 합니다 ===")
            limited: set = set()
            try:
                while not self.cancel.is_set():
                    t0 = time.time()
                    now = self.leader.get_all_positions()
                    goal = {s: f0[s] + wrap_delta(now[s], l0[s]) for s in FOLLOW_JOINTS
                            if now.get(s) is not None and f0.get(s) is not None}
                    hit = {s for s, g in goal.items() if self.bot._clamp(s, g) != g}
                    if hit - limited:
                        self.note("한계에 닿아 거기서 멈춤: " + ", ".join(JOINT_KO[s] for s in sorted(hit - limited)))
                    limited = hit
                    if now.get(6) is not None and l0.get(6) is not None:
                        if self._regrip:              # 그리퍼 버튼으로 바꾼 값에서 다시 시작
                            self._regrip = False
                            l0[6], f0[6] = now[6], self._goal(6) or f0[6]
                        goal[6] = min(max(f0[6] + wrap_delta(now[6], l0[6]), grip_lo), grip_hi)
                    self.bot._move_positions(goal, speed)   # _clamp 로 한계 안에서만
                    time.sleep(max(0.0, 1 / FOLLOW_HZ - (time.time() - t0)))
            except Cancelled:
                pass
            except Exception as e:
                self.note(f"따라하기 오류로 멈춤: {e}")
            finally:
                # 마지막 목표 그대로 버틴다. stop()(목표 = 지금 위치)을 하면 무게로 처진 만큼 더 내려간다
                self.cancel.clear()
                self.busy, self.following = None, False
                self.note("=== 리드암 따라하기 멈춤 — 로봇팔은 그 자리에서 버팁니다 ===")

        threading.Thread(target=loop, daemon=True).start()
        return "따라하기 시작"

    def _start(self, label: str, fn, steps: list[str], slow: bool, record: bool = False) -> None:
        arm = CupArm(self.bot, self.cfg, slow=slow)
        missing = arm.missing_poses(needed_poses(steps))
        if missing and self.bot.real:
            raise RobotError(f"아직 저장하지 않은 자세: {', '.join(missing)}")
        self.cancel.clear()
        self.busy = label

        started = time.strftime("%Y-%m-%d %H:%M:%S")

        def work():
            self.note(f"=== {label} 시작{' (느리게)' if slow else ''} ===")
            end = "끝"
            try:
                self.bot.torque(True)                # 지금 자세 그대로 잠근 뒤 출발
                fn(arm)
                self.note(f"=== {label} 끝 — 그 자리에서 잡고 있습니다 ===")
            except Cancelled:
                end = "멈춤"
                self.note(f"=== {label} 멈춤 ===")
            except Exception as e:                   # PathError, RobotError 등 — 팔은 그 자리
                end = f"오류: {e}"
                self.bot.stop()
                self.note(f"오류로 멈춤: {e}")
            finally:
                self.cancel.clear()          # 「멈춤」 신호를 풀어 둔다 — 안 그러면 다음 미세 조정·저장 이동이 빈 메시지로 거절됨 (2026-12-07)
                if record:
                    self.last_run = {"time": started, "steps": " → ".join(steps), "slow": slow, "end": end}
                self.busy = None

        threading.Thread(target=work, daemon=True).start()


class LogHandler(logging.Handler):
    def __init__(self, ui: ArmUI):
        super().__init__()
        self.ui = ui

    def emit(self, record):
        self.ui.note(record.getMessage())


def make_handler(ui: ArmUI):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._send(200, PAGE_FILE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._send(200, json.dumps(ui.state(), ensure_ascii=False).encode("utf-8"),
                           "application/json; charset=utf-8")
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if not self.path.startswith("/api/"):
                return self._send(404, b"not found", "text/plain")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                msg, ok = ui.cmd(self.path[len("/api/"):], body), True
            except Exception as e:
                msg, ok = str(e), False
                ui.note(f"거절: {e}")
            self._send(200, json.dumps({"ok": ok, "msg": msg}, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8")
    return Handler


PAGE_FILE = HERE / "arm_ui.html"     # 화면. 요청마다 다시 읽으므로 화면만 고칠 때는 다시 켤 필요 없다


# ===== 자세 세트 저장·불러오기 (추가) =====
import re as _re


def _sets_dir() -> Path:
    d = Path(R.POSES_FILE).parent / "pose_sets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _set_name(raw) -> str:
    name = _re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", str(raw or "").strip())
    if not name.strip("_"):
        raise ValueError("세트 이름을 적어 주세요")
    return name[:40]


def list_pose_sets() -> list[dict]:
    out = []
    files = sorted(_sets_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in files:
        try:
            n = len(read_cached(p, json.loads, {}))
        except Exception:
            n = 0
        t = time.strftime("%m-%d %H:%M", time.localtime(p.stat().st_mtime))
        out.append({"name": p.stem, "count": n, "time": t})
    return out


def pose_set_cmd(name: str, body: dict) -> str:
    n = _set_name(body.get("name"))
    path = _sets_dir() / f"{n}.json"
    if name == "set_save":
        if path.exists() and not body.get("overwrite"):
            raise ValueError(f"'{n}' 세트가 이미 있어요. 덮어쓰기를 체크하고 다시 누르세요")
        poses = R._load_json(R.POSES_FILE, {})
        if not poses:
            raise ValueError("저장된 자세가 없어요")
        path.write_text(json.dumps(poses, ensure_ascii=False, indent=2), encoding="utf-8")
        return f"세트 '{n}' 저장 ({len(poses)}개 자세)"
    if not path.exists():
        raise ValueError(f"'{n}' 세트가 없어요")
    if name == "set_load":
        poses = json.loads(path.read_text(encoding="utf-8"))
        cur = R._load_json(R.POSES_FILE, {})
        if cur:
            backup = _sets_dir() / "_불러오기전_자동백업.json"
            backup.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
        R._save_json(R.POSES_FILE, poses)
        return f"세트 '{n}' 불러옴 ({len(poses)}개 자세). 이전 자세는 _불러오기전_자동백업 에 남음"
    if name == "set_delete":
        path.unlink()
        return f"세트 '{n}' 삭제"
    raise ValueError("알 수 없는 명령")


_orig_cmd = ArmUI.cmd


def _cmd_with_sets(self, name, body):
    if name in ("set_save", "set_load", "set_delete"):
        msg = pose_set_cmd(name, body or {})
        try:
            self.note(msg)
        except Exception:
            pass
        return msg
    return _orig_cmd(self, name, body)


ArmUI.cmd = _cmd_with_sets

_orig_state = ArmUI.state


def _state_with_sets(self):
    d = _orig_state(self)
    try:
        d["pose_sets"] = list_pose_sets()
    except Exception:
        d["pose_sets"] = []
    return d


ArmUI.state = _state_with_sets
# ===== 자세 세트 끝 =====


# ===== 속도·벨트 (추가) =====
import importlib.util as _ilu

MOTOR_MIN_SPEED = 20      # 틱/초. 0% 일 때
MOTOR_MAX_SPEED = 3000    # 틱/초. 100% 일 때. STS3215 무부하 최대 추정  # TODO: 실기 확인 필요
SPEED_FILE = DATA_DIR / "speed.json"   # 전체 속도(%) — 재시작해도 남게 (2026-12-07)


def _load_speed_pct():
    try:
        v = json.loads(SPEED_FILE.read_text(encoding="utf-8")).get("pct")
        return None if v is None else max(0, min(100, int(v)))
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _save_speed_pct(pct) -> None:
    SPEED_FILE.write_text(json.dumps({"pct": pct, "time": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")


_SPEED = {"pct": _load_speed_pct()}    # None 이면 config.yaml 속도 그대로. data/speed.json 에 남는다
_orig_cuparm_init = CupArm.__init__


def _pct_to_ticks(pct: int) -> int:
    return int(round(MOTOR_MIN_SPEED + (MOTOR_MAX_SPEED - MOTOR_MIN_SPEED) * pct / 100))


def _cuparm_init_scaled(self, robot, config, *, slow=False):
    _orig_cuparm_init(self, robot, config, slow=slow)
    pct = _SPEED["pct"]
    if pct is None:
        return
    v = _pct_to_ticks(pct)
    if slow:
        v = min(v, int(config["speed"]["test"]))
    for a in ("speed_normal", "speed_carry", "speed_hook"):
        if hasattr(self, a):
            setattr(self, a, v)


CupArm.__init__ = _cuparm_init_scaled

_BELT = {"dev": None}
_BELT_LOCK = threading.Lock()


def _team_belt_class():
    path = Path.home() / "Recycling_RobotArm" / "panel" / "panel.py"
    spec = _ilu.spec_from_file_location("team_panel_for_belt", path)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Belt, mod.BELT_PIN


def belt_set(on: bool) -> str:
    with _BELT_LOCK:
        if panel_active() is True:
            raise ValueError("팀 패널(8000)이 벨트를 쓰는 중이에요. 「팔 연결」을 먼저 누르세요")
        if _BELT["dev"] is None:
            Belt, pin = _team_belt_class()
            _BELT["dev"] = Belt(pin, fake=False)
        _BELT["dev"].set(bool(on))
        return f"벨트 {'켜기' if on else '끄기'}"


def belt_release() -> None:
    with _BELT_LOCK:
        dev = _BELT["dev"]
        if dev is not None:
            try:
                dev.set(False)
            except Exception:
                pass
            try:
                dev.close()
            except Exception:
                pass
            _BELT["dev"] = None


_orig_cmd2 = ArmUI.cmd


def _cmd_with_speed_belt(self, name, body):
    body = body or {}
    if name == "set_speed":
        raw = body.get("pct")
        if raw is None or raw == "config":
            _SPEED["pct"] = None
            _save_speed_pct(None)
            msg = "로봇팔 속도: 기본(config) 으로 (다음 실행부터)"
        else:
            pct = max(0, min(100, int(raw)))
            _SPEED["pct"] = pct
            _save_speed_pct(pct)
            msg = f"로봇팔 속도 {pct}% = {_pct_to_ticks(pct)} 틱/초 (다음 실행부터)"
    elif name == "belt_set":
        msg = belt_set(bool(body.get("on")))
    else:
        return _orig_cmd2(self, name, body)
    try:
        self.note(msg)
    except Exception:
        pass
    return msg


ArmUI.cmd = _cmd_with_speed_belt

_orig_disconnect = ArmUI.disconnect


def _disconnect_release_belt(self, *a, **k):
    belt_release()
    return _orig_disconnect(self, *a, **k)


ArmUI.disconnect = _disconnect_release_belt

_orig_state2 = ArmUI.state


def _state_with_speed_belt(self):
    d = _orig_state2(self)
    pct = _SPEED["pct"]
    d["speed_pct"] = pct
    d["speed_ticks"] = None if pct is None else _pct_to_ticks(pct)
    dev = _BELT["dev"]
    d["belt_on"] = bool(dev is not None and getattr(dev, "on", False))
    return d


ArmUI.state = _state_with_speed_belt
# ===== 속도·벨트 끝 =====


# ===== 구간 속도 (추가) =====
POSE_SPEEDS_FILE = Path(R.POSES_FILE).parent / "pose_speeds.json"   # 자세별 속도(%) — 재시작해도 남음


def _load_pose_speeds() -> dict:
    try:
        raw = json.loads(POSE_SPEEDS_FILE.read_text(encoding="utf-8"))
        return {str(k): int(v) for k, v in raw.items()}
    except Exception:
        return {}


def _ps_ticks(pct: int) -> int:
    return int(round(20 + (3000 - 20) * pct / 100))   # 위 속도 슬라이더와 같은 기준 (0%=20, 100%=3000 틱/초)


_orig_cuparm_init3 = CupArm.__init__


def _cuparm_init_mark_slow(self, robot, config, *, slow=False):
    _orig_cuparm_init3(self, robot, config, slow=slow)
    self._ps_slow = slow
    self._ps_test = int(config["speed"]["test"])


CupArm.__init__ = _cuparm_init_mark_slow


def _ps_override(self, key, speed):
    pct = _load_pose_speeds().get(str(key))
    if pct is None:
        return speed
    v = _ps_ticks(pct)
    if getattr(self, "_ps_slow", False):
        v = min(v, getattr(self, "_ps_test", v))
    return v


_orig_go = CupArm.go


def _go_with_pose_speed(self, key, speed=None):
    return _orig_go(self, key, speed=_ps_override(self, key, speed))


CupArm.go = _go_with_pose_speed

_orig_cmd3 = ArmUI.cmd


def _cmd_with_pose_speed(self, name, body):
    body = body or {}
    if name != "set_pose_speed":
        return _orig_cmd3(self, name, body)
    pose = str(body.get("pose") or "")
    if not pose:
        raise ValueError("자세 이름이 없어요")
    d = _load_pose_speeds()
    raw = body.get("pct")
    if raw in (None, "", "config"):
        d.pop(pose, None)
        msg = f"{pose}: 속도 기본으로"
    else:
        pct = max(0, min(100, int(raw)))
        d[pose] = pct
        msg = f"{pose}: {pct}% = {_ps_ticks(pct)} 틱/초 (다음 실행부터)"
    POSE_SPEEDS_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        self.note(msg)
    except Exception:
        pass
    return msg


ArmUI.cmd = _cmd_with_pose_speed

_orig_state3 = ArmUI.state


def _state_with_pose_speed(self):
    d = _orig_state3(self)
    d["pose_speeds"] = _load_pose_speeds()
    return d


ArmUI.state = _state_with_pose_speed
# ===== 구간 속도 끝 =====


# ===== 비전 자동 실행 (추가, #42) =====
# 비전 CAM 1(GET /cup)을 보고:
#   - 등록 컵이 새로 확정되면 벨트를 조금 더 돌린 뒤 끄고 → 고른 단계를 실행 (끝은 항상 대기 자세)
#   - 팔이 컵을 집으면(pick 끝) 벨트를 다시 켜고, 팔이 처리하는 동안에도 다음 컵을 본다.
#     다음 컵이 오면 벨트를 끄고, 팔이 대기 자세로 돌아오면 바로 그 컵을 처리한다
#   - 빈 화면·기타 쓰레기면 벨트를 켠다
# 속도는 이 화면의 「느리게」·속도·구간 속도 설정을 그대로 쓴다.
import urllib.request as _urlreq

AUTO_FILE = Path(R.POSES_FILE).parent / "auto_vision.json"      # 마지막에 쓴 비전 주소·지연 (재시작해도 남음)
AUTO_DEFAULT = {"url": "http://192.168.0.61:8765/cup",         # 2026-12-04 승준 님 노트북 CAM 1. IP 는 바뀔 수 있음
                "delay": 0.1}                                  # 컵 확정 뒤 벨트를 더 돌리는 초 (2026-12-04 실기 0.8 → 12-07 0.3 → 12-10 C 요청 0.1, #138)
AUTO_POLL_SEC = 0.2
AUTO_MAX_AGE_SEC = 1.5            # 비전 결과가 이보다 오래되면 판단하지 않음 (vision_client 와 같은 기준)
AUTO_MAX_VISION_ERRORS = 10       # 연속 이만큼(약 2초) 비전이 응답 없으면 멈춤
AUTO_IGNORE_AFTER_PICK_SEC = 1.5  # 컵을 집은 직후, 들고 있는 컵을 새 컵으로 착각하지 않게 이 시간은 컵 판별을 보지 않음  # TODO: 실기 확인 필요
_AUTO = {"on": False, "stop": threading.Event(), "steps": [], "slow": False, "done": 0,
         "status": "-", "msg": "", "phase": "-"}


def with_home(steps: list[str]) -> list[str]:
    """버리기(drop)가 있으면 끝에 대기 자세(home)로 돌아가게. 화면이 home 을 맨 앞에 정렬해도 맨 뒤로 옮긴다"""
    out = [s for s in steps if s != "home"]
    if "drop" in out or "home" in steps:
        out.append("home")
    return out


def _auto_cfg() -> dict:
    try:
        return {**AUTO_DEFAULT, **json.loads(AUTO_FILE.read_text(encoding="utf-8"))}
    except Exception:
        return dict(AUTO_DEFAULT)


def _vision_get(url: str) -> dict:
    with _urlreq.urlopen(url, timeout=1.5) as r:
        return json.loads(r.read())


def _auto_loop(ui, url: str, delay: float) -> None:
    A = _AUTO
    belt = None
    last_seq = None          # 마지막으로 처리를 시작한 컵
    pending = None           # 팔이 일하는 동안 도착해 기다리는 컵 (seq)
    picked_at = [None]       # 이번 실행에서 pick 이 끝난 시각
    running = False

    def set_belt(on: bool, why: str):
        nonlocal belt
        if belt != on:
            belt_set(on)
            belt = on
            ui.note(f"[자동] 벨트 {'켬' if on else '끔'} — {why}")

    def pause(msg: str):
        try:
            set_belt(False, "작업자 확인")
        except Exception:
            pass
        A["msg"] = msg
        ui.note(f"[자동] ⚠ 멈춤: {msg}")
        A["stop"].set()

    def stop_belt_for_cup(d) -> bool:
        """새 컵: 벨트가 돌고 있으면 delay 만큼 더 돌린 뒤 끈다. 멈춤 버튼이 눌렸으면 False"""
        lid = {True: "뚜껑 있음", False: "뚜껑 없음"}.get(d.get("has_lid"), "뚜껑 모름")
        ui.note(f"[자동] 컵 도착: {d.get('status')} ({lid}, seq {d.get('seq')}, 확신도 {float(d.get('confidence') or 0):.2f})")
        if belt and delay > 0 and A["stop"].wait(delay):
            return False
        set_belt(False, "컵 도착")
        return True

    def start_run(seq):
        nonlocal last_seq, running
        last_seq, running = seq, True
        picked_at[0] = None
        steps = list(A["steps"])

        def work(arm):
            for s in steps:
                STEPS[s](arm)
                if s == "pick":
                    picked_at[0] = time.time()
                    try:
                        set_belt(True, "컵 집음 — 다음 컵 받기")
                    except Exception as e:
                        ui.note(f"[자동] 벨트 켜기 실패: {e}")
        A["phase"] = f"컵 처리 중 (seq {seq})"
        ui._start("[자동] " + " → ".join(steps), work, steps, A["slow"], record=True)

    ui.note(f"=== 비전 자동 실행 시작: {' → '.join(A['steps'])}{' (느리게)' if A['slow'] else ''}, 비전 {url} ===")
    errs = 0
    try:
        while not A["stop"].wait(AUTO_POLL_SEC):
            # 1) 팔 실행이 막 끝났으면 결과 확인
            if running and not ui.busy:
                running = False
                end = (ui.last_run or {}).get("end", "끝")
                if end != "끝":
                    pause(f"로봇팔이 끝까지 가지 못함 ({end}). 팔·컵을 확인한 뒤 다시 시작하세요")
                    break
                A["done"] += 1
                A["phase"] = "컵 기다림"
                if pending is not None:          # 처리하는 동안 온 컵 — 벨트는 이미 꺼져 있다
                    seq, pending = pending, None
                    start_run(seq)
                    continue
            if ui.busy and not running:          # 다른 버튼으로 실행 중 — 건드리지 않음
                continue

            # 2) 비전 읽기
            try:
                d = _vision_get(url)
                errs = 0
            except Exception as e:
                errs += 1
                if errs >= AUTO_MAX_VISION_ERRORS:
                    pause(f"비전 응답 없음 ({e})")
                continue
            st = d.get("status")
            A["status"] = f"{st} (seq {d.get('seq')})"
            if not (bool(d.get("stable")) and float(d.get("age_sec") or 99) <= AUTO_MAX_AGE_SEC):
                continue

            # 3) 판단
            if running:
                if picked_at[0] is None or pending is not None:
                    continue                     # 아직 집는 중이거나 이미 다음 컵이 기다리는 중
                if time.time() - picked_at[0] < AUTO_IGNORE_AFTER_PICK_SEC:
                    continue
                if d.get("is_cup") and d.get("seq") != last_seq:
                    if not stop_belt_for_cup(d):
                        break
                    pending = d.get("seq")
                    A["phase"] = f"컵 처리 중 (seq {last_seq}), 다음 컵 대기 (seq {pending})"
                elif st in ("EMPTY", "OTHER_TRASH"):
                    set_belt(True, "빈 화면" if st == "EMPTY" else "기타 쓰레기 통과")
                continue

            if d.get("is_cup"):
                if d.get("seq") == last_seq:
                    continue                     # 같은 컵 — 다시 처리하지 않음
                if not stop_belt_for_cup(d):
                    break
                start_run(d.get("seq"))
            elif st in ("EMPTY", "OTHER_TRASH"):
                set_belt(True, "빈 화면" if st == "EMPTY" else "기타 쓰레기 통과")
    except Exception as e:
        pause(f"오류: {e}")
    finally:
        try:
            if belt:
                belt_set(False)
                ui.note("[자동] 벨트 끔 — 자동 실행 끝")
        except Exception:
            pass
        A["on"] = False
        A["phase"] = "-"
        ui.note(f"=== 비전 자동 실행 끝 (처리한 컵 {A['done']}개) ===")


def auto_start(ui, body: dict) -> str:
    if _AUTO["on"]:
        raise ValueError("이미 자동 실행 중이에요")
    if ui.bot is None:
        raise RobotError("팔이 연결돼 있지 않습니다. 위의 「팔 연결」을 먼저 누르세요")
    if ui.busy:
        raise RobotError(f"'{ui.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
    steps = with_home([s for s in body.get("steps", []) if s in RUN_STEPS])
    if not [s for s in steps if s != "home"]:
        raise RobotError("실행할 단계를 고르세요 (2. 실행)")
    slow = bool(body.get("slow"))
    missing = CupArm(ui.bot, ui.cfg, slow=slow).missing_poses(needed_poses(steps))
    if missing and ui.real:
        raise RobotError(f"아직 저장하지 않은 자세: {', '.join(missing)}")
    cfg = _auto_cfg()
    url = str(body.get("url") or cfg["url"]).strip()
    delay = max(0.0, min(5.0, float(body.get("delay", cfg["delay"]))))
    try:
        _vision_get(url)
    except Exception as e:
        raise RobotError(f"비전에 연결할 수 없어요: {url} ({e})")
    AUTO_FILE.write_text(json.dumps({"url": url, "delay": delay}, ensure_ascii=False), encoding="utf-8")
    _AUTO.update(on=True, steps=steps, slow=slow, done=0, msg="", status="-", phase="컵 기다림")
    _AUTO["stop"].clear()
    threading.Thread(target=_auto_loop, args=(ui, url, delay), daemon=True).start()
    return f"비전 자동 실행 시작 ({' → '.join(steps)})"


_orig_cmd4 = ArmUI.cmd


def _cmd_with_auto(self, name, body):
    body = body or {}
    if name == "auto_start":
        return auto_start(self, body)
    if name in ("auto_stop", "stop", "disconnect"):
        if _AUTO["on"]:
            _AUTO["stop"].set()
            self.note("[자동] 자동 실행을 끕니다")
        if name == "auto_stop":
            return "자동 실행 멈춤"
    if name == "run":                    # 「고른 단계 실행」도 버리기 뒤에는 대기 자세로
        body = {**body, "steps": with_home(list(body.get("steps", [])))}
    return _orig_cmd4(self, name, body)


ArmUI.cmd = _cmd_with_auto

_orig_state4 = ArmUI.state


def _state_with_auto(self):
    d = _orig_state4(self)
    cfg = _auto_cfg()
    d["auto"] = {"on": _AUTO["on"], "steps": _AUTO["steps"], "done": _AUTO["done"], "vision": _AUTO["status"],
                 "phase": _AUTO["phase"], "msg": _AUTO["msg"], "url": cfg["url"], "delay": cfg["delay"]}
    return d


ArmUI.state = _state_with_auto
# ===== 비전 자동 실행 끝 =====


# ===== 두 팔 캘리브레이션 (추가, 2026-12-07) =====
# 리드암 따라하기가 "시작한 순간 대비 움직인 양"이라, 시작 자세가 한계 근처면 바로 한계에 걸리고
# 관절 방향이 반대면 거꾸로 간다. 그래서 두 팔을 같은 자세(기준 자세)로 한 번 맞춰 기록해 두고,
# 따라하기는 "기준 자세에서 리드암이 움직인 만큼(같은 각도) 로봇팔도 기준 자세에서 움직인다"로 바꾼다.
# 로봇팔 가동범위(data/calibration.json min/max)도 이때 다시 잴 수 있다 (자세를 전부 다시 티칭할 때만).
import shutil as _cal_shutil

LEADER_CAL_FILE = DATA_DIR / "leader_calibration.json"   # 기준 자세·방향 (재시작해도 남음)
CAL_JOINTS = (1, 2, 3, 4, 5, 6)
CAL_RANGE_JOINTS = (1, 2, 3, 4)   # 로봇팔 가동범위를 다시 재는 관절. 손목 회전(5)은 한 바퀴 그대로, 그리퍼(6)는 % 값(#72)이 바뀌므로 안 잰다
CAL_MARGIN = 20                   # 잰 끝에서 이만큼(틱, 약 1.8°) 안쪽까지만 쓴다 — 기계 끝에 대고 밀지 않게
CAL_MIN_SPAN = 600                # 이보다 좁게 움직였으면(약 53°) 끝까지 안 움직인 것으로 보고 저장하지 않는다
CAL_MAX_JUMP_TICKS = 340          # 따라하기 시작 때 두 팔 차이가 이보다 크면(약 30°) 거절 — 갑자기 크게 움직이지 않게
CAL_HZ = 20
_CAL = {"active": False, "f": {}, "l": {}, "mid": None, "now_f": {}, "now_l": {}}


def _tick_deg(t) -> float:
    return round(t * 360 / 4096, 1)


def load_leader_cal():
    try:
        d = json.loads(LEADER_CAL_FILE.read_text(encoding="utf-8"))
        if d.get("follower_mid") and d.get("leader_mid"):
            return d
    except (OSError, ValueError):
        pass
    return None


def _save_leader_cal(d: dict) -> None:
    tmp = LEADER_CAL_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(LEADER_CAL_FILE)


def _cal_loop(ui) -> None:
    try:
        while _CAL["active"] and not ui.cancel.is_set():
            f = ui.bot.positions()
            l = ui.leader.get_all_positions()
            _CAL["now_f"], _CAL["now_l"] = f, l
            for side, cur in (("f", f), ("l", l)):
                for s in CAL_JOINTS:
                    v = cur.get(s)
                    if v is None:
                        continue
                    lo, hi = _CAL[side].get(s, (v, v))
                    _CAL[side][s] = (min(lo, v), max(hi, v))
            time.sleep(1 / CAL_HZ)
    except Exception as e:
        ui.note(f"캘리브레이션 읽기 오류로 멈춤: {e}")
    finally:
        if _CAL["active"]:
            _CAL["active"] = False
            ui.note("=== 캘리브레이션 끝 (저장 안 함) ===")
        ui.cancel.clear()
        ui.busy = None


def _cal_start(ui) -> str:
    if ui.bot is None:
        raise RobotError("팔이 연결돼 있지 않습니다. 위의 「팔 연결」을 먼저 누르세요")
    if ui.leader is None:
        raise RobotError("리드암이 연결돼 있지 않습니다")
    if ui.busy:
        raise RobotError(f"'{ui.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
    ui.bot.torque(False)
    _CAL.update(active=True, f={}, l={}, mid=None, now_f={}, now_l={})
    ui.cancel.clear()
    ui.busy = "캘리브레이션"
    threading.Thread(target=_cal_loop, args=(ui,), daemon=True).start()
    ui.note("=== 캘리브레이션 시작 — 로봇팔 토크를 껐습니다. 팔을 손으로 받쳐 주세요 ===")
    return "캘리브레이션 시작"


def _cal_mid(ui) -> str:
    if not _CAL["active"]:
        raise RobotError("먼저 「캘리브레이션 시작」을 누르세요")
    f, l = ui.bot.positions(), ui.leader.get_all_positions()
    miss = [JOINT_KO[s] for s in CAL_JOINTS if f.get(s) is None or l.get(s) is None]
    if miss:
        raise RobotError("응답하지 않는 관절이 있습니다: " + ", ".join(miss))
    _CAL["mid"] = {"f": {s: f[s] for s in CAL_JOINTS}, "l": {s: l[s] for s in CAL_JOINTS}}
    ui.note("기준 자세 기록: 두 팔이 지금 같은 자세라고 보고 기준으로 삼습니다")
    return "기준 자세 기록"


def _cal_save(ui, body: dict) -> str:
    if not _CAL["active"]:
        raise RobotError("먼저 「캘리브레이션 시작」을 누르세요")
    if not _CAL["mid"]:
        raise RobotError("먼저 두 팔을 같은 자세로 맞추고 「기준 자세 기록」을 누르세요")
    old = load_leader_cal() or {}
    inv = {str(s): bool((old.get("invert") or {}).get(str(s))) for s in CAL_JOINTS}
    msgs = []
    if body.get("ranges"):
        short = []
        new = {}
        for s in CAL_RANGE_JOINTS:
            lo, hi = _CAL["f"].get(s, (0, 0))
            if hi - lo < CAL_MIN_SPAN:
                short.append(f"{JOINT_KO[s]} {_tick_deg(hi - lo)}°")
            else:
                new[s] = (lo + CAL_MARGIN, hi - CAL_MARGIN)
        if short:
            raise RobotError("로봇팔을 끝까지 움직이지 않은 관절이 있어 저장하지 않았습니다: " + ", ".join(short)
                             + " — 각 관절을 양쪽 끝까지 천천히 움직인 뒤 다시 저장하세요")
        cal_file = DATA_DIR / "calibration.json"
        cal = json.loads(cal_file.read_text(encoding="utf-8"))
        backup = cal_file.with_name(f"calibration.json.bak-{time.strftime('%m%d-%H%M%S')}")
        _cal_shutil.copy2(cal_file, backup)
        for s, (lo, hi) in new.items():
            cal["joints"][str(s)]["min"], cal["joints"][str(s)]["max"] = int(lo), int(hi)
            JOINT_LIMITS[s]["min"], JOINT_LIMITS[s]["max"] = int(lo), int(hi)   # 다시 켜지 않아도 바로 쓰게
        cal["source"] = f"arm_ui 두 팔 캘리브레이션 ({time.strftime('%Y-%m-%d %H:%M')}), 이전: {cal.get('source', '')}"[:300]
        cal_file.write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")
        msgs.append(f"로봇팔 가동범위 저장 (이전 값: {backup.name}) — 저장된 자세는 새 범위 기준이라 다시 티칭하세요")
    _save_leader_cal({
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "follower_mid": {str(s): v for s, v in _CAL["mid"]["f"].items()},
        "leader_mid": {str(s): v for s, v in _CAL["mid"]["l"].items()},
        "leader_range": {str(s): list(v) for s, v in _CAL["l"].items()},
        "follower_range": {str(s): list(v) for s, v in _CAL["f"].items()},
        "invert": inv,
    })
    msgs.insert(0, "기준 자세 저장 — 이제 따라하기는 이 기준으로 같은 각도를 따라 합니다")
    _CAL["active"] = False
    ui.cancel.set()                   # 읽기 반복 끝내기 (끝나면 busy 를 푼다)
    for m in msgs:
        ui.note(m)
    return " / ".join(msgs)


def _cal_invert(ui, body: dict) -> str:
    d = load_leader_cal()
    if not d:
        raise RobotError("저장된 기준 자세가 없습니다. 캘리브레이션부터 하세요")
    s = int(body["joint"])
    if s not in CAL_JOINTS:
        raise RobotError(f"관절 번호는 1~6: {s}")
    d.setdefault("invert", {})[str(s)] = bool(body.get("on"))
    _save_leader_cal(d)
    msg = f"{JOINT_KO[s]} 방향 {'반대로' if body.get('on') else '그대로'} (다음 「따라하기 시작」부터)"
    ui.note(msg)
    return msg


def _cal_goal(cal: dict, now: dict) -> dict:
    """리드암 지금 위치 → 로봇팔 목표 (기준 자세에서 같은 각도만큼). 그리퍼 제외"""
    goal = {}
    for s in FOLLOW_JOINTS:
        lm, fm, v = cal["leader_mid"].get(str(s)), cal["follower_mid"].get(str(s)), now.get(s)
        if lm is None or fm is None or v is None:
            continue
        d = wrap_delta(v, lm)
        goal[s] = fm - d if (cal.get("invert") or {}).get(str(s)) else fm + d
    return goal


_orig_follow_cal = ArmUI._follow


def _follow_with_cal(self) -> str:
    cal = load_leader_cal()
    if not cal:
        return _orig_follow_cal(self)          # 캘리브레이션 전에는 예전 방식 (시작 순간 대비)
    if self.leader is None:
        raise RobotError("리드암이 연결돼 있지 않습니다")
    l0 = self.leader.get_all_positions()
    if any(l0.get(s) is None for s in FOLLOW_JOINTS):
        raise RobotError(f"리드암 관절이 응답하지 않습니다: {l0}")
    f_now = self.bot.positions()
    first = _cal_goal(cal, l0)
    far = [f"{JOINT_KO[s]} {_tick_deg(abs(self.bot._clamp(s, g) - f_now[s]))}°" for s, g in first.items()
           if f_now.get(s) is not None and abs(self.bot._clamp(s, g) - f_now[s]) > CAL_MAX_JUMP_TICKS]
    if far:
        raise RobotError("리드암과 로봇팔 자세가 많이 달라 시작하지 않았습니다: " + ", ".join(far)
                         + " — 리드암을 로봇팔과 비슷한 자세로 옮긴 뒤 다시 시작하세요")
    self.bot.torque(True)
    lim6 = JOINT_LIMITS.get(6)
    a = position_from_fraction(float(self.cfg["gripper"]["hold"]) / 100, lim6)
    b = position_from_fraction(GRIP_OPEN_MAX_PCT / 100, lim6)
    grip_lo, grip_hi = min(a, b), max(a, b)
    g_inv = bool((cal.get("invert") or {}).get("6"))
    lg, fg = cal["leader_mid"].get("6"), cal["follower_mid"].get("6")
    self.cancel.clear()
    self.busy, self.following = "리드암 따라하기", True

    def loop():
        self.note("=== 리드암 따라하기 시작 (기준 자세 방식) — 같은 각도로 따라 합니다 ===")
        limited: set = set()
        try:
            while not self.cancel.is_set():
                t0 = time.time()
                now = self.leader.get_all_positions()
                goal = _cal_goal(cal, now)
                hit = {s for s, g in goal.items() if self.bot._clamp(s, g) != g}
                if hit - limited:
                    self.note("한계에 닿아 거기서 멈춤: " + ", ".join(JOINT_KO[s] for s in sorted(hit - limited)))
                limited = hit
                if now.get(6) is not None and lg is not None and fg is not None:
                    d = wrap_delta(now[6], lg)
                    goal[6] = min(max(fg - d if g_inv else fg + d, grip_lo), grip_hi)
                self.bot._move_positions(goal, FOLLOW_SPEED)
                time.sleep(max(0.0, 1 / FOLLOW_HZ - (time.time() - t0)))
        except Exception as e:
            self.note(f"따라하기 오류로 멈춤: {e}")
        finally:
            self.cancel.clear()
            self.busy, self.following = None, False
            self.note("=== 리드암 따라하기 멈춤 — 로봇팔은 그 자리에서 버팁니다 ===")

    threading.Thread(target=loop, daemon=True).start()
    return "따라하기 시작 (기준 자세 방식)"


ArmUI._follow = _follow_with_cal

_orig_cmd_cal = ArmUI.cmd


def _cmd_with_cal(self, name, body):
    if name == "cal_start":
        return _cal_start(self)
    if name == "cal_mid":
        return _cal_mid(self)
    if name == "cal_save":
        return _cal_save(self, body or {})
    if name == "cal_cancel":
        if _CAL["active"]:
            _CAL["active"] = False
            self.cancel.set()
            self.note("=== 캘리브레이션 취소 (저장 안 함) ===")
        return "캘리브레이션 취소"
    if name == "cal_invert":
        return _cal_invert(self, body or {})
    if name == "cal_reset":
        if LEADER_CAL_FILE.exists():
            LEADER_CAL_FILE.replace(LEADER_CAL_FILE.with_name(f"leader_calibration.json.bak-{time.strftime('%m%d-%H%M%S')}"))
        self.note("기준 자세 지움 — 따라하기는 예전 방식(시작 순간 대비)으로 돌아갑니다")
        return "기준 자세 지움"
    if name == "stop" and _CAL["active"]:
        _CAL["active"] = False
    return _orig_cmd_cal(self, name, body)


ArmUI.cmd = _cmd_with_cal

_orig_state_cal = ArmUI.state


def _state_with_cal(self):
    d = _orig_state_cal(self)
    try:
        cal = load_leader_cal()
        rows = []
        mid = _CAL["mid"]
        inv = (cal or {}).get("invert") or {}
        for s in CAL_JOINTS:
            nf, nl = _CAL["now_f"].get(s), _CAL["now_l"].get(s)
            fr, lr = _CAL["f"].get(s), _CAL["l"].get(s)
            diff = None
            if mid and nf is not None and nl is not None:
                dl = wrap_delta(nl, mid["l"][s])
                diff = _tick_deg(wrap_delta(nf, mid["f"][s]) - (-dl if inv.get(str(s)) else dl))
            rows.append({"id": s, "name": JOINT_KO[s],
                         "f_span": _tick_deg(fr[1] - fr[0]) if fr else None,
                         "l_span": _tick_deg(lr[1] - lr[0]) if lr else None,
                         "diff": diff, "range": s in CAL_RANGE_JOINTS, "invert": bool(inv.get(str(s)))})
        d["calib"] = {"active": _CAL["active"], "mid_set": bool(mid), "saved": bool(cal),
                      "saved_at": (cal or {}).get("created"), "rows": rows, "min_span": _tick_deg(CAL_MIN_SPAN)}
    except Exception as e:
        d["calib"] = {"error": str(e)}
    return d


ArmUI.state = _state_with_cal
# ===== 두 팔 캘리브레이션 끝 =====


# ===== 자세 추가·삭제 (추가, 2026-12-07) =====
# 단계(pick·lid·pour·drop)마다 지나가는 자세 목록을 화면에서 늘리거나 줄인다. data/step_sequence.json 에 남는다.
# 그리퍼 동작은 정해진 자세에 붙어 있다: grip_cup 뒤에 잡기, paper_bin 뒤에 놓기, pour_tilt 에서 쏟는 시간만큼 기다림.
# 그래서 이 네 자세와 home 은 지울 수 없다. 지운 자세의 값은 poses.json 에 그대로 남는다 (다시 추가하면 되살아남).
import re as _seq_re

SEQ_FILE = DATA_DIR / "step_sequence.json"
SEQ_STEPS = ("pick", "lid", "pour", "drop")
SEQ_PROTECTED = {"home", "grip_cup", "pour_tilt", "paper_bin"}
SEQ_DEFAULT = {s: list(STEP_POSES[s]) for s in SEQ_STEPS}
SEQ_FIRST = "__first__"            # 자세 추가 위치 「맨 앞에」 (#149). 화면 arm_ui.html seqAfterOpts 와 같은 값
_SEQ_NAME = _seq_re.compile(r"^[\w가-힣-]{1,40}$")


def _seq_load() -> dict:
    seq = {s: list(v) for s, v in SEQ_DEFAULT.items()}
    try:
        raw = json.loads(SEQ_FILE.read_text(encoding="utf-8"))
        for s in SEQ_STEPS:
            if isinstance(raw.get(s), list) and all(isinstance(k, str) for k in raw[s]):
                seq[s] = raw[s]
    except (OSError, ValueError, AttributeError):
        pass
    return seq


def _seq_apply(ui, seq: dict) -> None:
    """실행·화면이 보는 STEP_POSES 와 자세 이름표(cfg poses)에 반영"""
    for s in SEQ_STEPS:
        STEP_POSES[s] = list(seq[s])
        for k in seq[s]:
            ui.cfg["poses"].setdefault(k, k)    # 새 자세는 key 와 저장 이름이 같다


def _seq_save(ui, seq: dict) -> None:
    tmp = SEQ_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(seq, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(SEQ_FILE)
    _seq_apply(ui, seq)


def _step_pick(self) -> None:
    seq = STEP_POSES["pick"]
    look = self.pick_off.look_pose
    if self.pick_off.enabled and look not in seq:
        raise RobotError(f"컵 위치 보정(#111)을 켰는데 pick 순서에 '{look}' 가 없습니다 — 팔캠으로 볼 자리가 없어 멈춥니다")
    if self.offset.enabled:                     # IK 방식 (#167)
        if self.pick_off.enabled:
            raise RobotError("컵 위치 보정이 두 방식(티칭 보간·IK) 모두 켜져 있어 멈춥니다. 하나만 켜세요")
        if self.offset.look_pose not in seq:
            raise RobotError(f"컵 위치 보정(IK)을 켰는데 pick 순서에 '{self.offset.look_pose}' 가 없습니다 — 팔캠으로 볼 자리가 없어 멈춥니다")
    try:
        self.grip("open")
        holding = False
        for k in seq:
            self.go(k, speed=self.speed_carry if holding else None)
            if k == look:
                self.locate_cup()               # 팔캠으로 컵 위치 차이 보기 (#111, pick_offset 을 켰을 때만)
            if k == "grip_cup":
                self.grip("hold")
                holding = True
    finally:
        self.pick_dx = None                     # 다음 컵은 다시 본다


def _step_lid(self) -> None:
    seq = STEP_POSES["lid"]
    # hook_ready(걸쇠 옆)까지는 컵 든 속도, 그 뒤는 걸쇠 속도. hook_ready 가 없으면 첫 자세까지.
    # 맨 앞에 자세를 넣어도(#149) hook_ready 가 걸쇠 속도로 느려지지 않게 한다
    carry_until = seq.index("hook_ready") if "hook_ready" in seq else 0
    for i, k in enumerate(seq):
        self.go(k, speed=self.speed_carry if i <= carry_until else self.speed_hook)
    time.sleep(self.cfg["wait"]["lid_drop_sec"])


def _step_pour(self) -> None:
    seq = STEP_POSES["pour"]
    for k in seq:
        self.go(k, speed=self.speed_carry)
        if k == "pour_tilt":
            time.sleep(self.cfg["wait"]["pour_sec"])
    back = "pour_ready" if "pour_ready" in seq else (seq[0] if seq else None)
    if back and seq[-1] != back:
        self.go(back)                           # pour_ready 로 돌아와 컵을 세운다. 맨 앞에 자세를 넣어도(#149) 같은 자리


def _step_drop(self) -> None:
    for k in STEP_POSES["drop"]:
        self.go(k)
        if k == "paper_bin":
            self.grip("release")


for _s, _fn in (("pick", _step_pick), ("lid", _step_lid), ("pour", _step_pour), ("drop", _step_drop)):
    STEPS[_s] = _fn

_orig_init_seq = ArmUI.__init__


def _init_with_seq(self, *a, **k):
    _orig_init_seq(self, *a, **k)
    _seq_apply(self, _seq_load())


ArmUI.__init__ = _init_with_seq


def _seq_cmd(ui, name: str, body: dict) -> str:
    if ui.busy and not ui.following:
        raise RobotError(f"'{ui.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
    seq = _seq_load()
    if name == "seq_add":
        key = str(body.get("name") or "").strip()
        step = str(body.get("step") or "")
        after = str(body.get("after") or "")
        if step not in SEQ_STEPS:
            raise RobotError(f"단계는 {', '.join(SEQ_STEPS)} 중 하나: {step}")
        if not _SEQ_NAME.match(key):
            raise RobotError("자세 이름은 글자·숫자·_·- 로 40자까지 (띄어쓰기 안 됨)")
        if key == "home" or key in seq[step]:
            raise RobotError(f"'{key}' 는 이미 이 단계에 있습니다")
        if any(key in seq[s] for s in SEQ_STEPS):
            raise RobotError(f"'{key}' 는 다른 단계에 이미 있습니다. 다른 이름을 쓰세요")
        lst = seq[step]
        if after == SEQ_FIRST:
            pos, where = 0, "맨 앞"
        elif after in lst:
            pos, where = lst.index(after) + 1, f"{after} 다음"
        else:
            pos, where = len(lst), "맨 끝"
        lst.insert(pos, key)
        _seq_save(ui, seq)
        msg = f"자세 추가: {step} 단계 {where}에 '{key}' — 이제 「지금 자세 저장」으로 티칭하세요"
    elif name == "seq_delete":
        keys = [str(k) for k in (body.get("keys") or [])]
        if not keys:
            raise RobotError("지울 자세를 체크하세요")
        bad = [k for k in keys if k in SEQ_PROTECTED]
        if bad:
            raise RobotError(f"{', '.join(bad)} 는 그리퍼·쏟기 동작이 붙어 있어 지울 수 없습니다")
        gone = []
        for s in SEQ_STEPS:
            for k in keys:
                if k in seq[s]:
                    seq[s].remove(k)
                    gone.append(k)
        if not gone:
            raise RobotError("목록에 없는 자세입니다")
        _seq_save(ui, seq)
        msg = f"자세 삭제: {', '.join(gone)} (값은 poses.json 에 남겨 둠)"
    else:   # seq_reset
        _seq_save(ui, {s: list(v) for s, v in SEQ_DEFAULT.items()})
        msg = "자세 목록을 처음(기본)으로 되돌림"
    ui.note(msg)
    return msg


_orig_cmd_seq = ArmUI.cmd


def _cmd_with_seq(self, name, body):
    if name in ("seq_add", "seq_delete", "seq_reset"):
        return _seq_cmd(self, name, body or {})
    return _orig_cmd_seq(self, name, body)


ArmUI.cmd = _cmd_with_seq

_orig_state_seq = ArmUI.state


def _state_with_seq(self):
    d = _orig_state_seq(self)
    d["seq"] = {"steps": list(SEQ_STEPS), "protected": sorted(SEQ_PROTECTED),
                "custom": SEQ_FILE.exists(), "lists": {s: STEP_POSES[s] for s in SEQ_STEPS}}
    return d


ArmUI.state = _state_with_seq
# ===== 자세 추가·삭제 끝 =====



# ===== 세트 자세 관절각 편집 (추가, 2026-12-09) =====
# 「자세 세트」에서 고른 세트의 자세마다 관절 각도(°, 패널 각도 기준)를 직접 고쳐 저장한다.
# - 고친 관절만 다시 계산하고, 손대지 않은 관절 값은 파일에 있던 그대로 둔다
# - 기본은 새 이름으로 저장. 같은 세트에 덮어쓰면 그 전에 <세트>.json.bak-edit-<시각> 으로 남긴다
# - 지금 쓰는 자세(data/poses.json)는 바꾸지 않는다 → 고친 세트를 「불러오기」 해야 실제 동작에 반영된다
# - 실제 이동은 calibration.json 가동범위로 잘린다 (어깨 안전 한계는 #81·#102 에서 없앰)
# Pi ~/arm-test 에서 만든 것을 저장소로 옮김 (#130)
PROTECTED_SETS = {"새시도4_2단계_후크_개선_"}   # 덮어쓰기 금지 (2026-12-08 C: 완벽한 세트, 복사만)
EDIT_DEG_RANGE = (-200.0, 200.0)              # 입력 오타 막기용. 실제 이동은 가동범위·안전 한계로 다시 잘린다


def _set_path(raw) -> Path:
    path = _sets_dir() / f"{_set_name(raw)}.json"
    if not path.exists():
        raise ValueError(f"'{path.stem}' 세트가 없어요")
    return path


def _entry_raw(entry: dict) -> dict:
    return R._decode(entry.get("positions"), entry.get("format") == R.POSE_FORMAT)


def set_detail(raw_name) -> dict:
    """세트 안 자세들의 관절 각도 {name, poses:[{name, timestamp, edited, deg:{id: 도}}]}"""
    path = _set_path(raw_name)
    data = json.loads(path.read_text(encoding="utf-8"))
    poses = []
    for name, entry in data.items():
        raw = _entry_raw(entry)
        poses.append({"name": name, "timestamp": entry.get("timestamp"), "edited": entry.get("edited"),
                      "deg": {str(sid): (None if raw.get(sid) is None else round(R.pos_to_deg(raw[sid]), 1))
                              for sid in JOINT_IDS}})
    return {"name": path.stem, "protected": path.stem in PROTECTED_SETS, "poses": poses}


def set_edit_save(body: dict) -> str:
    """body = {name: 원래 세트, changes: {자세: {관절 id: 도}}, save_as: 새 이름(없으면 덮어쓰기)}"""
    src = _set_path(body.get("name"))
    changes = body.get("changes") or {}
    if not changes:
        raise ValueError("바꾼 값이 없어요")
    data = json.loads(src.read_text(encoding="utf-8"))
    count = 0
    for pose, joints in changes.items():
        if pose not in data:
            raise ValueError(f"'{pose}' 자세가 세트에 없어요")
        entry = dict(data[pose])
        normalized = entry.get("format") == R.POSE_FORMAT
        positions = dict(entry.get("positions") or {})
        raw = _entry_raw(entry)
        for sid_s, deg in (joints or {}).items():
            sid = int(sid_s)
            if sid not in JOINT_IDS:
                raise ValueError(f"관절 번호 {sid_s} 를 몰라요")
            deg = float(deg)
            if not EDIT_DEG_RANGE[0] <= deg <= EDIT_DEG_RANGE[1]:
                raise ValueError(f"{pose} 관절 {sid}: {deg}° 는 너무 커요")
            pos = R.deg_to_pos(deg)
            raw[sid] = pos
            positions[str(sid)] = (R._encode({sid: pos})[str(sid)] if normalized else pos)
            count += 1
        entry["positions"] = positions
        entry["edited"] = time.strftime("%Y-%m-%d %H:%M:%S")
        data[pose] = entry
    save_as = str(body.get("save_as") or "").strip()
    if save_as:
        dst = _sets_dir() / f"{_set_name(save_as)}.json"
        if dst.exists() and not body.get("overwrite"):
            raise ValueError(f"'{dst.stem}' 세트가 이미 있어요. 다른 이름을 쓰거나 덮어쓰기를 체크하세요")
    else:
        dst = src
    if dst.stem in PROTECTED_SETS:
        raise ValueError(f"'{dst.stem}' 세트는 보호돼 있어 덮어쓰지 않아요. 새 이름으로 저장하세요")
    if dst.exists():
        backup = dst.with_name(f"{dst.name}.bak-edit-{time.strftime('%m%d-%H%M%S')}")
        backup.write_text(dst.read_text(encoding="utf-8"), encoding="utf-8")
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return (f"세트 '{dst.stem}' 저장: {len(changes)}개 자세 · 관절 {count}개 고침"
            + ("" if dst == src else f" ('{src.stem}' 은 그대로)")
            + ". 지금 동작에 쓰려면 이 세트를 「불러오기」 하세요")


_orig_cmd_setedit = ArmUI.cmd


def _cmd_with_set_edit(self, name, body):
    if name == "set_detail":
        return set_detail((body or {}).get("name"))     # 응답 msg 에 표 데이터를 그대로 담는다
    if name == "set_edit_save":
        msg = set_edit_save(body or {})
        try:
            self.note(msg)
        except Exception:
            pass
        return msg
    return _orig_cmd_setedit(self, name, body)


ArmUI.cmd = _cmd_with_set_edit
# ===== 세트 자세 관절각 편집 끝 =====


# ===== 컵 무게 보정 (추가, 2026-12-09) =====
# lift_cup 에서 무게만 재고, 무거운 컵이면 hook_ready 도착 뒤 처진 관절만 맞춘다 (weight_comp.py, 12/9). 여기는 패널 명령·상태만
from weight_comp import WeightComp

WEIGHT_CMDS = ("weight_calibrate", "weight_try", "weight_feedback", "weight_reset")


def _weight_calibrate(ui, wc: WeightComp) -> str:
    """빈 컵을 잡은 채 measure_pose(lift_cup)로 티칭값 그대로 가서 영점을 잰다"""
    wc._need()
    if ui.bot is None:
        raise RobotError("팔이 연결돼 있지 않습니다")
    key = wc.measure_pose
    name = ui.cfg["poses"].get(key, key)
    target = ui.bot.poses().get(name, {}).get("angles")
    if not target:
        raise RobotError(f"'{name}' 자세가 아직 없습니다")

    def work(arm):
        wc.clear()
        arm.bot.go_pose(name, speed=arm.speed_carry, wait=False)
        arm._wait_arrived(name, arm._move_timeout(target, arm.speed_carry))
        wc.calibrate_empty(arm, target)           # 결과는 arm 로그로 화면 기록에 남는다

    ui._start(f"빈 컵 영점 ({name})", work, [], slow=False)
    return f"빈 컵 영점: {name} 로 가서 잽니다"


def _weight_cmd(ui, name: str, body: dict) -> str:
    wc = WeightComp.shared(ui.cfg)
    if name == "weight_calibrate":
        if ui.busy:
            raise RobotError(f"'{ui.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
        return _weight_calibrate(ui, wc)
    try:
        if name == "weight_try":
            msg = wc.set_try(body.get("deg"))
        elif name == "weight_feedback":
            msg = wc.feedback(bool(body.get("success")))
        else:
            msg = wc.reset()
    except (RuntimeError, ValueError) as e:
        raise RobotError(str(e)) from None
    ui.note(msg)
    return msg


_orig_cmd_weight = ArmUI.cmd


def _cmd_with_weight(self, name, body):
    if name in WEIGHT_CMDS:
        return _weight_cmd(self, name, body or {})
    if name == "record" and self.last_run:
        last = WeightComp.shared(self.cfg).last
        if last:      # 결과 기록에 이번 컵 무게·보정각을 함께 남긴다
            self.last_run = {**self.last_run, "weight_w": last["w"], "weight_deg": last["applied_deg"]}
    return _orig_cmd_weight(self, name, body)


ArmUI.cmd = _cmd_with_weight

_orig_state_weight = ArmUI.state


def _state_with_weight(self):
    d = _orig_state_weight(self)
    d["weight"] = WeightComp.shared(self.cfg).state()
    d["pick_offset"] = PickOffset(self.cfg).state()      # 팔캠 위치 보정 (#111) 켜짐 여부·마지막 결과
    return d


ArmUI.state = _state_with_weight
# ===== 컵 무게 보정 끝 =====


# ===== 벨트 연결 감시 (#165) =====
# 원격(HTTP /api/belt_set)으로 켠 벨트는, 켠 쪽(주소 + User-Agent)이 belt_watchdog_sec 동안 요청을 하나도 보내지
# 않으면 Pi 가 스스로 끈다. 노트북 콘솔은 1초마다 /api/state 를 묻으므로(main/console/server.py PI_POLL_SEC),
# 콘솔이 죽거나 와이파이가 끊기면 몇 초 안에 벨트가 멈춘다.
# 이 화면의 「비전 자동 실행」처럼 Pi 안에서 켠 벨트는 감시하지 않는다 (요청을 보낸 쪽이 없다).
BELT_WATCHDOG_DEFAULT_SEC = 5.0     # config.yaml belt_watchdog_sec 가 없을 때
BELT_WATCHDOG_TICK_SEC = 0.5        # 감시 간격
_REQ = threading.local()            # 지금 처리 중인 HTTP 요청을 보낸 쪽 (belt_set 안에서 알려고)
_WATCH = {"owner": None, "seen": 0.0, "stops": 0, "last": None}
_WATCH_LOCK = threading.Lock()


def belt_watchdog_sec(cfg) -> float:
    """0 이면 감시하지 않는다"""
    try:
        return max(0.0, float((cfg or {}).get("belt_watchdog_sec", BELT_WATCHDOG_DEFAULT_SEC)))
    except (TypeError, ValueError):
        return BELT_WATCHDOG_DEFAULT_SEC


def _client_key(handler) -> str:
    ip = handler.client_address[0] if handler.client_address else "?"
    return f"{ip} {handler.headers.get('User-Agent') or ''}".strip()


_belt_set_plain = belt_set
_belt_release_plain = belt_release


def belt_set(on: bool) -> str:  # noqa: F811 — 감시를 붙여 바꿔 끼운다 (명령·자동 실행 모두 이 이름을 부른다)
    msg = _belt_set_plain(on)
    key = getattr(_REQ, "key", None)
    with _WATCH_LOCK:
        if on and key:                       # 원격으로 켬 → 켠 쪽을 지켜본다
            _WATCH["owner"], _WATCH["seen"] = key, time.monotonic()
        else:                                # 끔, 또는 Pi 안에서 켬 → 감시 안 함
            _WATCH["owner"] = None
    return msg


def belt_release() -> None:  # noqa: F811
    _belt_release_plain()
    with _WATCH_LOCK:
        _WATCH["owner"] = None


def belt_watchdog_check(ui, now: float | None = None) -> str | None:
    """한 번 살펴보고, 벨트를 껐으면 그 이유를 돌려준다"""
    limit = belt_watchdog_sec(ui.cfg)
    if limit <= 0:
        return None
    with _WATCH_LOCK:
        owner, seen = _WATCH["owner"], _WATCH["seen"]
    dev = _BELT["dev"]
    if owner is None or dev is None or not getattr(dev, "on", False):
        return None
    idle = (time.monotonic() if now is None else now) - seen
    if idle < limit:
        return None
    who = owner.split(" ", 1)[0]
    try:
        belt_set(False)                      # 요청 밖(감시 스레드)에서 부르므로 감시도 풀린다
        why = f"벨트 자동 정지: 벨트를 켠 쪽({who})에서 {idle:.0f}초 동안 연락이 없습니다 (연결 끊김·콘솔 종료)"
    except Exception as e:  # noqa: BLE001 — 끄지 못해도 같은 알림을 계속 쌓지 않는다
        with _WATCH_LOCK:
            _WATCH["owner"] = None
        why = f"벨트 자동 정지 실패 ({who}, {idle:.0f}초 연락 없음): {e}"
    with _WATCH_LOCK:
        _WATCH["stops"] += 1
        _WATCH["last"] = {"at": time.strftime("%H:%M:%S"), "msg": why}
    log.warning(why)
    ui.note(why)
    return why


def start_belt_watchdog(ui) -> threading.Thread:
    def loop():
        while True:
            time.sleep(BELT_WATCHDOG_TICK_SEC)
            try:
                belt_watchdog_check(ui)
            except Exception as e:  # noqa: BLE001 — 감시는 멈추지 않는다
                log.warning("벨트 감시 오류: %s", e)

    t = threading.Thread(target=loop, name="belt-watchdog", daemon=True)
    t.start()
    return t


_make_handler_plain = make_handler


def make_handler(ui: ArmUI):  # noqa: F811 — 요청마다 보낸 쪽을 기록한다
    Base = _make_handler_plain(ui)

    class Handler(Base):
        def _watched(self, fn):
            key = _client_key(self)
            with _WATCH_LOCK:
                if _WATCH["owner"] == key:
                    _WATCH["seen"] = time.monotonic()
            _REQ.key = key
            try:
                return fn(self)
            finally:
                _REQ.key = None

        def do_GET(self):
            return self._watched(Base.do_GET)

        def do_POST(self):
            return self._watched(Base.do_POST)

    return Handler


_orig_state_watch = ArmUI.state


def _state_with_watch(self):
    d = _orig_state_watch(self)
    with _WATCH_LOCK:
        d["belt_watch"] = {"sec": belt_watchdog_sec(self.cfg), "watching": _WATCH["owner"] is not None,
                           "stops": _WATCH["stops"], "last": _WATCH["last"]}
    return d


ArmUI.state = _state_with_watch
# ===== 벨트 연결 감시 끝 =====


# ===== 컵 위치 보정 IK 방식 (추가, #167, 12/11 C 결정) =====
# approach_grip 에 도착하면 팔캠(GET /offset)이 컵을 기준 사진과 같은 자리에 보도록 손끝을 IK 로 옮기고,
# grip_cup·lift_cup 도 그만큼 옮긴다 (pick_offset_ik.py). 이 화면에서: 켜고 끄기·팔캠 주소, 기준 사진, 축 맞추기, 보정 시험.
# 세 동작 모두 pick 순서대로 look_pose 까지 가서(컵에 부딪히지 않게) 그 자리에서 멈춘다.
from pick_offset_ik import PickOffsetIK  # noqa: E402

PICK_OFFSET_IK_CMDS = ("pick_offset_set", "pick_offset_ref", "pick_offset_calib", "pick_offset_test")


def _po_go_look(arm, po: PickOffsetIK) -> tuple[str, dict]:
    """그리퍼를 열고 pick 순서대로 look_pose 까지 간다. (자세 이름, 티칭 각도)"""
    seq = STEP_POSES["pick"]
    if po.look_pose not in seq:
        raise RobotError(f"pick 순서에 '{po.look_pose}' 가 없습니다 (config.yaml pick_offset_ik.look_pose)")
    arm.grip("open")
    for k in seq[:seq.index(po.look_pose) + 1]:
        arm.go(k)
    name = arm.cfg["poses"].get(po.look_pose, po.look_pose)
    return name, arm.bot.poses().get(name, {}).get("angles", {})


def _pick_offset_ik_cmd(ui, name: str, body: dict) -> str:
    po = PickOffsetIK.shared(ui.cfg)
    if name == "pick_offset_set":
        if body.get("enabled") and PickOffset(ui.cfg).enabled:
            raise RobotError("티칭 보간 방식(config.yaml pick_offset.enabled)이 켜져 있습니다. 그쪽을 끈 뒤 켜세요")
        try:
            msg = po.set(enabled=body.get("enabled"), url=body.get("url"))
        except ValueError as e:
            raise RobotError(str(e)) from None
        ui.note(msg)
        return msg
    if ui.bot is None:
        raise RobotError("팔이 연결돼 있지 않습니다. 위의 「팔 연결」을 먼저 누르세요")
    if ui.busy:
        raise RobotError(f"'{ui.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
    look = ui.cfg["poses"].get(po.look_pose, po.look_pose)

    if name == "pick_offset_ref":
        def work(arm):
            with po.override(False):
                _po_go_look(arm, po)
            time.sleep(max(0.5, po.settle_sec))
            r = po.save_ref()
            ui.note(f"컵 위치 기준 사진 저장: {r.get('ref') or r}")
        ui._start(f"컵 위치 기준 사진 ({look})", work, ["pick"], slow=True)
        return f"{look} 로 가서 팔캠 기준 사진을 저장합니다"

    if name == "pick_offset_calib":
        def work(arm):
            with po.override(False):
                nm, target = _po_go_look(arm, po)
            po.calibrate(arm, nm, target, arm.speed_carry)
        ui._start(f"컵 위치 축 맞추기 ({look})", work, ["pick"], slow=True)
        return f"{look} 에서 손끝을 X·Y 로 ±{po.calib_step_cm:g} cm 씩 옮겨 벨트 방향을 찾습니다"

    def work(arm):                               # pick_offset_test
        with po.override(True):
            _po_go_look(arm, po)
        L = po.last or {}
        ui.note(f"컵 위치 보정 시험: 손끝 벨트 방향 {L.get('belt_cm')} cm (X·Y {L.get('shift_cm')}), "
                f"남은 차이 {L.get('err_cm')} cm ({L.get('iters')}번 옮김)")
    ui._start(f"컵 위치 보정 시험 ({look})", work, ["pick"], slow=True)
    return f"{look} 로 가서 보정해 봅니다 (잡지는 않음)"


_orig_cmd_po = ArmUI.cmd


def _cmd_with_pick_offset_ik(self, name, body):
    if name in PICK_OFFSET_IK_CMDS:
        return _pick_offset_ik_cmd(self, name, body or {})
    return _orig_cmd_po(self, name, body)


ArmUI.cmd = _cmd_with_pick_offset_ik

_orig_state_po = ArmUI.state


def _state_with_pick_offset_ik(self):
    d = _orig_state_po(self)
    po = PickOffsetIK.shared(self.cfg)
    d["pick_offset_ik"] = {**po.state(), "in_pick": po.look_pose in STEP_POSES["pick"]}
    return d


ArmUI.state = _state_with_pick_offset_ik
# ===== 컵 위치 보정 IK 방식 끝 =====


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="로봇팔 시험 화면 (티칭·단계 실행)")
    ap.add_argument("--port", default=PI_ARM_PORT, help='팔 포트. "fake" = 가상 팔 (기본: Pi 로봇팔)')
    ap.add_argument("--leader", default=None,
                    help=f'리드암 포트. "fake" = 가상, "none" = 안 씀 (기본: 팔이 실물이면 {PI_LEADER_PORT})')
    ap.add_argument("--connect", action="store_true",
                    help="켜자마자 팔을 잡는다 (기본: 「팔 연결」 버튼을 누를 때. 가상 팔은 항상 바로 연결)")
    ap.add_argument("--web", type=int, default=WEB_PORT, help=f"웹 포트 (기본 {WEB_PORT})")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    leader = args.leader or (None if args.port == "fake" else PI_LEADER_PORT)
    ui = ArmUI(args.port, None if leader == "none" else leader, connect=False)
    logging.getLogger("arm").addHandler(LogHandler(ui))
    if args.connect or args.port == "fake":
        try:
            ui.connect()
        except RobotError as e:
            ui.note(str(e))
    else:
        ui.note("화면 켜짐. 팔은 아직 잡지 않았습니다 — 「팔 연결」을 누르세요")
    # 백그라운드(nohup)로 켜면 Ctrl+C 신호가 무시된다. kill(SIGTERM)도 Ctrl+C 와 같게 정리하고 끈다
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    start_belt_watchdog(ui)              # 원격으로 켠 벨트: 켠 쪽이 연락이 없으면 끈다 (#165)
    server = ThreadingHTTPServer(("0.0.0.0", args.web), make_handler(ui))
    print(f"브라우저: http://<이 컴퓨터 주소>:{args.web}   (끝내기: Ctrl+C)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # 끝낼 때: 팔을 받친 상태에서 끄도록 화면에 안내했다. 토크를 끄고 닫는다
        ui.cancel.set()
        if ui.bot is not None:
            try:
                ui.bot.stop()
            finally:
                ui.bot.torque(False)
                ui.bot.close()
                print("토크 끔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
