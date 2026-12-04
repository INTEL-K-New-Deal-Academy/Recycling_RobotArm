"""로봇팔 시험 화면 — 자세 저장(티칭)과 단계 실행을 브라우저 버튼으로 (#73).

PowerShell 명령 대신 버튼으로 teach.py · run_cup.py 와 같은 일을 한다.

    # Pi 에서 (팀 패널을 끈 뒤 — 팔 포트는 한 프로그램만 연다). 브라우저: http://192.168.0.114:8001
    python3 arm_ui.py
    # 노트북에서 실물 없이 화면만 확인
    python arm_ui.py --port fake

- 자세 저장: 토크를 끄고 팔을 손으로 옮긴 뒤 「지금 자세 저장」. 어깨 안전 한계를 넘으면 저장하지 않는다
- 그리퍼 버튼: 그리퍼만 토크를 켜서 열기·잡기 (티칭할 때 컵을 쥐어 두기 좋다)
- 실행: 고른 단계를 이어서 (run_cup.py --step pick,board 와 같다). 끝나면 그 자리에서 잡고 있다
- 멈춤: 그 자리에서 멈추고 다음 동작으로 가지 않는다. 토크는 켜 둔 채 (컵을 놓치지 않게)
- 미세 조정: 토크를 켠 채 관절을 0.5~5° 씩. 팔이 스스로 버티는 상태(실제 동작과 같은 부하)에서 자세를 맞춘다
  토크가 켜져 있으면 「지금 자세 저장」은 모터 목표 위치를 저장한다 — 다시 갈 때 처짐까지 같게 재현된다
- 리드암 따라하기: 리드암(손으로 움직이는 조종용 팔)을 움직인 만큼 로봇팔이 따라 한다. 시작한 순간 두 팔 자세를
  기준으로 「움직인 양」만 넘기므로 캘리브레이션이 필요 없고, 시작할 때 튀지 않는다. 멈췄다 다시 시작하면 기준을
  새로 잡는다 (리드암을 편한 자세로 옮길 때). 그리퍼도 따라 하되 hold(잡기)~92% 사이에서만 —
  리드암 그리퍼를 꽉 쥐어도 컵을 hold 보다 세게 쥐지 않는다
- 팔 연결/놓기: Pi 가 켜질 때 이 화면이 자동으로 켜지지만(arm-ui 서비스) 팔은 바로 잡지 않는다 — 팀 패널(8000)이
  팔을 쓰고 있기 때문. 「팔 연결」을 누르면 팀 패널을 잠시 멈추고 팔을 잡는다. 「팔 놓기」는 토크를 끄고 팀 패널을 다시 켠다.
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
from run_cup import STEP_POSES, STEPS, needed_poses
from soarm import Robot, RobotError
from soarm import robot as R
from soarm.driver_sdk import ADDR_GOAL_POSITION
from soarm.driver_sdk import JOINT_IDS, JOINT_LIMITS, STS3215Driver, position_from_fraction
from soarm.robot import DATA_DIR, SAFE_MAX_DEG, SAFE_MIN_DEG, safe_violations

HERE = Path(__file__).resolve().parent
PI_ARM_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3D041078-if00"   # panel.py ARM_PORT 와 같다
PI_LEADER_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3D044806-if00"  # 리드암 (2026-12-03 연결)
WEB_PORT = 8001                     # 팀 패널(8000)과 겹치지 않게
JOINT_KO = {1: "베이스", 2: "어깨", 3: "팔꿈치", 4: "손목 굽힘", 5: "손목 회전", 6: "그리퍼"}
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


def set_panel(on: bool) -> None:
    """팀 패널 켜기/끄기. 이 서비스 하나만 다룬다 (sudo 비밀번호 없이 되는 Pi 에서)"""
    r = subprocess.run(["sudo", "-n", "systemctl", "start" if on else "stop", PANEL_SERVICE],
                       capture_output=True, text=True, timeout=30)
    if r.returncode != 0:
        raise RobotError(f"팀 패널 {'켜기' if on else '멈추기'} 실패: {(r.stderr or r.stdout).strip()}")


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
        self.limit_saved = dict(SAFE_MAX_DEG)   # 안전 한계 끄기/켜기용 (켤 때 이 값으로 되돌린다)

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

    def disconnect(self, start_panel: bool = True) -> str:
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
        saved = R._load_json(R.POSES_FILE, {})
        poses = {}
        for key, name in self.cfg["poses"].items():
            e = saved.get(name)
            poses[key] = {"saved": e is not None, "time": e.get("timestamp") if e else None}
        try:
            if self.bot is None:
                raise LookupError()
            angles = self.bot.angles()
            torque = {sid: self.bot.is_locked(sid) for sid in JOINT_IDS}
            load = {sid: self.bot.driver.get_load(sid) for sid in JOINT_IDS}
            temp = {sid: self.bot.driver.get_temperature(sid) for sid in JOINT_IDS}
            grip = self.bot.gripper_percent()
            ok = True
        except Exception as e:      # 연결 전, 케이블이 빠진 경우 등
            angles, torque, grip, ok, load, temp = {}, {}, None, False, {}, {}
            if self.bot is not None:
                self.note(f"상태 읽기 실패: {e}")
        return {
            "real": self.real, "ok": ok, "busy": self.busy,
            "connected": self.bot is not None, "panel": panel_active() if self.real else None,
            "limit_on": bool(SAFE_MAX_DEG), "limit_value": self.limit_saved,
            "joints": [{"id": s, "name": JOINT_KO[s], "deg": angles.get(s), "torque": torque.get(s),
                        "load": load.get(s), "temp": temp.get(s),
                        "max": SAFE_MAX_DEG.get(s), "min": SAFE_MIN_DEG.get(s)} for s in JOINT_IDS],
            "gripper_pct": grip, "gripper_cfg": self.cfg["gripper"],
            "poses": poses, "step_poses": {s: STEP_POSES[s] for s in RUN_STEPS},
            "log": list(self.logs),
            "last_run": self.last_run, "jog_steps": JOG_STEPS,
            "leader": self.leader is not None, "following": self.following, "trials": self.trials()[-30:],
        }

    @staticmethod
    def trials() -> list[dict]:
        if not TRIALS_FILE.exists():
            return []
        rows = []
        for line in TRIALS_FILE.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        return rows

    def note(self, msg: str) -> None:
        self.logs.append(f"{time.strftime('%H:%M:%S')} {msg}")

    # ── 명령 ─────────────────────────────────────────────────────────────
    def cmd(self, name: str, body: dict) -> str:
        if name == "connect":
            return self.connect(stop_panel=bool(body.get("stop_panel")))
        if name == "disconnect":
            return self.disconnect(start_panel=bool(body.get("start_panel", True)))
        if name == "fake_leader" and isinstance(self.leader, FakeLeader):
            sid = int(body["joint"])
            self.leader.pos[sid] += round(float(body["deg"]) / 360 * 4095)
            return "ok"
        if self.bot is None:
            if name == "stop":
                return "팔이 연결돼 있지 않습니다"
            if name not in ("limit", "record"):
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
        if name == "limit":
            on = bool(body.get("on"))
            SAFE_MAX_DEG.clear()
            if on:
                SAFE_MAX_DEG.update(self.limit_saved)
            self.note("어깨 안전 한계 켬" if on else "⚠ 어깨 안전 한계 끔 — 부하·온도를 보면서 시험하세요")
            return "ok"
        if name == "follow":
            return self._follow()
        if name == "torque":
            on = bool(body.get("on"))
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
        name = self.cfg["poses"][key]
        now = self.bot.positions()
        arm_ids = [s for s in JOINT_IDS if s != 6]
        locked = all(self.bot.is_locked(s) for s in arm_ids)
        if locked:
            for sid in arm_ids:
                g = self._goal(sid)
                if g is not None:
                    now[sid] = g
        bad = safe_violations(now)
        if bad:
            raise RobotError(f"안전 한계를 넘은 자세라 저장하지 않습니다: {bad}")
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
            n = len(json.loads(p.read_text(encoding="utf-8")))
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
_SPEED = {"pct": None}    # None 이면 config.yaml 속도 그대로 (재시작하면 None)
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
    for a in ("speed_normal", "speed_carry", "speed_hook", "speed_board"):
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
            msg = "로봇팔 속도: 기본(config) 으로 (다음 실행부터)"
        else:
            pct = max(0, min(100, int(raw)))
            _SPEED["pct"] = pct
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

_orig_straight = CupArm._straight_to


def _straight_with_pose_speed(self, key, speed):
    return _orig_straight(self, key, _ps_override(self, key, speed))


CupArm._straight_to = _straight_with_pose_speed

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
                "delay": 0.8}                                  # 컵 확정 뒤 벨트를 더 돌리는 초 (2026-12-04 실기, 벨트 끝까지)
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
