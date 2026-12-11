"""로봇팔·컨베이어 동시 구동 시험 패널 (#21) — Pi 본체에서 실행한다.

    python3 panel/panel.py                       # 실물: 팔 by-id 포트(아래 ARM_PORT), 벨트 GPIO17
    python3 panel/panel.py --arm fake --belt fake   # 노트북에서 화면·흐름만 확인
    브라우저: http://<Pi IP>:8000      (끄기: Ctrl+C)

할 수 있는 것
  - 벨트 켜기 / 끄기 (GPIO17 → 릴레이)
  - 로봇팔 관절 하나씩 조금씩 움직이기, 관절별·전체 토크 켜기/끄기, 그 자리에서 멈추기
  - 상태: 모터별 응답·각도·전압·온도·부하, Pi 5V 입력 전압·저전압(throttled)·CPU 온도·메모리
  - 벨트 켜짐/꺼짐으로 나눈 기록: 모터 최저 전압, 모터 응답 없음 횟수, Pi 5V 최저 전압
    → 벨트가 돌 때 팔이 영향을 받는지 비교한다

끝낼 때 (Ctrl+C · SIGTERM): 벨트 끄기 → 'home' 자세가 저장돼 있으면 천천히 이동 → 토크 끄기.
  home 자세가 없으면 바로 토크를 끄므로 팔이 처진다 — 끄기 전에 손으로 받치거나 접힌 자세로 둔다.

점검용이다 (#127). 시연에서는 팔 시험 패널(arm/arm_ui.py, :8001)이 벨트(GPIO17)와 로봇팔 포트를 잡고,
이 패널은 부팅 때 켜지지 않아 필요할 때 손으로 켠다. 팔 포트를 여는 다른 프로그램과 같이 켜지 않는다
(팔 시험 패널의 「팔 연결」은 이 패널을 멈추고 포트를 넘겨받는다).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "arm"))

from soarm import Robot  # noqa: E402
from soarm.driver_sdk import JOINT_IDS, JOINT_NAMES  # noqa: E402

# ── 실측해서 바꿀 값 (CLAUDE.md 4.2) ─────────────────────────────────────
HTTP_PORT = 8000
# USB 를 다시 꽂으면 ttyACM0 → ttyACM1 처럼 번호가 바뀐다 (2026-11-30 실측). by-id 경로는 그대로라 이걸 쓴다
ARM_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B3D041078-if00"   # 2026-11-30 Pi(recycle-pi) 확인
RECONNECT_AFTER = 3              # 모터 6개가 모두 응답 없는 상태가 이만큼 이어지면 다시 연결 (STATUS_EVERY_SEC 단위)
BELT_PIN = 17                    # conveyor/README.md 배선 기준 (GPIO17 = 11번 핀)
JOG_STEPS_DEG = (1, 2, 5, 10)    # 화면에서 고르는 한 번 이동 각도
JOG_SPEEDS = {"느리게": 60, "보통": 200}   # 서보 속도 (틱/초). 60 = arm/config.yaml speed.test
HOME_POSE = "home"               # 끝낼 때 돌아갈 자세 (arm/data/poses.json, teach.py 로 저장)
HOME_SPEED = 60
STATUS_EVERY_SEC = 1.0           # 모터·Pi 상태를 다시 읽는 간격
LOW_MOTOR_V = 11.0               # 모터 전압이 이보다 낮으면 경고. 2026-11-30 실측 12.2~12.3V (12V 모터, 벨트 꺼짐)
LOW_PI_5V = 4.85                 # Pi 5V 입력이 이보다 낮으면 경고 (Pi 5 권장 5.1V)
# 전체 흐름 시뮬레이션: sim_sequence.json 의 자세를 이전/다음 버튼으로 한 단계씩 간다
SIM_FILE = HERE / "sim_sequence.json"
SIM_KEYS = {"base": 1, "shoulder": 2, "elbow": 3, "wrist_flex": 4, "wrist_roll": 5, "gripper": 6}
SIM_TOLERANCE_DEG = 2.0          # 목표와 이만큼 가까우면 도착으로 본다
SIM_STALL_SEC = 0.6              # 이만큼 안 움직이면 도착으로 본다 (컵을 쥔 그리퍼처럼 목표까지 못 가는 경우)
SIM_EXTRA_TIMEOUT = 4.0          # 단계 제한 시간 = 가장 많이 도는 관절 각도 / 속도 + 이 값


# ── 벨트 ────────────────────────────────────────────────────────────────
class Belt:
    """릴레이 하나로 켜고 끄기만 한다. fake=True 면 GPIO 없이 상태만 바꾼다."""

    def __init__(self, pin: int, fake: bool):
        self.fake = fake
        self.pin = pin
        self.on = False
        self.since = time.time()
        self._dev = None
        if not fake:
            from gpiozero import OutputDevice
            self._dev = OutputDevice(pin, active_high=True, initial_value=False)

    def set(self, on: bool) -> None:
        on = bool(on)
        if self._dev is not None:
            self._dev.on() if on else self._dev.off()
        if on != self.on:
            self.on, self.since = on, time.time()

    def close(self) -> None:
        self.set(False)
        if self._dev is not None:
            self._dev.close()


# ── Pi 상태 ─────────────────────────────────────────────────────────────
THROTTLE_BITS = {0: "지금 저전압", 1: "지금 주파수 제한", 2: "지금 성능 제한", 3: "지금 온도 제한",
                 16: "부팅 후 저전압 있었음", 17: "부팅 후 주파수 제한 있었음",
                 18: "부팅 후 성능 제한 있었음", 19: "부팅 후 온도 제한 있었음"}


def _sh(args: list[str]) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def pi_status() -> dict:
    out: dict = {}
    t = _read("/sys/class/thermal/thermal_zone0/temp")
    out["cpu_temp"] = round(int(t) / 1000, 1) if t.isdigit() else None
    mem = dict(re.findall(r"^(\w+):\s+(\d+)", _read("/proc/meminfo"), re.M))
    if mem:
        out["mem_total_mb"] = int(mem["MemTotal"]) // 1024
        out["mem_avail_mb"] = int(mem["MemAvailable"]) // 1024
    rss = re.search(r"VmRSS:\s+(\d+)", _read("/proc/self/status"))
    out["panel_rss_mb"] = round(int(rss.group(1)) / 1024, 1) if rss else None
    load = _read("/proc/loadavg").split()
    out["load1"] = float(load[0]) if load else None
    m = re.search(r"=([\d.]+)V", _sh(["vcgencmd", "pmic_read_adc", "EXT5V_V"]))
    out["ext5v"] = round(float(m.group(1)), 3) if m else None
    m = re.search(r"0x([0-9a-fA-F]+)", _sh(["vcgencmd", "get_throttled"]))
    if m:
        bits = int(m.group(1), 16)
        out["throttled"] = hex(bits)
        out["throttled_text"] = [txt for b, txt in THROTTLE_BITS.items() if bits & (1 << b)]
    else:
        out["throttled"], out["throttled_text"] = None, []
    return out


# ── 벨트 켜짐/꺼짐별 기록 ───────────────────────────────────────────────
def _empty_stats() -> dict:
    return {"samples": 0, "motor_min_v": None, "motor_missed": 0, "pi_min_5v": None,
            "pi_undervolt": 0}


def _min(a, b):
    return b if a is None else (a if b is None else min(a, b))


# ── 패널 본체 ───────────────────────────────────────────────────────────
class Panel:
    def __init__(self, arm_port: str, belt: Belt):
        self.arm_port = arm_port
        self.belt = belt
        self.bot: Robot | None = None
        self.arm_error = ""
        self.arm_lock = threading.Lock()      # 모터 명령·읽기는 한 번에 하나씩
        self.joints: dict = {}
        self.pi: dict = {}
        self.stats = {"belt_on": _empty_stats(), "belt_off": _empty_stats()}
        self.stats_since = time.time()
        self.log: deque = deque(maxlen=200)
        self._stop = threading.Event()
        self._dead_polls = 0
        try:
            total = len(load_sim_steps())
        except Exception as e:  # noqa: BLE001 — 파일이 잘못돼도 패널은 켠다 (누를 때 다시 읽고 에러를 보여 줌)
            total = 0
            print(f"{SIM_FILE.name} 읽기 실패: {e}", flush=True)
        # step: 마지막으로 보낸 단계 (0 = 아직 시작 안 함)
        self.sim = {"running": False, "step": 0, "total": total, "name": ""}
        self._sim_cancel = threading.Event()
        self.connect_arm()

    def note(self, msg: str) -> None:
        line = f"{datetime.now():%H:%M:%S} {msg}"
        self.log.append(line)
        print(line, flush=True)

    # 팔 연결
    def connect_arm(self, quiet: bool = False) -> None:
        """quiet=True: 연결이 안 된 채 다시 시도할 때 같은 실패 메시지를 매번 기록하지 않는다"""
        with self.arm_lock:
            if self.bot is not None:
                try:
                    self.bot.close()
                except Exception:  # noqa: BLE001 — 닫다가 실패해도 다시 연결은 해 본다
                    pass
                self.bot = None
            try:
                self.bot = Robot(self.arm_port, speed=JOG_SPEEDS["느리게"])
                self.arm_error = ""
                self.note(f"팔 연결: {self.bot}")
            except Exception as e:  # noqa: BLE001 — 화면에 보여 주고 패널은 계속 돈다
                if not (quiet and self.arm_error == str(e)):
                    self.note(f"팔 연결 실패: {e}")
                self.arm_error = str(e)

    # 상태 읽기 (백그라운드)
    def poll_loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.time()
            self.poll_once()
            self._stop.wait(max(0.1, STATUS_EVERY_SEC - (time.time() - t0)))

    def poll_once(self) -> None:
        joints = {}
        if self.bot is not None:
            with self.arm_lock:
                try:
                    joints = self.bot.status()
                except Exception as e:  # noqa: BLE001 — 시리얼이 끊겨도 패널은 계속
                    self.arm_error = f"상태 읽기 실패: {e}"
        self.joints = joints
        # USB 가 빠졌다 다시 꽂히면 열려 있던 포트는 죽는다 → 모두 응답 없음이 이어지면 다시 연다
        dead = self.bot is None or not joints or not any(j.get("online") for j in joints.values())
        self._dead_polls = self._dead_polls + 1 if dead else 0
        if self._dead_polls >= RECONNECT_AFTER:
            self._dead_polls = 0
            if self.bot is not None:
                self.note("모터 응답 없음이 이어져 팔을 다시 연결합니다")
            self.connect_arm(quiet=self.bot is None)
        self.pi = pi_status()
        s = self.stats["belt_on" if self.belt.on else "belt_off"]
        s["samples"] += 1
        if joints:
            for j in joints.values():
                if not j.get("online"):
                    s["motor_missed"] += 1
                s["motor_min_v"] = _min(s["motor_min_v"], j.get("voltage"))
        s["pi_min_5v"] = _min(s["pi_min_5v"], self.pi.get("ext5v"))
        if "지금 저전압" in self.pi.get("throttled_text", []):
            s["pi_undervolt"] += 1

    def snapshot(self) -> dict:
        return {
            "belt": {"on": self.belt.on, "since": self.belt.since, "fake": self.belt.fake},
            "arm": {"connected": self.bot is not None, "port": self.arm_port, "error": self.arm_error,
                    "joints": [self.joints.get(sid) or {"id": sid, "name": JOINT_NAMES[sid - 1],
                                                        "online": False} for sid in JOINT_IDS]},
            "pi": self.pi,
            "stats": self.stats, "stats_since": self.stats_since,
            "limits": {"motor_v": LOW_MOTOR_V, "pi_5v": LOW_PI_5V},
            "jog": {"steps": JOG_STEPS_DEG, "speeds": JOG_SPEEDS},
            "sim": self.sim,
            "log": list(self.log)[-40:],
            "now": time.time(),
        }

    # 명령
    def cmd(self, name: str, body: dict) -> str:
        if name == "belt":
            self.belt.set(bool(body.get("on")))
            msg = f"벨트 {'켜기' if self.belt.on else '끄기'}"
        elif name == "reset_stats":
            self.stats = {"belt_on": _empty_stats(), "belt_off": _empty_stats()}
            self.stats_since = time.time()
            msg = "기록 초기화"
        elif name == "reconnect":
            self.connect_arm()
            return "팔 다시 연결" if self.bot else f"팔 연결 실패: {self.arm_error}"
        elif name == "sim":
            action = body.get("action", "step")
            msg = (self.start_sim(body) if action == "step" else self.reset_sim() if action == "reset"
                   else self.cancel_sim())
        else:
            if name in ("stop", "torque"):
                self.cancel_sim()           # 멈춤·토크 버튼은 시뮬레이션보다 먼저
            elif self.sim["running"]:
                raise RuntimeError("시뮬레이션 중입니다. 먼저 멈춰 주세요")
            msg = self._arm_cmd(name, body)
        self.note(msg)
        return msg

    def _arm_cmd(self, name: str, body: dict) -> str:
        if self.bot is None:
            raise RuntimeError("팔이 연결되지 않았습니다")
        joint = body.get("joint")
        joint = int(joint) if joint not in (None, "", "all") else None
        with self.arm_lock:
            bot = self.bot
            if name == "torque":
                on = bool(body.get("on"))
                bot.torque(on, joint)
                return f"토크 {'켜기' if on else '끄기'}: {JOINT_NAMES[joint - 1] if joint else '전체'}"
            if name == "stop":
                bot.stop()
                return "그 자리에서 멈춤"
            if name == "jog":
                if joint is None:
                    raise ValueError("관절을 골라 주세요")
                deg = float(body.get("deg", 0))
                if abs(deg) > max(JOG_STEPS_DEG):
                    raise ValueError(f"한 번에 {max(JOG_STEPS_DEG)}°까지만 움직입니다")
                speed = int(body.get("speed") or JOG_SPEEDS["느리게"])
                if speed not in JOG_SPEEDS.values():
                    raise ValueError(f"속도는 {list(JOG_SPEEDS.values())} 중 하나")
                if not bot.driver.get_torque(joint):
                    raise RuntimeError(f"{JOINT_NAMES[joint - 1]} 토크가 꺼져 있습니다. 먼저 토크를 켜 주세요")
                now = bot.driver.get_position(joint)
                if now is None:
                    raise RuntimeError(f"{JOINT_NAMES[joint - 1]} 위치를 읽지 못했습니다")
                ticks = round(deg / 360 * 4096)
                bot.move_raw(joint, now + ticks, speed)
                return f"{JOINT_NAMES[joint - 1]} {deg:+g}° (속도 {speed})"
        raise ValueError(f"모르는 명령: {name}")

    # 전체 흐름 시뮬레이션
    def start_sim(self, body: dict) -> str:
        """한 단계씩: dir=+1 다음 자세, dir=-1 이전 자세. 누를 때마다 sim_sequence.json 을 다시 읽는다"""
        if self.sim["running"]:
            raise RuntimeError("아직 이동 중입니다")
        if self.bot is None:
            raise RuntimeError("팔이 연결되지 않았습니다")
        speed = int(body.get("speed") or JOG_SPEEDS["느리게"])
        if speed not in JOG_SPEEDS.values():
            raise ValueError(f"속도는 {list(JOG_SPEEDS.values())} 중 하나")
        direction = -1 if int(body.get("dir", 1)) < 0 else 1
        steps = load_sim_steps()
        i = self.sim["step"] + direction
        if not 1 <= i <= len(steps):
            raise ValueError("첫 단계입니다" if direction < 0 else "마지막 단계입니다")
        with self.arm_lock:
            if not self.bot.is_locked():
                raise RuntimeError("토크가 꺼진 관절이 있습니다. 먼저 토크를 켜 주세요")
        self._sim_cancel.clear()
        st = steps[i - 1]
        self.sim = {"running": True, "step": i, "total": len(steps), "name": st["name"]}
        self._sim_thread = threading.Thread(target=self._sim_run, args=(st, direction, speed), daemon=True)
        self._sim_thread.start()
        return f"{'다음' if direction > 0 else '이전'} 자세로: {i}/{len(steps)} {st['name']} (속도 {speed})"

    def reset_sim(self) -> str:
        self.cancel_sim()
        self.sim = {"running": False, "step": 0, "total": self.sim["total"], "name": ""}
        return "시뮬레이션 처음으로 (팔은 그대로, 다음을 누르면 1단계로 갑니다)"

    def cancel_sim(self) -> str:
        if not self.sim["running"]:
            return "이동 중이 아닙니다"
        self._sim_cancel.set()
        self._sim_thread.join(timeout=3)
        return "시뮬레이션 이동 중지"

    def _sim_run(self, st: dict, direction: int, speed: int) -> None:
        deg_per_sec = speed * 360 / 4096
        try:
            self.note(f"시뮬레이션 {self.sim['step']}/{self.sim['total']}: {st['name']}")
            # 앞으로 갈 때는 팔 관절 먼저, 도착한 뒤 그리퍼 (자리에 간 다음 집거나 놓도록).
            # 뒤로 갈 때는 거꾸로 되감도록 그리퍼 먼저, 그다음 팔 관절
            arm_part = {sid: a for sid, a in st["angles"].items() if sid != 6}
            parts = [arm_part, {6: st["angles"][6]}]
            for part in parts if direction > 0 else reversed(parts):
                if not self._sim_move(part, speed, deg_per_sec):
                    return
        except Exception as e:  # noqa: BLE001 — 실패 이유를 로그에 남기고 그 자리에서 멈춘다
            self.note(f"시뮬레이션 실패: {e}")
            try:
                with self.arm_lock:
                    if self.bot is not None:
                        self.bot.stop()
            except Exception:  # noqa: BLE001
                pass
        finally:
            if self._sim_cancel.is_set():
                self.note("시뮬레이션 중지됨")
            self.sim = {**self.sim, "running": False}

    def _sim_move(self, target: dict[int, float], speed: int, deg_per_sec: float) -> bool:
        """target 각도로 보내고 도착(또는 멈춤)까지 기다린다. 중지되면 False"""
        with self.arm_lock:
            if self._sim_cancel.is_set():
                return False
            now = self.bot.angles()
            target = {sid: a for sid, a in target.items()
                      if now.get(sid) is None or abs(now[sid] - a) > SIM_TOLERANCE_DEG / 2}
            if not target:
                return True
            self.bot.move_all(target, speed)
        biggest = max(abs((now.get(s) or 0) - a) for s, a in target.items())
        deadline = time.time() + biggest / deg_per_sec + SIM_EXTRA_TIMEOUT
        prev, still_since = None, None
        while time.time() < deadline:
            if self._sim_cancel.wait(0.1):
                return False
            with self.arm_lock:
                now = self.bot.angles()
            if all(now.get(s) is not None and abs(now[s] - a) <= SIM_TOLERANCE_DEG for s, a in target.items()):
                return True
            if prev is not None and all(now.get(s) is not None and prev.get(s) is not None
                                        and abs(now[s] - prev[s]) <= 0.3 for s in target):
                still_since = still_since or time.time()
                if time.time() - still_since >= SIM_STALL_SEC:
                    return True
            else:
                still_since = None
            prev = now
        self.note("시뮬레이션: 제한 시간 안에 도착하지 못해 다음 단계로 넘어갑니다")
        return True

    # 끝내기: 벨트 끄기 → home → 토크 끄기
    def shutdown(self) -> None:
        if self.sim["running"]:
            self.cancel_sim()
        self._stop.set()
        try:
            self.belt.close()
            self.note("끝내기: 벨트 끔")
        except Exception as e:  # noqa: BLE001
            self.note(f"끝내기: 벨트 끄기 실패 {e}")
        if self.bot is None:
            return
        with self.arm_lock:
            bot = self.bot
            try:
                has_home = HOME_POSE in bot.poses()
                if has_home and bot.is_locked():
                    self.note(f"끝내기: '{HOME_POSE}' 자세로 이동")
                    bot.go_pose(HOME_POSE, speed=HOME_SPEED)
                elif has_home:
                    self.note(f"끝내기: 토크가 꺼진 관절이 있어 '{HOME_POSE}' 이동은 건너뜀")
                else:
                    self.note(f"끝내기: '{HOME_POSE}' 자세가 없음 — 바로 토크 끔")
            except Exception as e:  # noqa: BLE001 — 그래도 토크는 끈다
                self.note(f"끝내기: 대기 자세 이동 실패 {e}")
            try:
                bot.torque(False)
                self.note("끝내기: 토크 끔")
            finally:
                bot.close()


def load_sim_steps() -> list[dict]:
    """sim_sequence.json → [{"name", "angles": {관절 ID: 각도}}]. 누를 때마다 다시 읽어 파일만 고쳐도 반영된다"""
    data = json.loads(SIM_FILE.read_text(encoding="utf-8"))
    steps = []
    for i, st in enumerate(data["steps"], 1):
        missing = [k for k in SIM_KEYS if k not in st]
        if missing:
            raise ValueError(f"{SIM_FILE.name} {i}번째 단계에 {missing} 값이 없습니다")
        steps.append({"name": st.get("name") or str(i),
                      "angles": {sid: float(st[k]) for k, sid in SIM_KEYS.items()}})
    if not steps:
        raise ValueError(f"{SIM_FILE.name} 에 단계가 없습니다")
    return steps


# ── 웹 ──────────────────────────────────────────────────────────────────
def make_handler(panel: Panel):
    page = (HERE / "page.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):   # 요청마다 찍지 않는다 (1초마다 상태 요청)
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: dict) -> None:
            self._send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/status":
                self._json(200, panel.snapshot())
            else:
                self._json(404, {"error": "없는 주소"})

        def do_POST(self):
            if not self.path.startswith("/api/"):
                return self._json(404, {"error": "없는 주소"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                msg = panel.cmd(self.path[len("/api/"):], body)
                self._json(200, {"ok": True, "msg": msg})
            except Exception as e:  # noqa: BLE001 — 실패 이유를 화면에 보여 준다
                panel.note(f"명령 실패 {self.path}: {e}")
                self._json(400, {"ok": False, "msg": str(e)})

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="로봇팔·컨베이어 동시 구동 시험 패널")
    ap.add_argument("--arm", default=os.environ.get("SOARM_PORT", ARM_PORT),
                    help=f"팔 포트 (기본 {ARM_PORT}, 'fake' = 가상 팔)")
    ap.add_argument("--belt", default="gpio", choices=["gpio", "fake"], help="fake = GPIO 없이 상태만")
    ap.add_argument("--belt-pin", type=int, default=BELT_PIN)
    ap.add_argument("--port", type=int, default=HTTP_PORT, help="웹 포트")
    args = ap.parse_args()

    belt = Belt(args.belt_pin, fake=args.belt == "fake")
    panel = Panel(args.arm, belt)
    threading.Thread(target=panel.poll_loop, daemon=True).start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(panel))
    server.daemon_threads = True

    def _stop(_sig, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    panel.note(f"패널 시작: http://<이 장치 IP>:{args.port}  (벨트 {'가상' if belt.fake else f'GPIO{belt.pin}'},"
               f" 팔 {args.arm})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        panel.shutdown()


if __name__ == "__main__":
    main()
