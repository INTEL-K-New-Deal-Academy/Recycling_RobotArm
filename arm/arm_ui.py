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
  새로 잡는다 (리드암을 편한 자세로 옮길 때). 그리퍼는 따라 하지 않는다 (잡기 버튼 = config 값)
- 결과 기록: 실행이 끝나면 뚜껑·빨대가 떨어졌는지, 컵을 놓쳤는지 눌러 data/trials.jsonl 에 쌓는다 (#37·#73 기록용)
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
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
from soarm.driver_sdk import JOINT_IDS, STS3215Driver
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
FOLLOW_SPEED = 300                  # 따라 갈 때 서보 속도 (틱/초). 리드암을 휙 움직여도 이 속도 이상으로는 안 간다
JOG_STEPS = [0.5, 1, 2, 5]           # 미세 조정 한 번에 움직이는 각도 (°)

log = logging.getLogger("arm")


class Cancelled(Exception):
    """멈춤 버튼 — 다음 이동 명령을 보내지 않는다"""


class FakeLeader:
    """실물 없이 시험할 때의 리드암. /api/fake_leader 로 관절을 움직인다"""
    def __init__(self):
        self.pos = {1: 2048, 2: 900, 3: 3000, 4: 1000, 5: 2048, 6: 2048}

    def get_all_positions(self):
        return dict(self.pos)


def wrap_delta(now: int, start: int) -> int:
    """원시값 차이 (0/4095 경계를 넘어도 가까운 쪽으로)"""
    return (now - start + 2048) % 4096 - 2048


class ArmUI:
    def __init__(self, port: str, leader_port: str | None = None):
        self.cfg = load_config()
        self.bot = Robot(port, speed=self.cfg["speed"]["normal"])
        self.logs: deque[str] = deque(maxlen=200)
        self.busy: str | None = None        # 실행 중인 일 이름
        self.cancel = threading.Event()
        self.last_run: dict | None = None   # 마지막 실행 (결과 기록에 붙인다)
        self._patch_moves()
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
        saved = self.bot.poses()
        poses = {}
        for key, name in self.cfg["poses"].items():
            e = saved.get(name)
            poses[key] = {"saved": e is not None, "time": e.get("timestamp") if e else None}
        try:
            angles = self.bot.angles()
            torque = {sid: self.bot.is_locked(sid) for sid in JOINT_IDS}
            grip = self.bot.gripper_percent()
            ok = True
        except Exception as e:      # 케이블이 빠진 경우 등
            angles, torque, grip, ok = {}, {}, None, False
            self.note(f"상태 읽기 실패: {e}")
        return {
            "real": self.bot.real, "ok": ok, "busy": self.busy,
            "joints": [{"id": s, "name": JOINT_KO[s], "deg": angles.get(s), "torque": torque.get(s),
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
        if name == "fake_leader" and isinstance(self.leader, FakeLeader):
            sid = int(body["joint"])
            self.leader.pos[sid] += round(float(body["deg"]) / 360 * 4095)
            return "ok"
        if self.busy and not (self.following and name in ("save", "gripper")):
            raise RobotError(f"'{self.busy}' 실행 중입니다. 끝나거나 멈춘 뒤에 누르세요")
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
        self.cancel.clear()
        self.busy, self.following = "리드암 따라하기", True

        def loop():
            self.note("=== 리드암 따라하기 시작 — 리드암을 움직인 만큼 따라 합니다 ===")
            limited = False
            try:
                while not self.cancel.is_set():
                    t0 = time.time()
                    now = self.leader.get_all_positions()
                    goal = {s: f0[s] + wrap_delta(now[s], l0[s]) for s in FOLLOW_JOINTS
                            if now.get(s) is not None and f0.get(s) is not None}
                    clipped = {s: self.bot._clamp(s, g) for s, g in goal.items()}
                    if clipped != goal and not limited:
                        self.note("한계에 닿아 거기서 멈춥니다 (어깨 안전 한계 또는 가동범위)")
                    limited = clipped != goal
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



def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="로봇팔 시험 화면 (티칭·단계 실행)")
    ap.add_argument("--port", default=PI_ARM_PORT, help='팔 포트. "fake" = 가상 팔 (기본: Pi 로봇팔)')
    ap.add_argument("--leader", default=None,
                    help=f'리드암 포트. "fake" = 가상, "none" = 안 씀 (기본: 팔이 실물이면 {PI_LEADER_PORT})')
    ap.add_argument("--web", type=int, default=WEB_PORT, help=f"웹 포트 (기본 {WEB_PORT})")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    leader = args.leader or (None if args.port == "fake" else PI_LEADER_PORT)
    ui = ArmUI(args.port, None if leader == "none" else leader)
    logging.getLogger("arm").addHandler(LogHandler(ui))
    ui.note(f"연결: {ui.bot!r}. 토크는 꺼진 그대로입니다")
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
        try:
            ui.bot.stop()
        finally:
            ui.bot.torque(False)
            ui.bot.close()
            print("토크 끔")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
