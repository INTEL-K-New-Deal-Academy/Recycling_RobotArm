"""CGB 분리수거 로봇 콘솔 — 처음 쓰는 사람도 한 화면에서 컵 등록·벨트·로봇팔을 다루는 웹 패널.

    python -m main.console                       # 실물: CAM 1(vision/config.yaml), Pi 팔 시험 패널(:8001, interfaces 주소)
    python -m main.console --fake                # 카메라·Pi 없이 화면과 흐름만 확인
    python -m main.console --arm fake            # 카메라는 실물, 팔·벨트만 가상
    브라우저: http://127.0.0.1:8080   등록키 기본 0000 (환경변수 CONSOLE_KEY 로 바꿈)

노트북(제어 PC)에서 실행한다. 팔·벨트는 Pi 의 팔 시험 패널(arm/arm_ui.py, :8001)에 HTTP 로만 명령한다.
팔 동작(자세·자세별 속도·그리퍼 힘)은 팔 시험 패널에 티칭한 값 그대로 쓰고, 이 콘솔에서는 바꿀 수 없다 (#108).
끝낼 때(Ctrl+C): 벨트 끄기 → 팔 그 자리에서 멈춤. 토크 끄기·팔 놓기는 화면의 「토크 끄기」나 팔 시험 패널에서 한다.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import re
import secrets
import select
import signal
import socket
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main.console.motor_watch import MotorWatch  # noqa: E402
from main.console.pi_link import PiError, make_arm  # noqa: E402
from main.console.portal import Portal  # noqa: E402
from main.console.runner import Runner  # noqa: E402
from main.console.store import DefaultSet, Store, StoreError, has_cup  # noqa: E402
from main.console.vision_link import ARM_FPS, VisionLink  # noqa: E402

HERE = Path(__file__).resolve().parent

# ── 설정값 (CLAUDE.md 4.2) ───────────────────────────────────────────────
HTTP_PORT = 8080
REG_KEY = os.environ.get("CONSOLE_KEY", "0000")   # 등록키. 키트(Pi)에서는 키트 번호 (robot_state/console.env, #177). 노트북 기본 0000
DATA_DIR = ROOT / "robot_state" / "console"      # .gitignore — 현장마다 다른 등록 기억
BANK_FILE = DATA_DIR / "cup_bank.npz"            # 콘솔이 만든 컵 기억 (vision 기본 기억 파일과 따로 둔다)
SESSION_HOURS = 12
LOGIN_MAX_FAIL = 5                               # 이만큼 틀리면 LOGIN_LOCK_SEC 동안 막는다
LOGIN_LOCK_SEC = 30
PI_POLL_SEC = 1.0
STREAM_FPS = 8                                   # 화면 스트림 초당 장수 (판별은 원본 프레임으로 따로 돈다)
STREAM_SNDBUF = 32 * 1024                        # 스트림 송신 버퍼. 작게 잡아 Wi-Fi가 밀리면 쌓지 않고 최신 프레임만 보낸다 (#171)
UPLOAD_MAX = 4 * 1024 * 1024


class Console:
    def __init__(self, args):
        self.log: deque = deque(maxlen=120)
        self.store = Store(DATA_DIR, DefaultSet())     # 저장소 기본 등록 + 현장 등록 (#176)
        cfg = self._vision_cfg()
        arm_cfg = self._arm_vision_cfg()
        cam = args.camera if args.camera is not None else int(cfg.get("camera", 2))
        arm_cam_arg = getattr(args, "arm_camera", None)
        arm_cam = arm_cam_arg if arm_cam_arg is not None else int(arm_cfg.get("camera", 3))
        if arm_cam < 0:
            arm_cam = None
        self.vision = VisionLink(cam, args.fake or args.cam == "fake", int(cfg.get("width", 640)),
                                 int(cfg.get("height", 480)), BANK_FILE, fps=int(cfg.get("fps", 15)),
                                 arm_camera=arm_cam, arm_fps=getattr(args, "arm_fps", ARM_FPS))
        if self.vision.error:
            self.note(self.vision.error)
        if getattr(self.vision, "arm_error", ""):
            self.note(self.vision.arm_error)
        reg = self.store.snapshot()
        if not has_cup(self.store.all_targets(reg)):
            self.vision.clear()          # 남아 있던 기억 파일이 지운 대상을 알아보지 않게
        self.pi = make_arm("fake" if args.fake else args.arm)
        self.pi_status: dict = {}
        self.pi_error = ""
        self.runner = Runner(self.pi, self.vision, self.store, self.note)
        self.motors = MotorWatch(self.note)            # 모터 과열·과부하·응답 없음 경고 (알림만, 운전은 멈추지 않음)
        self.sessions: dict[str, float] = {}
        self.fail = {"n": 0, "until": 0.0}
        self.dev = bool(args.fake or args.arm == "fake")
        # 핫스팟 키트 모드 (#177): 휴대폰이 Pi 핫스팟에 붙으면 콘솔을 자동으로 띄우고, 화면을 닫으면 내보낸다
        self.portal = Portal(args.portal, self.note) if getattr(args, "portal", "") else None
        self.apply_lock = threading.Lock()
        self.last_apply: dict | None = None
        self._stop = threading.Event()
        threading.Thread(target=self._poll_pi, daemon=True).start()
        lid_src = self.vision.lid_source() if self.vision.ok else "none"
        arm_txt = "끔" if self.vision.arm_camera is None else f"#{self.vision.arm_camera}"
        src_txt = {"arm_cam": "암캠 우선 · CAM 1 백업", "cam1": "CAM 1 백업", "none": "꺼짐"}.get(lid_src, lid_src)
        self.note(f"콘솔 시작 (CAM 1={'가상' if self.vision.fake else cam}, 암캠={arm_txt}, 뚜껑 확인={src_txt}, 팔 시험 패널 {getattr(self.pi, 'base', '?')})")
        self._start_defaults(reg)

    @staticmethod
    def dev_log(msg: str) -> None:
        """개발자용 기록 — 터미널에만 찍고 화면 기록에는 넣지 않는다 (기본 등록은 사용자에게 감춤, #176)"""
        try:
            print(f"{datetime.now().strftime('%H:%M:%S')} [개발] {msg}", flush=True)
        except (UnicodeError, OSError):
            pass

    def _start_defaults(self, reg: dict) -> None:
        """저장소 기본 등록 안내(터미널), 바뀐 기본 등록은 스스로 비전에 반영 (#176)"""
        d = self.store.defaults
        if d.error:
            self.dev_log(d.error)
        if not d.targets:
            return
        n_t = sum(1 for t in reg["defaults"] if t["kind"] == "target")
        n_o = sum(1 for t in reg["defaults"] if t["kind"] == "other")
        self.dev_log(f"기본 등록 사용: 타겟 컵 {n_t}종 · 기타 쓰레기 {n_o}종 ({d.stamp})")
        panel = getattr(self.vision, "panel", None)
        roi = list(panel.roi) if panel is not None and panel.roi is not None else None
        if d.roi and roi is not None and any(abs(a - b) > 0.02 for a, b in zip(roi, d.roi)):
            self.dev_log("주의: 판별 구역이 기본 등록 사진을 찍은 구역과 다릅니다 (deploy_roi·deploy_enroll 을 같은 구역으로 다시 배포)")
        if reg.get("applied_default", "") != d.stamp and self.vision.ok:
            threading.Thread(target=self._auto_apply, daemon=True).start()

    def _auto_apply(self) -> None:
        try:
            self.apply(quiet=True)
            self.dev_log("기본 등록이 바뀌어 스스로 비전에 반영했습니다")
        except Exception as e:  # noqa: BLE001 — 실패하면 사용자가 「비전에 반영」을 누르면 된다
            self.dev_log(f"기본 등록 자동 반영 실패: {e}")
            self.note("비전을 준비하지 못했습니다. 「비전에 반영」을 눌러 주세요")

    @staticmethod
    def _vision_cfg() -> dict:
        try:
            from vision.vision_client import load_runtime_config
            return dict(load_runtime_config().get("cam1") or {})
        except Exception:  # noqa: BLE001 — 설정을 못 읽어도 기본값으로 켠다
            return {}

    @staticmethod
    def _arm_vision_cfg() -> dict:
        try:
            from vision.vision_client import load_runtime_config
            return dict(load_runtime_config().get("arm_cam") or {})
        except Exception:  # noqa: BLE001 — 설정을 못 읽어도 기본값으로 켠다
            return {}

    def note(self, msg: str) -> None:
        line = {"t": datetime.now().strftime("%H:%M:%S"), "msg": msg}
        self.log.appendleft(line)
        try:
            print(f"{line['t']} {msg}", flush=True)
        except (UnicodeError, OSError):    # Windows 터미널(cp949)에 못 찍는 글자가 있어도 운전은 계속
            pass

    # ── Pi 상태는 따로 읽어 둔다 (화면 요청이 Pi 응답을 기다리지 않게) ─────
    def _poll_pi(self) -> None:
        while not self._stop.is_set():
            try:
                self.pi_status = self.pi.status()
                if self.pi_error:
                    self.note("팔 시험 패널 다시 연결됨")
                self.pi_error = ""
            except Exception as e:  # noqa: BLE001
                if not self.pi_error:
                    self.note(f"팔 시험 패널 연결 안 됨: {e}")
                self.pi_error = str(e)
                self.pi_status = {}
            try:
                if self.pi_error:
                    self.motors.reset()
                else:
                    self.motors.update(self.pi_status.get("arm", {}),
                                       self.runner.snapshot()["mode"] in ("running", "recovering"))
            except Exception as e:  # noqa: BLE001 — 경고를 못 만들어도 상태 읽기는 계속한다
                self.dev_log(f"모터 상태 확인 실패: {e}")
            self._stop.wait(PI_POLL_SEC)

    # ── 로그인 ──────────────────────────────────────────────────────────
    def login(self, key: str) -> str:
        now = time.time()
        if now < self.fail["until"]:
            raise PermissionError(f"여러 번 틀려서 잠시 막혔습니다. {int(self.fail['until'] - now) + 1}초 뒤 다시 시도해 주세요")
        if not hmac.compare_digest(str(key or "").encode(), REG_KEY.encode()):
            self.fail["n"] += 1
            if self.fail["n"] >= LOGIN_MAX_FAIL:
                self.fail = {"n": 0, "until": now + LOGIN_LOCK_SEC}
            raise PermissionError("등록키가 맞지 않습니다. 키트 번호(Wi-Fi 이름 「No.」 뒤 4자리)를 확인해 주세요")
        self.fail = {"n": 0, "until": 0.0}
        token = secrets.token_urlsafe(24)
        self.sessions[token] = now + SESSION_HOURS * 3600
        self.note("로그인")
        return token

    def valid(self, token: str | None) -> bool:
        exp = self.sessions.get(token or "")
        if exp and exp > time.time():
            return True
        self.sessions.pop(token or "", None)
        return False

    # ── 화면 상태 한 번에 ───────────────────────────────────────────────
    def state(self) -> dict:
        reg = self.store.public_snapshot()          # 기본 등록은 화면에 보내지 않는다 (#176)
        names = self.store.names()
        st = self.pi_status or {}
        joints = st.get("arm", {}).get("joints") or []
        return {
            "registry": reg,
            "vision": self.vision.recognition(names),
            "pi": {"ok": not self.pi_error, "error": self.pi_error, "fake": getattr(self.pi, "base", "") == "fake",
                   "belt": st.get("belt", {}), "busy": st.get("arm", {}).get("busy"),
                   "arm_connected": bool(st.get("arm", {}).get("connected")), "panel": st.get("panel"),
                   "teach": st.get("teach", {}),
                   "joints_online": sum(1 for j in joints if j.get("online")), "joints": len(joints),
                   "torque_on": _torque_state(joints), "alerts": self.motors.alerts()},
            "run": self.runner.snapshot(),
            "last_apply": self.last_apply,
            "log": list(self.log)[:40],
            "dev": self.dev,
            "portal": bool(self.portal),
            "now": time.time(),
        }

    def load_rgb(self, tid: str, file: str):
        import cv2
        import numpy as np
        buf = np.frombuffer(self.store.load_path(tid, file).read_bytes(), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("사진을 읽지 못했습니다")
        # 크기를 바꾸지 않는다: 촬영 사진은 비전이 실시간으로 보는 '판별 구역' 크기 그대로라야 같은 특징이 나온다
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def apply(self, quiet: bool = False) -> str:
        if not self.apply_lock.acquire(blocking=False):
            raise RuntimeError("이미 반영 중입니다")
        try:
            reg = self.store.snapshot()
            targets = self.store.all_targets(reg)          # 기본 등록 + 현장 등록 (#176)
            if not has_cup(targets):
                self.vision.clear()
                self.store.mark_applied(reg["rev"], reg["default_stamp"])
                self.last_apply = None
                self.note("비전 기억 비움 (사진이 있는 타겟 컵이 없음)")
                return "등록한 컵이 없어 비전 기억을 비웠습니다"
            res = self.vision.apply(targets, self.load_rgb)
            self.store.mark_applied(reg["rev"], reg["default_stamp"])
            # 화면에는 현장 등록 결과만 (기본 등록은 감춤, #176)
            shown = [r for r in res["report"] if not self.store.is_default(r.get("id", ""))]
            hidden = len(res["report"]) - len(shown)
            self.last_apply = {**res, "report": shown, "slots": len(shown), "t": time.time()}
            bad = [r for r in shown if r.get("error") or not r["used"]]
            bad_base = [r for r in res["report"] if r not in shown and (r.get("error") or not r["used"])]
            if hidden:
                self.dev_log(f"비전 반영: 기본 등록 기억 {hidden}개 포함" + (f", 기본 등록 확인 필요 {len(bad_base)}건" if bad_base else ""))
            if quiet and not shown:
                return "비전을 준비했습니다"
            self.note(f"비전에 반영: 기억 {len(shown)}개 ({res['sec']}초)" + (f", 확인 필요 {len(bad)}건" if bad else ""))
            return "등록한 내용을 비전에 반영했습니다" + (f" (사진에서 물체를 못 찾은 항목 {len(bad)}개)" if bad else "")
        finally:
            self.apply_lock.release()

    # ── 명령 ────────────────────────────────────────────────────────────
    def post(self, path: str, body: dict, raw: bytes, query: dict) -> dict:
        s = self.store
        if path == "/api/onboarded":
            s.set_onboarded(bool(body.get("done", True)))
            return {"msg": "ok"}
        if path == "/api/targets":
            t = s.create(body.get("name", ""), body.get("kind", "target"))
            self.note(f"{'타겟 컵' if t['kind'] == 'target' else '기타 쓰레기'} 추가: {t['name']}")
            return {"msg": f"'{t['name']}' 을(를) 만들었습니다", "target": t}
        m = re.fullmatch(r"/api/targets/([0-9a-z]+)/(rename|delete|capture|upload)", path)
        if m:
            tid, act = m.groups()
            if act == "rename":
                old = s.get(tid)["name"]
                t = s.rename(tid, body.get("name", ""))
                self.note(f"이름 바꿈: {old} → {t['name']}")
                return {"msg": "이름을 바꿨습니다"}
            if act == "delete":
                name = s.get(tid)["name"]
                s.delete(tid)
                self.note(f"삭제: {name}")
                if not has_cup(s.all_targets()):
                    self.apply()         # 마지막 컵을 지우면 바로 비전 기억도 비운다
                return {"msg": f"'{name}' 을(를) 삭제했습니다"}
            lid = _lid(body.get("lid") if act == "capture" else query.get("lid"))
            if act == "capture":
                img = s.add_image(tid, self.vision.raw_jpeg(), lid)
            else:
                if len(raw) > UPLOAD_MAX:
                    raise StoreError("사진이 너무 큽니다 (4MB 이하)")
                img = s.add_image(tid, raw, lid)
            return {"msg": "사진을 추가했습니다", "image": img}
        m = re.fullmatch(r"/api/targets/([0-9a-z]+)/images/([0-9a-f]+\.jpg)/(delete|lid)", path)
        if m:
            tid, file, act = m.groups()
            if act == "delete":
                s.delete_image(tid, file)
                return {"msg": "사진을 지웠습니다"}
            s.set_image_lid(tid, file, _lid(body.get("lid")))
            return {"msg": "바꿨습니다"}
        if path == "/api/apply":
            return {"msg": self.apply()}
        if path == "/api/run/start":
            return {"msg": self.runner.start()}
        if path == "/api/run/stop":
            return {"msg": self.runner.stop()}
        if path == "/api/run/recover":          # 정지 뒤 원상복구 (대기 자세로, torque_off 면 토크까지 끄기)
            return {"msg": self.runner.recover(bool(body.get("torque_off")))}
        if path == "/api/run/release":          # 정지 뒤 컵을 쥐고 있을 때: 그리퍼만 힘 빼기
            return {"msg": self.runner.release_cup()}
        if path == "/api/run/inject":
            if not self.dev:
                raise PermissionError("시험 모드에서만 쓸 수 있습니다")
            return {"msg": self.runner.inject(body.get("what", ""))}
        if path == "/api/belt":
            if self.runner.snapshot()["mode"] in ("running", "recovering", "releasing"):
                raise RuntimeError("운전·복귀·컵 꺼내기 중에는 벨트를 따로 움직일 수 없습니다. 끝나거나 정지한 뒤 눌러 주세요")
            msg = self.pi.belt_on() if body.get("on") else self.pi.belt_off()
            self.note(msg)
            return {"msg": msg}
        if path == "/api/torque":
            if self.runner.snapshot()["mode"] in ("running", "recovering", "releasing"):
                raise RuntimeError("운전·복귀·컵 꺼내기 중에는 토크를 바꿀 수 없습니다. 끝나거나 정지한 뒤 눌러 주세요")
            msg = self.pi.torque(bool(body.get("on")))
            self.note(msg)
            return {"msg": "로봇팔 토크를 " + ("켰습니다" if body.get("on") else "껐습니다")}
        if path == "/api/camera":
            self.vision.switch_camera(int(body.get("index", 0)))
            self.note(f"카메라 {body.get('index')}번으로 바꿈")
            return {"msg": "카메라를 바꿨습니다"}
        if path == "/api/arm-camera":
            idx = int(body.get("index", -1))
            res = self.vision.switch_arm_camera(idx)
            if idx < 0:
                self.note("암캠 끔 (뚜껑 확인: CAM 1 백업 사용)")
                return {"msg": "암캠을 껐습니다 (CAM 1 백업 사용)"}
            ok_txt = "연결됨 — 암캠 우선" if res.get("arm_ok") else "연결 대기 — CAM 1 백업"
            self.note(f"암캠 {idx}번으로 바꿈 ({ok_txt})")
            return {"msg": f"암캠 #{idx} ({ok_txt})"}
        raise LookupError("없는 주소")

    def shutdown(self) -> None:
        self._stop.set()
        try:
            if self.runner.snapshot()["mode"] == "running":
                self.runner.stop("콘솔 종료")
            elif not self.pi_error and self.pi_status.get("belt", {}).get("on"):   # 연결 안 됐으면 기다리지 않음
                self.pi.belt_off()
        except Exception as e:  # noqa: BLE001
            print(f"끝내기: 벨트 끄기 실패 {e}")
        self.vision.close()
        if self.portal:
            self.portal.close()


def _torque_state(joints: list) -> bool | None:
    """모든 관절 토크가 켜져 있으면 True, 모두 꺼져 있으면 False, 섞여 있거나 모르면 None"""
    vals = [j.get("torque_enabled", j.get("torque")) for j in joints if j.get("online")]
    if not vals or any(v is None for v in vals):
        return None
    return True if all(vals) else False if not any(vals) else None


def _lid(v):
    if v in (True, "1", "true", 1):
        return True
    if v in (False, "0", "false", 0):
        return False
    return None


def make_handler(con: Console):
    page_path = HERE / "index.html"

    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _token(self) -> str | None:
            c = SimpleCookie(self.headers.get("Cookie") or "")
            return c["cgb_session"].value if "cgb_session" in c else None

        def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: dict, headers: dict | None = None) -> None:
            self._send(code, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", headers)

        def do_GET(self):
            path, _, qs = self.path.partition("?")
            if con.portal:      # 휴대폰의 인터넷 확인 요청 → 콘솔 첫 화면 (네트워크 로그인 창으로 뜬다, #177)
                loc = con.portal.redirect_for(self.headers.get("Host", ""), path, self.client_address[0])
                if loc:
                    return self._send(302, b"", "text/html; charset=utf-8", {"Location": loc})
            if path in ("/", "/index.html"):
                return self._send(200, page_path.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/session":
                return self._json(200, {"logged_in": con.valid(self._token()),
                                        "onboarded": con.store.data["onboarded"]})
            if not con.valid(self._token()):
                return self._json(401, {"ok": False, "msg": "로그인이 필요합니다"})
            if path == "/api/state":
                if con.portal:
                    con.portal.touch(self.client_address[0])   # 화면이 살아 있음 (끊기면 내보냄)
                return self._json(200, con.state())
            if path == "/api/stream":
                return self._stream(arm=False)
            if path == "/api/arm-stream":
                return self._stream(arm=True)
            m = re.fullmatch(r"/api/img/([0-9a-z]+)/([0-9a-f]+\.jpg)", path)
            if m:
                try:
                    data = con.store.image_path(*m.groups()).read_bytes()
                except (OSError, StoreError):
                    return self._json(404, {"ok": False, "msg": "사진 없음"})
                return self._send(200, data, "image/jpeg", {"Cache-Control": "max-age=86400"})
            return self._json(404, {"ok": False, "msg": "없는 주소"})

        def _stream(self, arm: bool = False):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            # 받는 쪽(휴대폰 Wi-Fi 등)이 느리면 OS 송신 버퍼에 프레임이 몇 초 분량씩 쌓여 화면이 늦어진다 (#171).
            # 버퍼를 작게 잡으면 write 가 그만큼 기다리고, 그동안 지나간 프레임은 건너뛰어 늘 최신 화면을 보낸다.
            try:
                self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, STREAM_SNDBUF)
                if hasattr(socket, "TCP_NOTSENT_LOWAT"):    # Linux(Pi): 아직 안 나간 바이트도 제한
                    self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NOTSENT_LOWAT, STREAM_SNDBUF)
            except OSError:
                pass
            sent = None
            try:
                while not con._stop.is_set():
                    # 카메라 전체 화면을 보내고, 판별 구역·박스·이름은 화면(index.html)이 그린다
                    got = con.vision.arm_jpeg() if arm else con.vision.full_jpeg()
                    if got and got[0] != sent:          # 새 프레임만 보낸다
                        # 이전 프레임이 아직 다 안 나갔으면(버퍼가 차 있으면) 이번 것은 건너뛴다 → 늘 최신 화면 (#171)
                        if not select.select([], [self.connection], [], 0)[1]:
                            time.sleep(1 / STREAM_FPS)
                            continue
                        sent, jpg = got
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(1 / STREAM_FPS)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def do_POST(self):
            path, _, qs = self.path.partition("?")
            query = dict(p.split("=", 1) for p in qs.split("&") if "=" in p)
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            if path == "/api/login":
                try:
                    token = con.login(json.loads(raw or b"{}").get("key", ""))
                except PermissionError as e:
                    return self._json(401, {"ok": False, "msg": str(e)})
                cookie = f"cgb_session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_HOURS * 3600}"
                return self._json(200, {"ok": True, "onboarded": con.store.data["onboarded"]},
                                  {"Set-Cookie": cookie})
            if path == "/api/bye":                       # 「연결 끝내기」: 이 휴대폰을 핫스팟에서 내보낸다 (#177)
                if con.portal:
                    con.portal.bye(self.client_address[0])
                return self._json(200, {"ok": True, "portal": bool(con.portal)})
            if path == "/api/logout":
                con.sessions.pop(self._token() or "", None)
                con.note("로그아웃")
                return self._json(200, {"ok": True}, {"Set-Cookie": "cgb_session=; Path=/; Max-Age=0"})
            if not con.valid(self._token()):
                return self._json(401, {"ok": False, "msg": "로그인이 필요합니다"})
            try:
                ctype = self.headers.get("Content-Type", "")
                body = json.loads(raw or b"{}") if "json" in ctype or not raw else {}
                return self._json(200, {"ok": True, **con.post(path, body, raw, query)})
            except LookupError as e:
                return self._json(404, {"ok": False, "msg": str(e)})
            except (StoreError, PiError, RuntimeError, ValueError, PermissionError) as e:
                con.note(f"실패: {e}")
                return self._json(400, {"ok": False, "msg": str(e)})

    return H


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CGB 분리수거 로봇 콘솔")
    ap.add_argument("--fake", action="store_true", help="카메라·Pi 모두 가상")
    ap.add_argument("--cam", default="real", choices=["real", "fake"], help="CAM 1 만 가상으로")
    ap.add_argument("--camera", type=int, default=None, help="CAM 1 카메라 번호 (기본 vision/config.yaml)")
    ap.add_argument("--arm-camera", type=int, default=None, help="암캠 카메라 번호 (기본 vision/config.yaml, -1=암캠 끄기)")
    ap.add_argument("--arm-fps", type=int, default=int(os.environ.get("CONSOLE_ARM_FPS", ARM_FPS)),
                    help="암캠 fps (기본 30. Windows 에서 15 로 열면 화면이 깨짐, #195)")
    ap.add_argument("--arm", "--pi", default="", help="팔 시험 패널 주소 host[:port] 또는 fake (기본 interfaces 주소 :8001)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = 같은 와이파이의 다른 기기에서도 열기")
    ap.add_argument("--port", type=int, default=HTTP_PORT)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--portal", default=os.environ.get("CONSOLE_PORTAL", ""),
                    help="핫스팟 키트 모드: 핫스팟에서 Pi 주소 (예: 10.42.0.1). 휴대폰에 콘솔 자동 표시·닫으면 내보내기 (#177)")
    args = ap.parse_args(argv)

    con = Console(args)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(con))
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}/"
    print(f"콘솔: {url}   (끝내려면 Ctrl+C)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)

    def _term(_s, _f):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        con.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
