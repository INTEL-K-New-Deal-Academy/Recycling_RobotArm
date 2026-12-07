"""노트북(제어 PC) ↔ Raspberry Pi HTTP 통신 약속과 클라이언트 (이슈 #43).

Pi 에서 실행 중인 패널(panel/panel.py)의 /api/* 를 그대로 약속으로 쓴다.
다른 폴더의 코드는 주소·명령 이름을 문자열로 직접 쓰지 말고 이 파일의 PiClient 를 쓴다.
약속을 바꿔야 하면 "팀 합의 필요"로 C 에게 알린다.

통신은 HTTP 로 정했다 (2026-12-01, ROS 2 는 쓰지 않음).

연결 확인 (저장소 루트에서):
    python -m interfaces.pi_http                 # 상태만 읽기 (아무것도 움직이지 않음)
    python -m interfaces.pi_http --belt-test 1   # 벨트 1초 켰다 끄기
    python -m interfaces.pi_http --host 192.168.0.114
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

# ── 약속 (C 관리) ───────────────────────────────────────────────────────
# Pi 주소: 2026-12-01 recycle-pi(192.168.0.114)에서 패널 실행 확인. IP 가 바뀌면 환경변수 PI_HOST 로 덮어쓴다
PI_HOST = os.environ.get("PI_HOST", "192.168.0.114")
PI_PORT = int(os.environ.get("PI_PORT", "8000"))   # panel/panel.py HTTP_PORT 와 같아야 한다
TIMEOUT_SEC = 3.0

# GET
STATUS = "/api/status"          # → {"belt": {"on", "since", "fake"}, "arm": {"connected", "joints", ...}, "pi", "sim", "log", "now"}
# POST (본문 JSON) → 성공 200 {"ok": true, "msg"}, 실패 400 {"ok": false, "msg"}
BELT = "/api/belt"              # {"on": true|false}
STOP = "/api/stop"              # {}  팔을 그 자리에서 멈춤 (진행 중 시뮬레이션도 중지)
TORQUE = "/api/torque"          # {"on": true|false, "joint": 1~6 | "all"}
RECONNECT = "/api/reconnect"    # {}  팔 다시 연결
SIM = "/api/sim"                # {"action": "step"|"reset"|"cancel", "dir": 1|-1, "speed": 60|200}


class PiError(RuntimeError):
    """Pi 가 명령을 거절했거나(400) 연결이 안 될 때"""


class PiClient:
    def __init__(self, host: str = PI_HOST, port: int = PI_PORT, timeout: float = TIMEOUT_SEC):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout

    def _call(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:   # 패널은 실패 이유를 400 본문 msg 에 담는다
            try:
                msg = json.loads(e.read()).get("msg", "")
            except ValueError:
                msg = ""
            raise PiError(f"{path} 거절 ({e.code}): {msg}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise PiError(f"{self.base} 연결 실패: {e}. Pi 에서 패널이 켜져 있는지, IP 가 맞는지 확인") from e

    # 읽기
    def status(self) -> dict:
        return self._call(STATUS)

    # 벨트 — 정지·출발은 이 두 함수로만 한다 (CLAUDE.md 1절)
    def belt_on(self) -> str:
        return self._call(BELT, {"on": True})["msg"]

    def belt_off(self) -> str:
        return self._call(BELT, {"on": False})["msg"]

    # 팔
    def arm_stop(self) -> str:
        return self._call(STOP, {})["msg"]

    def torque(self, on: bool, joint: int | str = "all") -> str:
        return self._call(TORQUE, {"on": on, "joint": joint})["msg"]

    def reconnect_arm(self) -> str:
        return self._call(RECONNECT, {})["msg"]

    # 전체 흐름 시뮬레이션 (panel/sim_sequence.json 의 자세를 한 단계씩)
    def sim_step(self, direction: int = 1, speed: int = 60) -> str:
        return self._call(SIM, {"action": "step", "dir": direction, "speed": speed})["msg"]

    def sim_reset(self) -> str:
        return self._call(SIM, {"action": "reset"})["msg"]

    def sim_cancel(self) -> str:
        return self._call(SIM, {"action": "cancel"})["msg"]


# ── 팔 시험 패널 (arm/arm_ui.py, Pi :8001) ─────────────────────────────
# 예은 님(A)과 팀이 자세·자세별 속도·그리퍼 힘을 티칭·저장하는 곳. 사용자 콘솔(main/console)은 팔 동작을
# 여기에 「단계 이름」으로만 시킨다 → 티칭한 값이 그대로 쓰이고, 콘솔에서는 동작을 바꿀 수 없다 (2026-12-07 C 결정, #108)
# 팔 시험 패널이 「팔 연결」로 팔을 잡으면 팀 패널(:8000)은 멈추고, 그동안 벨트(GPIO17)도 팔 시험 패널이 켜고 끈다.
ARM_TEST_PORT = int(os.environ.get("ARM_TEST_PORT", "8001"))   # arm/arm_ui.py WEB_PORT 와 같아야 한다
ARM_STATE = "/api/state"        # GET → {"connected", "busy", "ok", "joints": [{"id", "name", "torque", ...}], "step_poses",
#                                 "last_run": {"steps", "end": "끝"|"멈춤"|"오류: ...", ...}, "log", "belt_on", "auto": {"delay", ...}, ...}
# POST /api/<명령> (본문 JSON) → 항상 200 {"ok": bool, "msg"}. 콘솔이 쓰는 명령만 적는다
ARM_CONNECT = "connect"         # {"stop_panel": true}  팀 패널을 멈추고 팔을 잡는다
ARM_RUN = "run"                 # {"steps": ["pick", ...], "slow": false}  drop 이 있으면 끝에 home 이 붙는다
ARM_STOP = "stop"               # {}  그 자리에서 멈춤 (토크는 켜 둠)
ARM_TORQUE = "torque"           # {"on": bool, "joint": 1~6 (없으면 모든 관절)}  6 = 그리퍼만 (콘솔 「컵 꺼내기」)
ARM_BELT = "belt_set"           # {"on": bool}


class ArmTestClient:
    """팔 시험 패널(:8001) 클라이언트. 동작 값(자세·속도·그리퍼)은 보내지 않고 단계 이름만 보낸다"""

    def __init__(self, host: str = PI_HOST, port: int = ARM_TEST_PORT, timeout: float = TIMEOUT_SEC):
        self.base = f"http://{host}:{port}"
        self.timeout = timeout

    def _req(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read() or b"{}")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
            raise PiError(f"{self.base} 연결 실패: {e}. Pi 에서 팔 시험 패널(arm-ui)이 켜져 있는지 확인") from e

    def cmd(self, name: str, body: dict | None = None) -> str:
        res = self._req(f"/api/{name}", body or {})
        if not res.get("ok"):
            raise PiError(res.get("msg") or f"{name} 거절")
        return str(res.get("msg", ""))

    def state(self) -> dict:
        return self._req(ARM_STATE)

    def connect(self) -> str:
        return self.cmd(ARM_CONNECT, {"stop_panel": True})

    def run(self, steps: list[str], slow: bool = False) -> str:
        return self.cmd(ARM_RUN, {"steps": list(steps), "slow": bool(slow)})

    def stop(self) -> str:
        return self.cmd(ARM_STOP)

    def torque(self, on: bool, joint: int | None = None) -> str:
        return self.cmd(ARM_TORQUE, {"on": bool(on)} if joint is None else {"on": bool(on), "joint": int(joint)})

    def belt(self, on: bool) -> str:
        return self.cmd(ARM_BELT, {"on": bool(on)})


def _summary(st: dict) -> str:
    belt, arm = st["belt"], st["arm"]
    online = sum(1 for j in arm["joints"] if j.get("online"))
    return (f"벨트 {'켜짐' if belt['on'] else '꺼짐'}{' (가상)' if belt['fake'] else ''} | "
            f"팔 {'연결' if arm['connected'] else '끊김'} (모터 응답 {online}/{len(arm['joints'])})"
            f"{' ' + arm['error'] if arm.get('error') else ''}")


def main() -> int:
    ap = argparse.ArgumentParser(description="노트북 → Pi HTTP 연결 확인")
    ap.add_argument("--host", default=PI_HOST)
    ap.add_argument("--port", type=int, default=PI_PORT)
    ap.add_argument("--belt-test", type=float, metavar="초", help="벨트를 이 시간만큼 켰다가 끈다")
    args = ap.parse_args()

    pi = PiClient(args.host, args.port)
    try:
        t0 = time.perf_counter()
        st = pi.status()
        print(f"연결 OK {pi.base}  ({(time.perf_counter() - t0) * 1000:.0f} ms)")
        print(_summary(st))
        if args.belt_test:
            print(pi.belt_on())
            try:
                time.sleep(args.belt_test)
            finally:
                print(pi.belt_off())   # Ctrl+C 로 끊어도 벨트는 끈다
            print(_summary(pi.status()))
    except PiError as e:
        print(f"실패: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
