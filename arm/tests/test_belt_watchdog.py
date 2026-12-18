"""벨트 연결 감시 시험 (#165) — 원격으로 켠 벨트는 켠 쪽이 연락이 없으면 끈다.

GPIO 없이 가짜 벨트로 시험한다.

    cd arm && python -m pytest tests/test_belt_watchdog.py -q
"""
import json
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import arm_ui as A  # noqa: E402


class FakeBelt:
    def __init__(self):
        self.on = False

    def set(self, on):
        self.on = bool(on)

    def close(self):
        self.on = False


class FakeUI:
    def __init__(self, sec=5.0):
        self.cfg = {"belt_watchdog_sec": sec}
        self.notes = []

    def note(self, msg):
        self.notes.append(msg)


@pytest.fixture
def belt(monkeypatch):
    dev = FakeBelt()

    def plain(on):
        A._BELT["dev"] = dev
        dev.set(on)
        return f"벨트 {'켜기' if on else '끄기'}"

    monkeypatch.setattr(A, "_belt_set_plain", plain)
    monkeypatch.setitem(A._BELT, "dev", None)
    for k, v in {"owner": None, "seen": 0.0, "stops": 0, "last": None}.items():
        monkeypatch.setitem(A._WATCH, k, v)
    yield dev
    A._REQ.key = None


def _remote_on(key="10.0.0.5 Python-urllib/3.12"):
    A._REQ.key = key
    try:
        A.belt_set(True)
    finally:
        A._REQ.key = None


def test_remote_belt_stops_after_silence(belt):
    ui = FakeUI(sec=5.0)
    _remote_on()
    seen = A._WATCH["seen"]
    assert A.belt_watchdog_check(ui, now=seen + 4.0) is None
    assert belt.on
    why = A.belt_watchdog_check(ui, now=seen + 6.0)
    assert why and "10.0.0.5" in why
    assert not belt.on
    assert A._WATCH["owner"] is None and A._WATCH["stops"] == 1
    assert ui.notes == [why]
    assert A.belt_watchdog_check(ui, now=seen + 60.0) is None     # 한 번만 끈다


def test_local_belt_is_not_watched(belt):
    """「비전 자동 실행」처럼 Pi 안에서 켠 벨트 (요청을 보낸 쪽이 없음)"""
    A.belt_set(True)
    assert A._WATCH["owner"] is None
    assert A.belt_watchdog_check(FakeUI(), now=time.monotonic() + 999) is None
    assert belt.on


def test_remote_off_and_release_stop_watching(belt):
    _remote_on()
    A._REQ.key = "10.0.0.5 Python-urllib/3.12"
    A.belt_set(False)
    A._REQ.key = None
    assert A._WATCH["owner"] is None
    _remote_on()
    A.belt_release()
    assert A._WATCH["owner"] is None and not belt.on


def test_zero_disables(belt):
    _remote_on()
    assert A.belt_watchdog_check(FakeUI(sec=0), now=time.monotonic() + 999) is None
    assert belt.on


class StubArmUI:
    """HTTP 처리기 시험용: belt_set 명령과 상태만"""
    def __init__(self):
        self.cfg = {"belt_watchdog_sec": 5.0}

    def cmd(self, name, body):
        if name == "belt_set":
            return A.belt_set(bool(body.get("on")))
        raise ValueError(name)

    def state(self):
        return {"ok": True}

    def note(self, msg):
        pass


def test_http_requests_from_owner_keep_belt_alive(belt):
    ui = StubArmUI()
    server = ThreadingHTTPServer(("127.0.0.1", 0), A.make_handler(ui))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def req(path, body=None, ua="Python-urllib/3.12"):
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(base + path, data=data, headers={"User-Agent": ua},
                                   method="GET" if body is None else "POST")
        with urllib.request.urlopen(r, timeout=3) as resp:
            return json.loads(resp.read())

    try:
        assert req("/api/belt_set", {"on": True})["ok"]
        assert A._WATCH["owner"] == "127.0.0.1 Python-urllib/3.12"
        A._WATCH["seen"] -= 10                       # 10초 전에 마지막으로 연락했다고 치고
        req("/api/state", ua="Mozilla/5.0")          # 다른 쪽(브라우저)의 조회는 연락으로 치지 않는다
        assert time.monotonic() - A._WATCH["seen"] >= 9
        req("/api/state")                            # 켠 쪽의 조회 → 다시 살아 있음
        assert time.monotonic() - A._WATCH["seen"] < 1
        assert A.belt_watchdog_check(ui) is None and belt.on
        assert req("/api/state")                     # 상태에 감시 정보는 ArmUI.state 를 거칠 때만 붙는다
    finally:
        server.shutdown()
        server.server_close()


def test_state_has_belt_watch():
    u = A.ArmUI("fake", None, connect=False)
    st = u.state()
    assert st["belt_watch"]["sec"] == A.belt_watchdog_sec(u.cfg)
    assert {"watching", "stops", "last"} <= set(st["belt_watch"])
