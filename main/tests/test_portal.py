"""핫스팟 키트 모드 (#177): 인터넷 확인 요청 → 콘솔, 화면이 끊긴 휴대폰 내보내기"""
import time

import main.console.portal as P


def make(monkeypatch, idle=0.3):
    monkeypatch.setattr(P, "WATCH_SEC", 0.05)
    monkeypatch.setattr(P, "BYE_DELAY_SEC", 0.01)
    kicked = []
    monkeypatch.setattr(P.Portal, "_kick", lambda self, ip, why: kicked.append(ip))
    return P.Portal("10.42.0.1", lambda _m: None, idle_sec=idle), kicked


def test_probe_redirects_to_console(monkeypatch):
    p, _ = make(monkeypatch)
    to = "http://10.42.0.1/"
    assert p.redirect_for("connectivitycheck.gstatic.com", "/generate_204") == to   # 안드로이드
    assert p.redirect_for("captive.apple.com", "/hotspot-detect.html") == to       # 아이폰
    assert p.redirect_for("10.42.0.1", "/generate_204") == to
    assert p.redirect_for("example.com", "/") == to
    assert p.redirect_for("10.42.0.1", "/") is None
    assert p.redirect_for("10.42.0.1:8080", "/api/state") is None
    assert p.redirect_for("192.168.0.114:8080", "/") is None
    assert p.redirect_for("cgb.local", "/") is None
    p.close()


def test_idle_phone_is_kicked_only_on_hotspot(monkeypatch):
    p, kicked = make(monkeypatch)
    p.touch("10.42.0.23")
    p.touch("192.168.0.29")      # 교육장 Wi-Fi 노트북 — 내보내지 않는다
    p.touch("10.42.0.1")         # Pi 자신
    time.sleep(0.6)
    assert kicked == ["10.42.0.23"]
    p.close()


def test_active_phone_is_kept(monkeypatch):
    p, kicked = make(monkeypatch, idle=0.3)
    for _ in range(8):
        p.touch("10.42.0.30")
        time.sleep(0.1)
    assert kicked == []
    p.close()


def test_bye_kicks_now(monkeypatch):
    p, kicked = make(monkeypatch, idle=60)
    p.touch("10.42.0.40")
    p.bye("10.42.0.40")
    p.bye("127.0.0.1")
    time.sleep(0.1)
    assert kicked == ["10.42.0.40"]
    p.close()
