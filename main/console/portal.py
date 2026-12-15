"""핫스팟 키트 모드 (#177) — Pi 가 연 Wi-Fi 에 휴대폰이 붙으면 콘솔을 자동으로 띄우고, 다 쓰면 그 휴대폰을 내보낸다.

흐름
1. 휴대폰이 키트 QR 로 핫스팟(예: CGB-1a2b)에 붙는다.
2. 휴대폰은 인터넷이 되는지 알아보려고 정해진 주소(아이폰 captive.apple.com, 안드로이드 connectivitycheck…)를 연다.
   Pi 의 DNS 가 모든 이름을 Pi(10.42.0.1)로 돌려주고(kit/hotspot.sh), 80 포트는 콘솔(8080)로 넘어오므로
   그 요청이 여기로 온다. 여기서 콘솔 첫 화면으로 보내면(302) 휴대폰이 "네트워크 로그인" 창으로 콘솔을 띄운다.
3. 콘솔 화면은 0.7초마다 /api/state 를 부른다. 그 요청이 IDLE_SEC 동안 끊기면(화면을 닫거나 끔)
   그 휴대폰을 핫스팟에서 내보낸다(cgb-kick: 연결 끊기 + 잠시 다시 못 붙게 막기). 휴대폰은 원래 Wi-Fi·데이터로 돌아간다.
   화면의 「연결 끝내기」 버튼(/api/bye)은 바로 내보낸다.

Pi 핫스팟 자체는 계속 켜 둔다. 다음 사람도 QR 만 찍으면 된다.
"""
from __future__ import annotations

import ipaddress
import subprocess
import threading
import time

IDLE_SEC = 30                 # 콘솔 화면 요청이 이만큼 없으면 그 휴대폰을 내보낸다 (화면 끔·닫음)
BYE_DELAY_SEC = 1.5           # 「연결 끝내기」 응답이 휴대폰에 닿은 뒤 끊는다
WATCH_SEC = 5
KICK_CMD = ["sudo", "-n", "/usr/local/sbin/cgb-kick"]   # kit/hotspot.sh install 이 깔고 sudoers 에 등록한다

# 휴대폰·PC 가 인터넷 확인에 쓰는 주소. 이 경로나 Pi 가 아닌 이름으로 온 요청은 콘솔로 보낸다
PROBE_PATHS = {
    "/generate_204", "/gen_204",                                  # 안드로이드·크롬
    "/hotspot-detect.html", "/library/test/success.html",         # 아이폰·맥
    "/ncsi.txt", "/connecttest.txt", "/redirect",                 # 윈도우
    "/canonical.html", "/success.txt",                            # 파이어폭스·우분투
}


class Portal:
    def __init__(self, host: str, note=print, idle_sec: float = IDLE_SEC):
        self.host = host                                    # 예: 10.42.0.1 (핫스팟에서 Pi 주소)
        self.net = ipaddress.ip_network(f"{host}/24", strict=False)
        self.idle_sec = idle_sec
        self.note = note
        self._seen: dict[str, float] = {}
        self._probes: dict[tuple, float] = {}               # (IP, 이름, 경로) → 마지막으로 남긴 시각                  # 콘솔을 쓰고 있는 휴대폰 IP → 마지막 요청 시각
        self._lock = threading.Lock()
        self._stop = threading.Event()
        threading.Thread(target=self._watch, daemon=True, name="portal-watch").start()

    # ── 1·2. 인터넷 확인 요청을 콘솔로 ─────────────────────────────────
    def redirect_for(self, host_header: str, path: str, ip: str = "") -> str | None:
        """콘솔로 보내야 하는 요청이면 보낼 주소, 아니면 None"""
        name = (host_header or "").rsplit(":", 1)[0].strip("[]").lower()
        if path in PROBE_PATHS or not self._is_ours(name):
            self._log_probe(ip, name, path)
            return f"http://{self.host}/"
        return None

    def _log_probe(self, ip: str, name: str, path: str) -> None:
        """휴대폰이 보낸 인터넷 확인 요청을 남긴다 (기종별로 자동 팝업이 뜨는지 가리려고). 같은 요청은 1분에 한 번만"""
        key, now = (ip, name, path), time.time()
        with self._lock:
            if now - self._probes.get(key, 0) < 60:
                return
            self._probes[key] = now
        self.note(f"인터넷 확인 요청 → 콘솔로: {ip} {name}{path}")

    def _is_ours(self, name: str) -> bool:
        if not name or name == "localhost" or name.endswith(".local"):
            return True
        try:
            ipaddress.ip_address(name)                     # IP 로 직접 들어오면 콘솔 그대로
            return True
        except ValueError:
            return False

    # ── 3. 화면을 닫으면 내보내기 ──────────────────────────────────────
    def mine(self, ip: str) -> bool:
        try:
            return ipaddress.ip_address(ip) in self.net and ip != self.host
        except ValueError:
            return False

    def touch(self, ip: str) -> None:
        """로그인한 콘솔 화면이 상태를 읽을 때마다 부른다"""
        if self.mine(ip):
            with self._lock:
                self._seen[ip] = time.time()

    def bye(self, ip: str) -> None:
        if not self.mine(ip):
            return
        with self._lock:
            self._seen.pop(ip, None)
        threading.Timer(BYE_DELAY_SEC, self._kick, args=(ip, "연결 끝내기")).start()

    def _watch(self) -> None:
        while not self._stop.wait(WATCH_SEC):
            now = time.time()
            with self._lock:
                idle = [ip for ip, t in self._seen.items() if now - t > self.idle_sec]
                for ip in idle:
                    self._seen.pop(ip, None)
            for ip in idle:
                self._kick(ip, f"{int(self.idle_sec)}초 동안 화면 없음")

    def _kick(self, ip: str, why: str) -> None:
        try:
            r = subprocess.run([*KICK_CMD, ip], capture_output=True, text=True, timeout=10)
            msg = (r.stdout or r.stderr).strip().splitlines()
            self.note(f"휴대폰 내보냄 ({why}): {ip} {msg[-1] if msg else ''}".rstrip()
                      if r.returncode == 0 else f"휴대폰 내보내기 실패: {ip} {msg[-1] if msg else r.returncode}")
        except (OSError, subprocess.SubprocessError) as e:
            self.note(f"휴대폰 내보내기 실패: {ip} {e}")

    def close(self) -> None:
        self._stop.set()
