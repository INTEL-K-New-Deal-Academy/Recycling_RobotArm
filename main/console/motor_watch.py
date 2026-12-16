"""모터 이상 감시 — 팔 시험 패널 상태(1초마다 읽음)에서 온도·부하·응답을 보고 콘솔 화면에 띄울 경고를 만든다.

경고만 한다. 운전을 멈추거나 팔에 명령을 보내지 않는다 (멈출지는 작업자가 정한다).
한 번 튄 값에 경고가 깜빡이지 않게, 같은 이상이 연달아 보일 때만 띄우고 연달아 정상일 때만 지운다.
"""
from __future__ import annotations

import threading

from main.console.pi_link import GRIPPER_ID

# ── 기준값 (CLAUDE.md 4.2). 12/16 실측: 쉴 때 32~34℃, 300 g 컵을 들고 멈췄을 때 부하 최대 324 ──────
TEMP_WARN_C = 50          # 쉬었다 하라고 알림
TEMP_DANGER_C = 60        # 바로 멈추라고 알림. 모터 보호 온도(보통 70℃)보다 낮게 잡음  # TODO: 실기 확인 필요
TEMP_CLEAR_C = 3          # 기준보다 이만큼 식어야 경고를 낮춘다 (기준 근처에서 깜빡이지 않게)
LOAD_WARN = 800           # 부하 0~1000 (1000 = 최대 힘)  # TODO: 실기 확인 필요
ON_COUNT = {"temp": 2, "load": 3, "offline": 3, "torque": 2}   # 이만큼 연달아 보이면 경고 (1초에 한 번 읽음)
OFF_COUNT = 3             # 이만큼 연달아 정상이면 경고를 지운다

DANGER, WARN = "danger", "warn"


class MotorWatch:
    def __init__(self, note=lambda _msg: None):
        self.note = note
        self._lock = threading.Lock()          # Pi 읽기 스레드(update)와 화면 요청 스레드(alerts)가 함께 쓴다
        self._seen: dict[tuple, int] = {}      # 이상이 연달아 보인 횟수
        self._ok: dict[tuple, int] = {}        # 경고가 뜬 뒤 연달아 정상인 횟수
        self._alerts: dict[tuple, dict] = {}   # 지금 떠 있는 경고

    def alerts(self) -> list[dict]:
        """화면에 보낼 경고. 위험한 것부터"""
        with self._lock:
            now = list(self._alerts.values())
        return sorted(now, key=lambda a: a["level"] != DANGER)

    def reset(self) -> None:
        """팔 시험 패널과 연결이 끊겨 모터 상태를 모를 때 (연결 끊김은 콘솔이 따로 알린다)"""
        with self._lock:
            self._seen, self._ok, self._alerts = {}, {}, {}

    def update(self, arm: dict, running: bool) -> None:
        """arm: pi_link._norm() 의 "arm". running: 자동 운전·복귀 중인지"""
        if not arm.get("connected"):
            return self.reset()
        with self._lock:
            notes = self._update(arm, running)
        for msg in notes:      # 알림은 잠금을 푼 뒤에 남긴다 (터미널 출력이 막혀도 화면 요청은 멈추지 않게)
            self.note(msg)

    def _update(self, arm: dict, running: bool) -> list[str]:
        """경고를 새로 고치고 남길 알림을 돌려준다. self._lock 을 잡고 부른다"""
        notes: list[str] = []
        found = self._find(arm.get("joints") or [], running)
        for key in set(self._seen) - set(found):
            del self._seen[key]
        for key, alert in found.items():
            self._seen[key] = self._seen.get(key, 0) + 1
            self._ok.pop(key, None)
            old = self._alerts.get(key)
            if old is None and self._seen[key] < ON_COUNT[key[0]]:
                continue
            if old is None or old["level"] != alert["level"]:
                notes.append(f"모터 경고: {alert['title']} — {alert['hint']}")
            self._alerts[key] = alert
        for key in set(self._alerts) - set(found):
            self._ok[key] = self._ok.get(key, 0) + 1
            if self._ok[key] >= OFF_COUNT:
                notes.append(f"모터 경고 해제: {self._alerts.pop(key)['name']}")
                del self._ok[key]
        return notes

    def _find(self, joints: list[dict], running: bool) -> dict[tuple, dict]:
        found: dict[tuple, dict] = {}
        if joints and not any(j.get("online") for j in joints):
            found[("offline", 0)] = _alert(DANGER, "로봇팔", "로봇팔 모터가 모두 응답하지 않습니다",
                                           "로봇팔 전원과 USB 케이블을 확인한 뒤 팔 시험 패널(arm-ui)을 다시 켜 주세요")
            return found
        for j in joints:
            sid, name = j.get("id"), f"{j.get('name')} 모터"
            if not j.get("online"):
                found[("offline", sid)] = _alert(DANGER, name, f"{name}가 응답하지 않습니다",
                                                 "운전을 정지하고 모터 케이블을 확인해 주세요")
                continue
            temp, load = j.get("temp"), j.get("load")
            level = self._temp_level(("temp", sid), temp)
            if level:
                found[("temp", sid)] = _alert(
                    level, name, f"{name}가 {'너무 뜨겁습니다' if level == DANGER else '뜨거워지고 있습니다'} ({temp}℃)",
                    "바로 정지하고 컵을 꺼낸 뒤 식혀 주세요" if level == DANGER else "지금 컵까지 처리한 뒤 5~10분 쉬어 주세요")
            # 그리퍼는 컵을 쥐는 동안 계속 힘을 주는 것이 정상이라 부하로는 보지 않고 온도로만 본다
            if load is not None and abs(load) >= LOAD_WARN and sid != GRIPPER_ID:
                found[("load", sid)] = _alert(WARN, name, f"{name}에 힘이 많이 걸립니다 ({abs(load) / 10:.0f}%)",
                                              "팔이 어디에 걸렸는지, 컵이 너무 무겁지 않은지 확인해 주세요")
            if running and j.get("torque_enabled") is False:
                found[("torque", sid)] = _alert(DANGER, name, f"운전 중 {name}의 힘이 풀렸습니다",
                                                "운전을 정지하고 팔 상태를 확인해 주세요")
        return found

    def _temp_level(self, key: tuple, temp) -> str | None:
        if temp is None:
            return None
        now = self._alerts.get(key, {}).get("level")      # 이미 경고 중이면 조금 더 식어야 낮춘다
        if temp >= TEMP_DANGER_C - (TEMP_CLEAR_C if now == DANGER else 0):
            return DANGER
        if temp >= TEMP_WARN_C - (TEMP_CLEAR_C if now else 0):
            return WARN
        return None


def _alert(level: str, name: str, title: str, hint: str) -> dict:
    return {"level": level, "name": name, "title": title, "hint": hint}
