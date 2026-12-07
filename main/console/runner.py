"""자동 운전: 벨트 출발 → CAM 1 이 등록 컵을 보면 벨트 정지 → 팔이 정해 둔 자세를 차례로 → 벨트 다시 출발.

팔 동작은 지금 팀이 만들어 둔 자세 한 벌(panel/sim_sequence.json, Pi 패널 '전체 흐름 시뮬레이션')을
Pi 패널 /api/sim 으로 한 단계씩 보낸다. 로봇팔캠 확인·재시도(docs/usecase.puml)는 아직 넣지 않았다.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime

# ── 실측해서 바꿀 값 (CLAUDE.md 4.2) ─────────────────────────────────────
ARM_SPEED = 60              # Pi 패널 시뮬레이션 속도 (60 느리게 / 200 보통). 처음 시험은 느리게 (CLAUDE.md 4.3)
BELT_SETTLE_SEC = 0.6       # 벨트를 멈춘 뒤 컵이 멈출 때까지 기다리는 시간  # TODO: 실기 확인 필요
STEP_TIMEOUT_SEC = 30.0     # 한 자세가 이 시간 안에 끝나지 않으면 멈추고 알림
POLL_SEC = 0.2
# sim_sequence.json 단계(1~12) → 화면에 보일 동작 이름. 2026-11-30 패널에서 맞춘 12장면 기준
# TODO: 실기 확인 필요 — 자세가 바뀌면 이 표도 같이 고친다
STEP_LABELS = {
    1: ("준비", "준비 자세"),
    2: ("컵 집기", "컵 쪽으로 내려가기"),
    3: ("컵 집기", "컵 잡기"),
    4: ("컵 집기", "컵 들어올리기"),
    5: ("뚜껑 열기", "걸쇠 쪽으로 돌기"),
    6: ("뚜껑 열기", "걸쇠에 뚜껑 걸기"),
    7: ("뚜껑 열기", "뚜껑 열기"),
    8: ("쏟기", "거름망 통 위로 이동"),
    9: ("쏟기", "컵 기울여 쏟기"),
    10: ("버리기", "쓰레기통 위로 이동"),
    11: ("버리기", "빈 컵 놓기"),
    12: ("마무리", "대기 자세로 돌아가기"),
}
PHASES = ["준비", "컵 집기", "뚜껑 열기", "쏟기", "버리기", "마무리"]


class Stopped(Exception):
    pass


class Runner:
    def __init__(self, pi, vision, store, note):
        self.pi = pi
        self.vision = vision
        self.store = store
        self.note = note                     # 콘솔 활동 기록에 남기는 함수
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._inject: str | None = None      # --fake 시험용: 'cup' | 'trash'
        self.history: deque = deque(maxlen=30)
        self.state = {"mode": "idle", "phase": "", "step": 0, "total": 0, "step_label": "",
                      "message": "정지됨", "cups_done": 0, "trash_passed": 0, "started_at": None,
                      "current": None}
        self.last_seq = None

    # ── 화면에 보낼 상태 ─────────────────────────────────────────────────
    def snapshot(self) -> dict:
        with self.lock:
            s = dict(self.state)
        s["history"] = list(self.history)
        s["phases"] = PHASES
        s["labels"] = {k: v for k, v in STEP_LABELS.items()}
        return s

    def _set(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)

    # ── 시작 · 정지 ──────────────────────────────────────────────────────
    def start(self) -> str:
        if self._thread and self._thread.is_alive():
            raise RuntimeError("이미 운전 중입니다")
        reg = self.store.snapshot()
        if not any(t["kind"] == "target" and t["images"] for t in reg["targets"]):
            raise RuntimeError("먼저 타겟 컵을 등록해 주세요 (1단계)")
        if reg["applied_rev"] < 0:
            raise RuntimeError("등록한 컵을 아직 비전에 반영하지 않았습니다. '비전에 반영'을 눌러 주세요")
        if not self.vision.ok:
            raise RuntimeError(self.vision.error or "카메라가 준비되지 않았습니다")
        st = self.pi.status()                       # 연결 안 되면 PiError
        if not st.get("arm", {}).get("connected"):
            raise RuntimeError("로봇팔이 연결되지 않았습니다. 로봇팔 전원과 USB를 확인해 주세요")
        self._stop.clear()
        self.pi.torque(True, "all")
        self.pi.sim_reset()
        self.pi.belt_on()
        self.last_seq = None
        self._set(mode="running", phase="waiting", step=0, step_label="", current=None,
                  started_at=time.time(), message="벨트 가동 중 — 컵을 기다리는 중")
        self.note("운전 시작: 벨트 출발")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return "운전을 시작했습니다"

    def stop(self, reason: str = "사용자가 정지") -> str:
        self._stop.set()
        errors = []
        for fn in (self.pi.belt_off, self.pi.sim_cancel, self.pi.arm_stop):
            try:
                fn()
            except Exception as e:  # noqa: BLE001 — 정지는 끝까지 시도한다
                errors.append(str(e))
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)
        self._set(mode="idle", phase="", message=f"정지됨 ({reason})")
        self.note(f"정지: {reason}" + (f" — 일부 명령 실패: {errors[0]}" if errors else ""))
        return "벨트와 로봇팔을 멈췄습니다" + (" (일부 명령 실패, 기록을 확인해 주세요)" if errors else "")

    def inject(self, what: str) -> str:
        if what not in ("cup", "trash"):
            raise ValueError("cup 또는 trash")
        self._inject = what
        return f"가상 {'컵' if what == 'cup' else '기타 쓰레기'} 도착"

    # ── 운전 반복 ────────────────────────────────────────────────────────
    def _wait(self, sec: float) -> None:
        if self._stop.wait(sec):
            raise Stopped

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                ev = self._next_event()
                if ev and ev["kind"] == "target":
                    self._handle_cup(ev)
                elif ev and ev["kind"] == "other":
                    with self.lock:
                        self.state["trash_passed"] += 1
                    self.history.appendleft({"t": time.time(), "name": ev["label"], "kind": "other",
                                             "result": "통과"})
                    self.note(f"기타 쓰레기 통과: {ev['label']}")
                self._wait(POLL_SEC)
        except Stopped:
            pass
        except Exception as e:  # noqa: BLE001 — 멈추고 작업자에게 알린다
            try:
                self.pi.belt_off()
            except Exception:  # noqa: BLE001
                pass
            self._set(mode="error", phase="", message=f"문제가 생겨 멈췄습니다: {e}")
            self.note(f"운전 중 오류로 정지: {e}")

    def _next_event(self) -> dict | None:
        if self._inject:
            what, self._inject = self._inject, None
            reg = self.store.snapshot()["targets"]
            pick = next((t for t in reg if t["kind"] == ("target" if what == "cup" else "other")), None)
            return {"kind": "target" if what == "cup" else "other",
                    "label": pick["name"] if pick else ("가상 컵" if what == "cup" else "가상 쓰레기"),
                    "has_lid": True, "seq": None}
        names = {t["id"]: t for t in self.store.snapshot()["targets"]}
        rec = self.vision.recognition(names)
        if not rec.get("ok"):
            return None
        cup = rec["cup"]
        if not cup.get("stable") or cup.get("seq") == self.last_seq:
            return None
        if cup.get("is_cup") and rec.get("kind") == "target":
            self.last_seq = cup.get("seq")
            return {"kind": "target", "label": rec["label"], "has_lid": rec.get("has_lid"), "seq": cup.get("seq")}
        if cup.get("status") == "OTHER_TRASH":
            self.last_seq = cup.get("seq")
            return {"kind": "other", "label": rec["label"], "seq": cup.get("seq")}
        return None

    def _handle_cup(self, ev: dict) -> None:
        self.pi.belt_off()
        self.note(f"등록 컵 도착: {ev['label']} → 벨트 정지")
        self._set(phase="arm", current=ev["label"], message=f"'{ev['label']}' 분리수거 중")
        self._wait(BELT_SETTLE_SEC)
        total = self.pi.status().get("sim", {}).get("total") or len(STEP_LABELS)
        t0 = time.time()
        for i in range(1, total + 1):
            phase, label = STEP_LABELS.get(i, ("동작", f"{i}단계"))
            self._set(step=i, total=total, step_label=label, arm_phase=phase)
            self.pi.sim_step(1, ARM_SPEED)
            deadline = time.time() + STEP_TIMEOUT_SEC
            while True:
                self._wait(POLL_SEC)
                st = self.pi.status()
                sim = st.get("sim", {})
                if not sim.get("running") and sim.get("step") == i:
                    # Pi 패널은 이동이 실패해도 running 을 내린다 → 토크가 풀린 관절이 있으면 실패로 본다
                    # (예: 그리퍼가 컵을 세게 쥐어 과부하 보호로 토크가 꺼짐, 2026-12-07 실물 시험)
                    off = [j.get("name", j.get("id")) for j in st.get("arm", {}).get("joints", [])
                           if j.get("online") and j.get("torque_enabled") is False]
                    if off:
                        raise RuntimeError(f"'{label}' 중 토크가 꺼진 관절이 있습니다 ({', '.join(map(str, off))}). "
                                           "팔을 확인한 뒤 다시 시작해 주세요")
                    break
                if time.time() > deadline:
                    raise RuntimeError(f"'{label}' 동작이 {STEP_TIMEOUT_SEC:.0f}초 안에 끝나지 않았습니다")
        self.pi.sim_reset()
        with self.lock:
            self.state["cups_done"] += 1
        self.history.appendleft({"t": time.time(), "name": ev["label"], "kind": "target",
                                 "result": "분리수거 완료", "sec": round(time.time() - t0, 1)})
        self.note(f"분리수거 완료: {ev['label']} ({time.time() - t0:.0f}초) → 벨트 출발")
        self.pi.belt_on()
        self._set(phase="waiting", step=0, step_label="", arm_phase="", current=None,
                  message="벨트 가동 중 — 다음 컵을 기다리는 중")


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")
