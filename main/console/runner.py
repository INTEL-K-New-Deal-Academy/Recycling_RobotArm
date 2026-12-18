"""자동 운전: 벨트 출발 → CAM 1 이 등록 컵을 보면 벨트 정지 → 팔이 티칭한 동작으로 분리 → 벨트 다시 출발.

팔 동작은 Pi 의 팔 시험 패널(arm/arm_ui.py, :8001)에 단계 이름(pick → lid → pour → drop)만 보내 실행한다.
자세·자세별 속도·전체 속도·그리퍼 힘·대기 시간은 모두 팔 시험 패널에 티칭·저장된 값 그대로다 (#108).
벨트 순서는 팔 시험 패널의 「비전 자동 실행」과 같다:
  - 등록 컵 확정 → 벨트를 조금 더 돌린 뒤(팔 시험 패널 자동 실행의 delay 값) 끄기 → 팔 실행
  - 컵을 집으면(pick 끝) 벨트를 다시 켜고, 팔이 처리하는 동안 다음 컵이 오면 벨트를 끄고 기다리게 한다
뚜껑 유무 다시 확인 (#192):
  - 컵이 확정되는 순간은 벨트가 움직이는 중이라 뚜껑 판정이 틀릴 수 있다. 벨트가 멈춘 뒤 CAM 1 판정을 새로 읽어
    그 값으로 뚜껑 단계를 할지 건너뛸지 정한다. 새 판정이 안정되지 않으면 처음 값을 그대로 쓴다.
뚜껑 열림 확인·재시도 (#134):
  - 뚜껑 단계(lid)의 마지막 자세 hook_clear 에 도착한 직후에만 CAM 1 보조 구역 판정을 묻는다.
    그 전에 나온 열림·닫힘 판정은 버린다 (vision_link.lid_verdict 가 투표를 비우고 새 판정만 본다).
  - 열림 → 다음 단계(쏟기). 닫힘·판정 불가 → 뚜껑 단계를 처음부터 다시 (최대 LID_RETRY_MAX 회).
    다시 해도 안 열리거나 구역에 컵이 안 보이면 벨트를 멈추고 작업자에게 알린다 (팔은 컵을 쥔 채 멈춤).
  - 학습 파일·구역이 없거나 뚜껑 단계가 hook_clear 로 끝나지 않으면 확인 없이 진행하고 기록만 남긴다.
로봇팔캠 컵 잡기 확인·재시도는 아직 넣지 않았다.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime

from main.console.pi_link import GRIPPER_ID, POSE_KO, STEP_KO, PiError, moves_since_start, run_label

# ── 콘솔 쪽 값 (팔 동작 값은 여기 두지 않는다 — 팔 시험 패널에 있다) ─────────
BELT_DELAY_DEFAULT = 0.3      # 팔 시험 패널 자동 실행 delay 를 못 읽었을 때만 (2026-12-07 0.8 → 0.3 → 12-10 0.1, #138 → 12-15 0.3, #181·#199)
IGNORE_AFTER_PICK_SEC = 1.5   # 컵을 집은 직후 들고 있는 컵을 새 컵으로 착각하지 않게 (arm_ui 와 같음)  # TODO: 실기 확인 필요
STEP_TIMEOUT_SEC = 90.0       # 단계 하나(pick 등)가 이 시간 안에 끝나지 않으면 멈추고 알림
POLL_SEC = 0.2                # 팔이 움직이는 동안 팔 시험 패널 진행 상태를 묻는 간격
WAIT_POLL_SEC = 0.05          # 컵을 기다리는 동안 비전 판정을 보는 간격 (메모리만 읽음 — 확정 뒤 벨트 정지가 늦지 않게)
STATUS_FAIL_MAX = 3           # 팔이 움직이는 동안 상태 조회가 이만큼 연달아 실패해야 운전을 멈춘다 (Wi-Fi 한 번 흔들림은 참음)
LID_CHECK_POSE = "hook_clear"   # 이 자세에 도착한 직후에만 뚜껑 판정을 쓴다 (뚜껑 단계의 마지막 자세여야 함)
LID_RETRY_MAX = 3              # 뚜껑이 안 열렸을 때 다시 하는 최대 횟수 (CLAUDE.md 1절)
LID_CHECK_SEC = 3.0            # hook_clear 도착 뒤 안정 판정(암캠 300g 반동 안정 포함)을 기다리는 최대 시간
ARRIVAL_SETTLE_SEC = 0.5       # 벨트를 끈 뒤 컵이 완전히 설 때까지 뚜껑 유무 판정을 버리는 시간  # TODO: 실기 확인 필요
ARRIVAL_LID_FRAMES = 3         # 컵이 선 뒤 서로 다른 판정이 연속 이만큼 같아야 뚜껑 유무로 인정
ARRIVAL_LID_SEC = 2.5          # 뚜껑 유무를 다시 확인하는 최대 시간. 넘으면 처음 값을 쓴다  # TODO: 실기 확인 필요
HAS_LID_KO = {True: "뚜껑 있음", False: "뚜껑 없음", None: "뚜껑 모름"}
LID_RESULT_KO = {"open": "열림", "closed": "닫힘", "no_cup": "컵 안 보임", "unknown": "판정 못 함"}


class Stopped(Exception):
    pass


class Runner:
    def __init__(self, arm, vision, store, note):
        self.arm = arm
        self.vision = vision
        self.store = store
        self.note = note                     # 콘솔 활동 기록에 남기는 함수
        self.lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._inject: str | None = None      # --fake 시험용: 'cup' | 'trash'
        self.history: deque = deque(maxlen=30)
        self.state = {"mode": "idle", "phase": "", "step": 0, "total": 0, "step_label": "", "arm_phase": "",
                      "message": "정지됨", "cups_done": 0, "trash_passed": 0, "started_at": None,
                      "current": None, "queued": None, "lid": None}
        self.phases = [STEP_KO["pick"], STEP_KO["lid"], STEP_KO["pour"], STEP_KO["drop"], "마무리"]
        self.last_seq = None
        self.belt = False
        self._belt_off_at = 0.0                # 벨트를 마지막으로 끈 시각 (time.monotonic)
        self.belt_delay = BELT_DELAY_DEFAULT   # 팔 시험 패널 자동 실행 delay (시작·컵 처리 때 받은 상태에서 갱신)
        self._watch_stops = 0                  # 팔 시험 패널이 연락이 끊겨 벨트를 스스로 끈 횟수 (#165), 마지막으로 본 값

    # ── 화면에 보낼 상태 ─────────────────────────────────────────────────
    def snapshot(self) -> dict:
        with self.lock:
            s = dict(self.state)
        s["history"] = list(self.history)
        s["phases"] = list(self.phases)
        return s

    def _set(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)

    # ── 시작 · 정지 ──────────────────────────────────────────────────────
    def start(self) -> str:
        if self._thread and self._thread.is_alive():
            raise RuntimeError("이미 운전 중이거나 로봇팔이 복귀 중입니다")
        if self.snapshot()["mode"] == "releasing":
            raise RuntimeError("컵 꺼내기 중입니다 (그리퍼 힘이 빠져 있음). 「컵 꺼냈어요 → 대기 자세로」를 먼저 눌러 주세요")
        reg = self.store.snapshot()
        if not any(t["kind"] == "target" and t["images"] for t in self.store.all_targets(reg)):
            raise RuntimeError("먼저 타겟 컵을 등록해 주세요 (1단계)")
        if reg["applied_rev"] < 0:
            raise RuntimeError("등록한 컵을 아직 비전에 반영하지 않았습니다. '비전에 반영'을 눌러 주세요")
        if not self.vision.ok:
            raise RuntimeError(self.vision.error or "카메라가 준비되지 않았습니다")
        self.arm.ensure_connected()                 # 연결 안 되면 PiError
        st = self.arm.status()
        if st["arm"]["busy"]:
            raise RuntimeError(f"팔 시험 패널에서 '{st['arm']['busy']}' 실행 중입니다. 끝난 뒤 다시 시작해 주세요")
        if not st["steps"]:
            raise RuntimeError("팔 시험 패널에서 실행할 단계를 읽지 못했습니다")
        if st["teach"]["missing"]:
            raise RuntimeError("팔 시험 패널에 아직 티칭하지 않은 자세가 있습니다: " + ", ".join(st["teach"]["missing"]))
        self.phases = [STEP_KO.get(s, s) for s in st["steps"]] + ["마무리"]
        self._update_belt_delay(st)
        self._watch_stops = int((st.get("belt_watch") or {}).get("stops") or 0)
        self._stop.clear()
        self.last_seq = None
        self._set(mode="running", phase="arm", step=0, total=1, step_label="대기 자세로", arm_phase="준비",
                  current=None, queued=None, lid=None, started_at=time.time(), message="로봇팔을 대기 자세로 옮기는 중")
        self.note("운전 시작: 로봇팔 대기 자세로")
        lid_ok, lid_why = self.vision.lid_ready()
        lid_src = getattr(self.vision, "lid_source", lambda: "cam1")()
        src_ko = "암캠 우선 · CAM 1 백업" if lid_src == "arm_cam" else "CAM 1 백업"
        self.note(f"뚜껑 확인: 켜짐 ({src_ko}, hook_clear 직후 판정, 최대 {LID_RETRY_MAX}회 다시)" if lid_ok
                  else f"뚜껑 확인: 꺼짐 — {lid_why}")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return "운전을 시작했습니다"

    def stop(self, reason: str = "사용자가 정지") -> str:
        self._stop.set()
        errors = []
        for fn in (self.arm.belt_off, self.arm.arm_stop):
            try:
                fn()
            except Exception as e:  # noqa: BLE001 — 정지는 끝까지 시도한다
                errors.append(str(e))
        self.belt = False
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)
        self._set(mode="idle", phase="", queued=None, message=f"정지됨 ({reason})")
        self.note(f"정지: {reason}" + (f" — 일부 명령 실패: {errors[0]}" if errors else ""))
        return "벨트와 로봇팔을 멈췄습니다" + (" (일부 명령 실패, 기록을 확인해 주세요)" if errors else "")

    def release_cup(self) -> str:
        """정지했는데 컵을 쥐고 있을 때: 벨트 끄기 → 그리퍼만 토크 끄기. 나머지 관절은 그 자리를 잡고 있다.
        사람이 그리퍼를 손으로 벌려 컵을 꺼낸 뒤 recover()(「대기 자세로」·「안전하게 끄기」)를 누르면
        그리퍼 토크를 다시 켜고 대기 자세로 간다"""
        if self._thread and self._thread.is_alive():
            raise RuntimeError("운전·복귀 중입니다. 먼저 정지해 주세요")
        self.arm.ensure_connected()
        st = self.arm.status()
        if st["arm"]["busy"]:
            raise RuntimeError(f"팔 시험 패널에서 '{st['arm']['busy']}' 실행 중입니다. 끝난 뒤 눌러 주세요")
        try:
            self.arm.belt_off()
        except Exception:  # noqa: BLE001
            pass
        self.belt = False
        self.arm.torque(False, GRIPPER_ID)
        self._set(mode="releasing", phase="", step=0, step_label="", arm_phase="", current=None, queued=None,
                  message="그리퍼 힘을 뺐습니다. 손으로 그리퍼를 벌려 컵을 꺼낸 뒤 「컵 꺼냈어요 → 대기 자세로」를 눌러 주세요")
        self.note("컵 꺼내기: 그리퍼만 토크 끔 (나머지 관절은 그 자리 유지)")
        return "그리퍼 힘을 뺐습니다. 컵을 꺼낸 뒤 「컵 꺼냈어요 → 대기 자세로」를 눌러 주세요"

    def recover(self, torque_off: bool) -> str:
        """정지·오류 뒤 원상복구: 벨트 끄기 → 티칭한 대기 자세로 → (torque_off 면) 토크 끄기.
        동작 값은 바꾸지 않는다 — 팔 시험 패널의 대기 자세(home)를 그대로 실행한다.
        「컵 꺼내기」 뒤라면 그리퍼 토크를 먼저 다시 켠다 (벌린 그 자리에서 잠긴다)"""
        if self._thread and self._thread.is_alive():
            raise RuntimeError("운전·복귀 중입니다. 먼저 정지해 주세요")
        self.arm.ensure_connected()
        if self.snapshot()["mode"] == "releasing":
            self.arm.torque(True, GRIPPER_ID)
            self.note("컵 꺼냄: 그리퍼 토크 다시 켬")
        st = self.arm.status()
        if st["arm"]["busy"]:
            raise RuntimeError(f"팔 시험 패널에서 '{st['arm']['busy']}' 실행 중입니다. 끝난 뒤 눌러 주세요")
        if "home" in st["teach"]["missing"]:
            raise RuntimeError("팔 시험 패널에 대기 자세(home)가 티칭돼 있지 않습니다")
        what = "대기 자세 → 토크 끄기" if torque_off else "대기 자세로"
        self._stop.clear()
        self._set(mode="recovering", phase="arm", step=0, total=1, step_label="대기 자세로", arm_phase="복귀",
                  current=None, queued=None, message=f"로봇팔을 {what} 옮기는 중" if not torque_off
                  else "로봇팔을 대기 자세로 옮긴 뒤 토크를 끕니다")
        self.note(f"원상복구 시작: {what}")
        self._thread = threading.Thread(target=self._recover, args=(torque_off,), daemon=True)
        self._thread.start()
        return "로봇팔을 대기 자세로 옮깁니다" + (" (도착하면 토크를 끕니다)" if torque_off else "")

    def _recover(self, torque_off: bool) -> None:
        try:
            try:
                self.arm.belt_off()
            except Exception:  # noqa: BLE001 — 벨트는 이미 꺼져 있을 수 있다
                pass
            self.belt = False
            self._run_steps(["home"], [("복귀", "home")], 0)
            if torque_off:
                self.arm.torque(False)
            msg = "대기 자세에서 토크를 껐습니다 — 손으로 움직일 수 있습니다" if torque_off else "대기 자세로 돌아왔습니다"
            self._set(mode="idle", phase="", step=0, step_label="", arm_phase="", message=msg)
            self.note("원상복구 끝: " + msg)
        except Stopped:
            pass
        except Exception as e:  # noqa: BLE001
            self._set(mode="error", phase="", message=f"원상복구를 끝내지 못했습니다: {e}")
            self.note(f"원상복구 실패: {e}")

    def inject(self, what: str) -> str:
        names = {"cup": "컵", "cup_nolid": "컵(뚜껑 없음)", "trash": "기타 쓰레기"}
        if what not in names:
            raise ValueError("cup, cup_nolid 또는 trash")
        self._inject = what
        return f"가상 {names[what]} 도착"

    # ── 벨트 ─────────────────────────────────────────────────────────────
    def _belt(self, on: bool, why: str) -> None:
        if self.belt == on:
            return
        (self.arm.belt_on if on else self.arm.belt_off)()
        self.belt = on
        if not on:
            self._belt_off_at = time.monotonic()
        self.note(f"벨트 {'출발' if on else '정지'} — {why}")

    def _update_belt_delay(self, st: dict) -> None:
        """이미 받아 둔 팔 시험 패널 상태에서 delay 를 꺼내 둔다.
        컵이 확정된 순간에 Pi 에 다시 묻지 않는다 — 그 왕복(수십~수백 ms)만큼 벨트 정지 위치가 흔들렸다"""
        try:
            self.belt_delay = max(0.0, min(5.0, float(st["teach"].get("belt_delay"))))
        except (TypeError, ValueError):
            self.belt_delay = BELT_DELAY_DEFAULT

    def _check_belt_watch(self) -> None:
        """연락이 끊긴 사이 팔 시험 패널이 벨트를 스스로 껐으면(#165) 멈추고 알린다.
        콘솔은 벨트가 돈다고 믿고 컵을 기다리는데 벨트는 서 있으면, 운전이 아무 말 없이 멈춰 버리기 때문이다"""
        try:
            w = self.arm.belt_watch()
        except AttributeError:
            return
        stops = int(w.get("stops") or 0)
        if stops < self._watch_stops:          # 팔 시험 패널을 다시 켜서 횟수가 처음부터 다시 셈
            self._watch_stops = stops
        if stops > self._watch_stops:
            self._watch_stops = stops
            if self.belt:
                msg = (w.get("last") or {}).get("msg") or "팔 시험 패널이 벨트를 스스로 껐습니다"
                raise RuntimeError(f"{msg}. 와이파이·Pi 연결을 확인한 뒤 다시 시작해 주세요")

    def _stop_belt_for_cup(self, ev: dict) -> None:
        """새 컵: 벨트가 돌고 있으면 팔 시험 패널과 같은 시간만큼 더 돌린 뒤 끈다"""
        if self.belt:
            self._wait(self.belt_delay)
        self._belt(False, f"'{ev['label']}' 도착")

    # ── 운전 반복 ────────────────────────────────────────────────────────
    def _wait(self, sec: float) -> None:
        if self._stop.wait(sec):
            raise Stopped

    def _loop(self) -> None:
        try:
            self._run_steps(["home"], [("준비", "home")], 0)       # 티칭한 대기 자세에서 출발
            self._belt(True, "컵 받기")
            self._set(phase="waiting", step=0, step_label="", arm_phase="", message="벨트 가동 중 — 컵을 기다리는 중")
            pending = None
            while not self._stop.is_set():
                ev = pending or self._next_event()
                pending = None
                if ev and ev["kind"] == "target":
                    if self.belt:
                        self._stop_belt_for_cup(ev)
                    pending = self._handle_cup(ev)
                    if pending is None:
                        self._belt(True, "다음 컵 받기")
                elif ev and ev["kind"] == "other":
                    self._count_other(ev)
                    self._belt(True, "기타 쓰레기 통과")
                self._check_belt_watch()
                self._wait(WAIT_POLL_SEC)
        except Stopped:
            pass
        except Exception as e:  # noqa: BLE001 — 멈추고 작업자에게 알린다
            try:
                self.arm.belt_off()
            except Exception:  # noqa: BLE001
                pass
            self.belt = False
            self._set(mode="error", phase="", queued=None, message=f"문제가 생겨 멈췄습니다: {e}")
            self.note(f"운전 중 오류로 정지: {e}")

    def _count_other(self, ev: dict) -> None:
        with self.lock:
            self.state["trash_passed"] += 1
        self.history.appendleft({"t": time.time(), "name": ev["label"], "kind": "other", "result": "통과"})
        self.note(f"기타 쓰레기 통과: {ev['label']}")

    def _next_event(self) -> dict | None:
        if self._inject:
            what, self._inject = self._inject, None
            is_cup = what in ("cup", "cup_nolid")
            reg = self.store.snapshot()["targets"]      # 화면에 보이는 현장 등록만 (기본 등록은 감춤, #176)
            pick = next((t for t in reg if t["kind"] == ("target" if is_cup else "other")), None)
            return {"kind": "target" if is_cup else "other",
                    "label": pick["name"] if pick else ("가상 컵" if is_cup else "가상 쓰레기"),
                    "has_lid": what != "cup_nolid", "seq": None}
        names = self.store.names()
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

    def _recheck_has_lid(self, ev: dict) -> bool | None:
        """벨트가 멈춘 뒤의 새 판정으로 뚜껑 유무를 다시 정한다. 안정되지 않으면 도착할 때 값을 그대로 쓴다"""
        first = ev.get("has_lid")
        if ev.get("seq") is None:                  # 가상 컵(--fake 버튼)은 카메라에 보이지 않는다
            return first
        self._set(message=f"'{ev['label']}' 뚜껑이 있는지 확인 중")
        self._wait(max(0.0, self._belt_off_at + ARRIVAL_SETTLE_SEC - time.monotonic()))
        started = last_ts = time.monotonic()       # 이 뒤에 나온 판정만 센다
        names = self.store.names()
        value, count = None, 0
        while time.monotonic() - started < ARRIVAL_LID_SEC:
            rec = self.vision.recognition(names)
            cup = rec.get("cup") or {}
            ts = time.monotonic() - float(cup.get("age_sec") or 0.0)
            if ts - last_ts > 0.03:                # 같은 판정을 두 번 세지 않는다 (age_sec 는 0.01초 단위로 반올림)
                last_ts = ts
                lid = rec.get("has_lid") if rec.get("kind") == "target" and cup.get("is_cup") else None
                count = 0 if lid is None else count + 1 if lid == value else 1
                value = lid
                if count >= ARRIVAL_LID_FRAMES:
                    self.note(f"뚜껑 유무: 도착할 때 {HAS_LID_KO[first]} → 멈춘 뒤 {HAS_LID_KO[value]}"
                              + ("" if value == first else " (바뀜, 멈춘 뒤 값을 씀)"))
                    return value
            self._wait(WAIT_POLL_SEC)
        self.note(f"뚜껑 유무를 다시 확인하지 못함 — 도착할 때 값({HAS_LID_KO[first]})을 씀")
        return first

    def _handle_cup(self, ev: dict) -> dict | None:
        """컵 하나 처리. 처리하는 동안 다음 등록 컵이 오면 그 이벤트를 돌려준다 (벨트는 꺼 둔 채)"""
        st = self.arm.status()
        self._update_belt_delay(st)
        steps = st["steps"]
        # '뚜껑 없음'으로 판별한 컵은 뚜껑 열기·확인을 건너뛴다 (#146). 모르면(None) 여는 쪽으로
        if self._recheck_has_lid(ev) is False and "lid" in steps:
            steps = [s for s in steps if s != "lid"]
            self.note(f"뚜껑 없는 컵: {ev['label']} — 뚜껑 열기 단계 건너뜀")
        plan = [(STEP_KO.get(s, s), k) for s in steps for k in st["step_poses"].get(s, [])] + [("마무리", "home")]
        self.note(f"등록 컵 도착: {ev['label']} → 분리수거 ({' → '.join(steps)})")
        self._set(phase="arm", current=ev["label"], total=len(plan), queued=None, lid=None,
                  message=f"'{ev['label']}' 분리수거 중")
        t0 = time.time()
        done = 0
        watch = {"picked_at": None, "next": None}
        for s in steps:
            run = [s] + (["home"] if s == "drop" else [])
            n = len(st["step_poses"].get(s, [])) + (1 if s == "drop" else 0)
            if s == "lid":
                self._lid_with_retry(st["step_poses"].get("lid", []), plan[done:done + n], done, watch, ev)
            else:
                self._run_steps(run, plan[done:done + n], done, watch)
            done += n
            if s == "pick":
                watch["picked_at"] = time.time()
                if watch["next"] is None:
                    self._belt(True, "컵을 집음, 다음 컵 받기")
        with self.lock:
            self.state["cups_done"] += 1
        self.history.appendleft({"t": time.time(), "name": ev["label"], "kind": "target",
                                 "result": "분리수거 완료", "sec": round(time.time() - t0, 1)})
        self.note(f"분리수거 완료: {ev['label']} ({time.time() - t0:.0f}초)")
        self._set(phase="waiting", step=0, step_label="", arm_phase="", current=None, queued=None,
                  message="벨트 가동 중 — 다음 컵을 기다리는 중")
        return watch["next"]

    def _lid_with_retry(self, poses: list[str], plan: list[tuple[str, str]], offset: int, watch: dict,
                        ev: dict) -> None:
        """뚜껑 단계 → hook_clear 직후 판정 → 열림이면 끝, 아니면 다시 (최대 LID_RETRY_MAX 회)"""
        ready, why = self.vision.lid_ready()
        if ready and poses[-1:] != [LID_CHECK_POSE]:
            ready, why = False, f"뚜껑 단계 마지막 자세가 {LID_CHECK_POSE} 가 아닙니다 ({' → '.join(poses)})"
        for attempt in range(LID_RETRY_MAX + 1):
            if attempt:
                self._set(message=f"'{ev['label']}' 뚜껑 다시 열기 ({attempt}/{LID_RETRY_MAX})",
                          lid={"phase": "retry", "attempt": attempt, "max": LID_RETRY_MAX})
                self.note(f"뚜껑 다시 열기 {attempt}/{LID_RETRY_MAX}")
            self._run_steps(["lid"], plan, offset, watch)
            if not ready:
                self._set(lid={"phase": "skipped", "why": why})
                self.note(f"뚜껑 확인 없이 진행: {why}")
                return
            # 팔이 hook_clear 에 멈춘 지금부터의 판정만 본다
            self._set(step_label="뚜껑 열림 확인", message=f"'{ev['label']}' 뚜껑이 열렸는지 확인 중",
                      lid={"phase": "checking", "attempt": attempt, "max": LID_RETRY_MAX})
            v = self.vision.lid_verdict(LID_CHECK_SEC, stop=self._stop)
            if self._stop.is_set():
                raise Stopped
            res = v["result"]
            src = v.get("source") or "cam1"
            src_label = "암캠" if src == "arm_cam" else "CAM 1"
            self._set(lid={"phase": "done", "result": res, "source": src,
                           "confidence": float(v.get("confidence") or 0),
                           "attempt": attempt, "max": LID_RETRY_MAX, "t": time.time()})
            self.note(f"뚜껑 확인[{src_label}]: {LID_RESULT_KO.get(res, res)} (확신도 {float(v.get('confidence') or 0):.2f})")
            if res == "open":
                return
            if res == "no_cup":
                self._fail_cup(ev, "뚜껑 확인 구역에 컵이 보이지 않음")
                raise RuntimeError("뚜껑 확인 구역에 컵이 보이지 않습니다 (컵을 놓쳤거나 hook_clear 자세가 구역 밖). "
                                   "팔·컵을 확인해 주세요")
        self._fail_cup(ev, f"뚜껑 {LID_RETRY_MAX}회 다시 해도 안 열림")
        raise RuntimeError(f"뚜껑을 {LID_RETRY_MAX}번 다시 열었지만 열리지 않았습니다. "
                           "「컵 꺼내기」로 컵을 빼고 걸쇠·컵을 확인해 주세요")

    def _fail_cup(self, ev: dict, why: str) -> None:
        self.history.appendleft({"t": time.time(), "name": ev["label"], "kind": "target", "result": f"실패: {why}"})

    def _run_steps(self, run: list[str], plan: list[tuple[str, str]], offset: int, watch: dict | None = None) -> None:
        """팔 시험 패널에 단계 실행을 보내고 끝날 때까지 진행을 화면에 옮긴다"""
        label = run_label(run)
        self.arm.run(run)
        deadline = time.time() + STEP_TIMEOUT_SEC
        fails = 0
        while True:
            self._wait(POLL_SEC)
            try:
                st = self.arm.status()
                fails = 0
            except PiError as e:
                # 상태 조회만 실패 — 팔은 Pi 에서 계속 움직인다. 연달아 STATUS_FAIL_MAX 번이면 멈춘다
                fails += 1
                if fails >= STATUS_FAIL_MAX:
                    raise
                self.note(f"팔 상태 조회 실패 {fails}/{STATUS_FAIL_MAX} — 다시 묻습니다 ({e})")
                if time.time() > deadline:
                    try:
                        self.arm.arm_stop()
                    except Exception:  # noqa: BLE001 — 아래 오류로 멈추고 알린다
                        pass
                    raise RuntimeError(f"'{label}' 동작이 {STEP_TIMEOUT_SEC:.0f}초 안에 끝나지 않았습니다") from e
                continue
            k = min(max(moves_since_start(st["log"], label), 1), len(plan)) if plan else 0
            if plan:
                phase, pose = plan[k - 1]
                self._set(step=offset + k, step_label=POSE_KO.get(pose, pose), arm_phase=phase)
            if watch is not None:
                self._watch_next(watch)
            if not st["arm"]["busy"]:
                break
            if time.time() > deadline:
                self.arm.arm_stop()
                raise RuntimeError(f"'{label}' 동작이 {STEP_TIMEOUT_SEC:.0f}초 안에 끝나지 않았습니다")
        end = (st.get("last_run") or {}).get("end", "끝")
        if end != "끝":
            raise RuntimeError(f"로봇팔이 '{label}' 을(를) 끝까지 하지 못했습니다 ({end}). 팔·컵을 확인한 뒤 다시 시작해 주세요")
        # 그리퍼 과부하 보호 등으로 토크가 풀린 관절이 있으면 실패로 본다 (2026-12-07 실물 시험)
        off = [j.get("name") or j.get("id") for j in st["arm"]["joints"]
               if j.get("online") and j.get("torque_enabled") is False]
        if off:
            raise RuntimeError(f"'{label}' 뒤 토크가 꺼진 관절이 있습니다 ({', '.join(map(str, off))}). "
                               "팔을 확인한 뒤 다시 시작해 주세요")

    def _watch_next(self, watch: dict) -> None:
        """팔이 컵을 처리하는 동안 다음 컵이 오면 벨트를 세워 둔다 (컵을 집은 뒤에만)"""
        if watch["picked_at"] is None or watch["next"] is not None:
            return
        if time.time() - watch["picked_at"] < IGNORE_AFTER_PICK_SEC:
            return
        ev = self._next_event()
        if ev is None:
            return
        if ev["kind"] == "other":
            self._count_other(ev)
            return
        self._stop_belt_for_cup(ev)
        watch["next"] = ev
        self._set(queued=ev["label"])
        self.note(f"다음 컵 대기: {ev['label']}")


def stamp() -> str:
    return datetime.now().strftime("%H:%M:%S")
