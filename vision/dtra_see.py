"""보고 판단해서 행동 고르기 — 카메라 인식 결과 → DTRA 스킬 순서 (라우팅 + 모르는 물건 거절).

담당: D (승준, @5Color). 이슈 #33.

비유: 팔이 컵을 집기 전에 "이게 뭐지?"를 먼저 봅니다.
    - 영화관 컵 + 뚜껑 → 집기 → 뚜껑 벗기기 → 붓기 → 버리기
    - 영화관 컵, 뚜껑 없음 → 뚜껑 단계를 건너뜀
    - 등록한 컵과 다른 물건(팝콘통·손·기타) → 집지 않고 기다림 (OOD 거절)
    한 번 본 것으로 바로 움직이지 않고, 같은 판별이 연속 N번 나와야 결정합니다 (흔들림 방지).

카메라는 이 프로그램 하나만 연다. 화면과 판별 결과는 robot_state/ 에 써서 패널(`cam_panel --follow`)이 보여 준다.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("dtra_teach")

CAM_JPEG = Path("robot_state/cam_latest.jpg")
SEE_STATE = Path("robot_state/see_state.json")
REJECT = "OTHER_TRASH"
EMPTY = "EMPTY"


class StableVoter:
    """같은 판별이 연속 n번, 확신 min_conf 이상일 때만 결정을 낸다."""

    def __init__(self, n: int = 3, min_conf: float = 0.5):
        self.n, self.min_conf = int(n), float(min_conf)
        self.last: Optional[str] = None
        self.count = 0

    def feed(self, label: str, conf: float) -> Optional[str]:
        if label not in (EMPTY, REJECT) and conf < self.min_conf:
            label = REJECT                     # 애매하면 집지 않는 쪽으로
        if label == self.last:
            self.count += 1
        else:
            self.last, self.count = label, 1
        return label if self.count >= self.n else None

    def reset(self) -> None:
        self.last, self.count = None, 0


def plan_for(label: str, routes: Dict[str, List[str]]) -> List[str]:
    """판별 이름 → 실행할 스킬 목록. 등록 안 된 이름은 모르는 물건으로 보고 빈 목록 (집지 않음)."""
    return list(routes.get(label, routes.get(REJECT, [])))


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(data)
    for attempt in range(3):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 2:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
                raise
            time.sleep(0.008)


def map_detection_geometry(
    status: str,
    bbox128=None,
    center128=None,
    frame_wh=(640, 480),
    roi_box=None,
) -> Dict[str, object]:
    """128x128 ROI 내부 bbox/center를 전체 프레임 평탄 기하 필드(안 B)로 변환한다."""
    if status in (EMPTY, "UNKNOWN") or not bbox128 or not any(bbox128):
        return {
            "bbox": None,
            "center_px": None,
            "center_norm": None,
            "width": 0,
            "height": 0,
        }
    fw = max(1, int(frame_wh[0]))
    fh = max(1, int(frame_wh[1]))
    ox, oy, cw, ch = roi_box if roi_box is not None else (0, 0, fw, fh)
    sx, sy = cw / 128.0, ch / 128.0
    u0, v0, u1, v1 = bbox128
    x0 = int(round(ox + float(u0) * sx))
    y0 = int(round(oy + float(v0) * sy))
    x1 = int(round(ox + float(u1) * sx))
    y1 = int(round(oy + float(v1) * sy))
    bw = max(0, x1 - x0)
    bh = max(0, y1 - y0)
    if center128 is not None:
        cx_px = ox + float(center128[0]) * sx
        cy_px = oy + float(center128[1]) * sy
    else:
        cx_px = 0.5 * (x0 + x1)
        cy_px = 0.5 * (y0 + y1)
    return {
        "bbox": [x0, y0, x1, y1],
        "center_px": [round(cx_px, 1), round(cy_px, 1)],
        "center_norm": [round(cx_px / fw, 4), round(cy_px / fh, 4)],
        "width": bw,
        "height": bh,
    }


class CameraWatcher(threading.Thread):
    """카메라를 계속 읽어 최신 화면·판별을 들고 있는 스레드.

    - `paused=True` 이면 판별을 쉬고 화면만 내보낸다 (팔이 움직이면 손목 카메라 장면 전체가 바뀌므로).
    - `reset_background()` : 팔이 대기 자세이고 픽업 자리가 비었을 때 빈 화면을 다시 기억.
    """

    def __init__(self, cam, clf, period: float = 0.2, roi=None):
        super().__init__(daemon=True)
        self.roi = roi                     # 판별 구역 (vision/roi.py). None = 화면 전체
        self.cam, self.clf, self.period = cam, clf, float(period)
        self.paused = True
        self.running = True
        self.result = None
        self.result_time = 0.0
        self.decision = ""
        self._bg_req = threading.Event()
        self._bg_done = threading.Event()
        self._lock = threading.Lock()
        CAM_JPEG.parent.mkdir(parents=True, exist_ok=True)

    def reset_background(self, timeout: float = 5.0) -> bool:
        self._bg_done.clear()
        self._bg_req.set()
        return self._bg_done.wait(timeout)

    def latest(self):
        with self._lock:
            return self.result, self.result_time

    def run(self) -> None:
        import cv2

        bg: List[np.ndarray] = []
        last = 0.0
        while self.running:
            ok, bgr = self.cam.read()
            if not ok or bgr is None:
                time.sleep(0.05)
                continue
            from vision.roi import crop

            rgb_c, (ox, oy) = crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.roi)
            rgb = np.ascontiguousarray(rgb_c)
            self._box = (ox, oy, rgb.shape[1], rgb.shape[0])
            if self._bg_req.is_set():
                bg.append(rgb.copy())
                if len(bg) >= 12:
                    self.clf.reset_background(bg)
                    bg = []
                    self._bg_req.clear()
                    with self._lock:
                        self.result = None
                    self._bg_done.set()
            elif not self.paused and time.time() - last >= self.period:
                last = time.time()
                try:
                    r = self.clf.predict(rgb)
                except Exception as e:  # noqa: BLE001 — 판별 실패는 '모름'으로
                    log.debug("판별 실패: %s", e)
                    r = None
                with self._lock:
                    self.result, self.result_time = r, time.time()
            self._publish(bgr)

    def _publish(self, bgr: np.ndarray) -> None:
        import cv2

        r, r_time = self.latest()
        img = bgr.copy()
        h, w = img.shape[:2]
        ox, oy, cw, ch = getattr(self, "_box", (0, 0, w, h))
        if self.roi is not None:
            cv2.rectangle(img, (ox, oy), (ox + cw - 1, oy + ch - 1), (0, 215, 255), 2)
        if r is not None and not self.paused and r.status != EMPTY and any(r.bbox):
            u0, v0, u1, v1 = r.bbox
            sx, sy = cw / 128.0, ch / 128.0
            p0, p1 = (ox + int(u0 * sx), oy + int(v0 * sy)), (ox + int(u1 * sx), oy + int(v1 * sy))
            color = (60, 200, 60) if r.is_cup else (40, 40, 230)
            cv2.rectangle(img, p0, p1, color, 2)
            cv2.putText(img, f"{r.status} {r.confidence:.2f}", (p0[0], max(18, p0[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        try:
            if ok:
                _atomic_write(CAM_JPEG, buf.tobytes())
            if r is None or self.paused:
                res_dict = None
            else:
                geom = map_detection_geometry(
                    r.status,
                    getattr(r, "bbox", None),
                    getattr(r, "center_xy", None),
                    frame_wh=(w, h),
                    roi_box=(ox, oy, cw, ch),
                )
                res_dict = {
                    "status": r.status,
                    "cup_type": r.cup_type,
                    "has_lid": r.has_lid,
                    "confidence": round(float(r.confidence), 3),
                    "is_cup": bool(r.is_cup),
                    "u_geom": round(float(getattr(r, "u_geom", 0.0)), 4),
                    "margin": round(float(getattr(r, "margin", 0.0)), 4),
                    "latency_ms": round(float(r.latency_ms), 1),
                    **geom,
                }
            state = {
                "time": time.time(),
                "result_time": round(float(r_time), 4),
                "paused": self.paused,
                "decision": self.decision,
                "result": res_dict,
            }
            _atomic_write(SEE_STATE, json.dumps(state, ensure_ascii=False).encode("utf-8"))
        except OSError:
            pass
        time.sleep(0.03)

    def stop(self) -> None:
        self.running = False


def wait_for_decision(watcher: CameraWatcher, voter: StableVoter, routes: Dict[str, List[str]],
                      timeout: Optional[float] = None, sleep=time.sleep) -> Optional[str]:
    """빈 자리가 아닌 무언가가 안정적으로 보일 때까지 기다려 판별 이름을 돌려준다 (timeout 이면 None)."""
    voter.reset()
    watcher.paused = False
    seen_t = 0.0
    t_end = None if timeout is None else time.time() + timeout
    while t_end is None or time.time() < t_end:
        r, t = watcher.latest()
        if r is not None and t > seen_t:
            seen_t = t
            label = r.status if r.status in routes or r.status in (EMPTY, REJECT) else REJECT
            got = voter.feed(label, float(r.confidence))
            if got is not None and got != EMPTY:
                return got
        sleep(0.05)
    return None


def wait_until_clear(watcher: CameraWatcher, voter: StableVoter, timeout: Optional[float] = None,
                     sleep=time.sleep) -> bool:
    """거절한 물건이 치워질 때까지 (EMPTY 가 연속으로 보일 때까지) 기다린다."""
    voter.reset()
    watcher.paused = False
    seen_t = 0.0
    t_end = None if timeout is None else time.time() + timeout
    while t_end is None or time.time() < t_end:
        r, t = watcher.latest()
        if r is not None and t > seen_t:
            seen_t = t
            if voter.feed(r.status if r.status == EMPTY else REJECT, 1.0) == EMPTY:
                return True
        sleep(0.05)
    return False
