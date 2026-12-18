"""로봇팔 카메라 실시간 패널 — 브라우저 한 화면에 ① 카메라 화면 ② 무엇으로 인식했는지 ③ 팔이 무엇을 하는지.

    python -m vision.cam_panel --camera 2            # 노트북에서 (브라우저가 자동으로 열림)
    python -m vision.cam_panel --camera 2 --fake-cam # 카메라 없이 화면 구성만 확인
    python -m vision.cam_panel --camera 2 --host 0.0.0.0   # 비전 노트북에서 띄우고 같은 네트워크 기기에서도 보기

- ① 카메라: MJPEG 실시간 스트림. 인식한 물체에 상자·이름을 겹쳐 그린다.
- ② 인식: 패널의 1클릭 등록 버튼(또는 사용자 콘솔의 컵 등록, 터미널 `vision.enroll_cups`)으로 등록한
     컵 기억(robot_state/memory/cup_bank.npz)으로 학습 없이 판별한다.
     팔 부착 암캠(`--pause-on-arm-move`)은 팔이 움직이는 동안 판별을 쉰다.
- 메인 프로그램용: GET http://<노트북>:8765/cup → {"status": "paper_cup_with_lid", "has_lid": true,
     "confidence": 0.93, "stable": true, "seq": 1, ...}  (평탄 12키, stable = 같은 판별 연속 3회)
     카메라 두 대면 패널을 두 개 띄운다: 캠1 --role cam1 --port 8765, 암캠 --role arm_cam --port 8766 --bank robot_state/memory/arm_bank.npz
- ③ 행동: `vision.run_dtra_arm` 이 남기는 robot_state/arm_status.json 을 읽어 현재 단계·자세·관절 명령을 보여 준다.
     (팔 포트는 열지 않는다 — 구동 프로그램과 포트를 다투지 않음)
     이 행동 표시(follow 모드·arm_status.json)는 노트북에서 팔을 직접 움직이던 실험 도구용이다.
     시연에서는 Pi 팔 시험 패널(arm/arm_ui.py :8001)이 팔을 잡으므로 이 칸은 비어 있어도 된다 (#127).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

STATUS = Path("robot_state/arm_status.json")
CUP_BANK = Path("robot_state/memory/cup_bank.npz")
CHECK_LID_BANK = Path("robot_state/memory/check_lid_bank.npz")
ARM_CHECK_LID_BANK = Path("robot_state/memory/arm_check_lid_bank.npz")
RECORD_DIR = Path("raw_data/recordings")
RECORD_FPS = 15.0
MOVING_SEC = 1.5          # 상태 파일이 이 시간 안에 바뀌었으면 "움직이는 중"
STREAM_IDLE_SEC = 2.0     # /stream 이 이 시간 동안 화면을 안 가져가면 보는 사람이 없다고 보고 그리기·인코딩을 쉰다
STREAM_DRAW_SEC = 0.05    # 보는 사람이 있을 때 그리기·인코딩 최소 간격 (/stream 은 0.06초마다 가져간다)
CHECK_LID_MIN_CONF = 0.55      # 닫힌해 Ridge 헤드 소프트맥스 확률 최소 확신도 (자동 보정 확률 공간)
CHECK_LID_BURST_FRAMES = 1     # 보조 구역 1클릭당 1장 저장 (내부 ±4px 5방향 이동 증강은 자동 적용)
CHECK_LID_MOTION_THRESH = 4.0  # CAM 1 고정 구역 팔 왕복 감지 64x64 평균 픽셀 변화 임계값
ARM_CHECK_LID_MOTION_THRESH = 10.0  # 손목 부착 암캠은 300g 미세 진동·자동노출로 2.4초 타임아웃(CAM 1 이탈) 방지

SKILL_KO = {"pick": "컵 집기", "lid": "뚜껑 벗기기", "pour": "음료 붓기", "drop": "컵 버리기", "home": "대기 자세로", "babble": "옹알이 (스스로 학습 중)", "test": "학습 시험 (그냥 vs 보정)"}
STATUS_KO = {
    "EMPTY": "비어 있음",
    "OTHER_TRASH": "컵 없음 / 비타깃 (집지 않음)",
    "cup_present": "컵 있음 (파지 확인)",
}


def _unknown_cup(seq: int = 0) -> dict:
    """GET /cup 평탄 12키 기본/만료(UNKNOWN) 스냅샷 (age_sec 제외 11키)."""
    return {
        "status": "UNKNOWN",
        "is_cup": False,
        "has_lid": None,
        "stable": False,
        "confidence": 0.0,
        "bbox": None,
        "center_px": None,
        "center_norm": None,
        "width": 0,
        "height": 0,
        "seq": int(seq),
    }


def _unknown_check_lid(
    has_roi: bool = False,
    roi=None,
    seq: int = 0,
    using_dedicated_bank: bool = False,
) -> dict:
    """GET /check-lid 보조 구역 기본/만료 스냅샷 (`GET /cup` 12키와 완전 독립)."""
    return {
        "has_roi": bool(has_roi),
        "roi": list(roi) if roi is not None else None,
        "status": "UNKNOWN",
        "is_cup": False,
        "has_lid": None,
        "lid_removed": False,
        "stable": False,
        "moving": False,
        "confidence": 0.0,
        "seq": int(seq),
        "using_dedicated_bank": bool(using_dedicated_bank),
        "trained_head": False,
        "cv_acc": None,
        "probs": {},
    }


class AutoBgGuard:
    """카메라 흔들림·조명 급변 시 빈 화면을 자동 재기억하는 안전 감시기.

    - 등록 컵(`is_cup=True`)이나 화면 중앙 물체(팝콘통·컵홀더)는 절대 배경으로 흡수하지 않는다.
    - `is_cup=False` 상태에서 ROI 바깥 테두리(좌·우·상단 가장자리) 절반 이상이 기존 배경과
      동시에 달라지고, 화면이 정지 상태로 `hold_sec` 이상 유지될 때만 전역 시프트로 판정한다.
    """

    def __init__(
        self,
        border_frac_thresh: float = 0.45,
        pixel_diff_thresh: float = 18.0,
        motion_thresh: float = 6.0,
        hold_sec: float = 2.5,
    ) -> None:
        self.border_frac_thresh = float(border_frac_thresh)
        self.pixel_diff_thresh = float(pixel_diff_thresh)
        self.motion_thresh = float(motion_thresh)
        self.hold_sec = float(hold_sec)
        self._prev128: Optional[np.ndarray] = None
        self._since: Optional[float] = None

    def reset(self) -> None:
        self._prev128 = None
        self._since = None

    @staticmethod
    def _border_mask(h: int, w: int) -> np.ndarray:
        """좌·우·상단 가장자리(각 10%) 픽셀 마스크 — 벨트 중앙 물체는 제외하고 전역 이동만 본다."""
        m = np.zeros((h, w), dtype=bool)
        bh = max(2, int(round(h * 0.10)))
        bw = max(2, int(round(w * 0.10)))
        m[:bh, :] = True
        m[:, :bw] = True
        m[:, w - bw :] = True
        return m

    def observe(
        self,
        rgb128: np.ndarray,
        bg128: Optional[np.ndarray],
        is_cup: bool,
        status: str,
        now: Optional[float] = None,
    ) -> bool:
        """전역 카메라 이동·조명 급변이 확정되면 True(자동 BG 재기억 필요)를 반환한다."""
        t = time.time() if now is None else float(now)
        cur = rgb128.astype(np.float32, copy=False)
        prev = self._prev128
        self._prev128 = cur.copy()

        if bg128 is None or is_cup or status in ("EMPTY", "UNKNOWN"):
            self._since = None
            return False

        if prev is None:
            self._since = None
            return False

        motion = float(np.abs(cur - prev).mean())
        if motion >= self.motion_thresh:
            self._since = None
            return False

        bmask = self._border_mask(cur.shape[0], cur.shape[1])
        bg_f = bg128.astype(np.float32, copy=False)
        border_diff = np.abs(cur - bg_f).mean(axis=-1)[bmask]
        changed_frac = float((border_diff > self.pixel_diff_thresh).mean())

        if changed_frac < self.border_frac_thresh:
            self._since = None
            return False

        if self._since is None:
            self._since = t
            return False
        if (t - self._since) >= self.hold_sec:
            self.reset()
            return True
        return False


class Panel:
    def __init__(
        self,
        cam_index: int,
        fake: bool,
        width: int,
        height: int,
        bank: Path,
        follow: bool = False,
        cam_fps: int = 30,
        bg_free: bool = False,
        role: str = "",
        pause_on_arm_move: bool = False,
        lid_bank: Optional[Path] = None,
    ):
        self.follow = follow
        self.bg_free = bool(bg_free)
        self.role = str(role or "").strip()
        self.pause_on_arm_move = bool(pause_on_arm_move)
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._cam_lock = threading.Lock()
        self._clf_lock = threading.Lock()
        self._lid_lock = threading.Lock()
        self._rec_lock = threading.Lock()
        self._recent_rgb: deque[np.ndarray] = deque(maxlen=6)
        self._recent_lid_rgb: deque[np.ndarray] = deque(maxlen=6)
        self._rec_active = False
        self._rec_writer: Optional[cv2.VideoWriter] = None
        self._rec_annot_writer: Optional[cv2.VideoWriter] = None
        self._rec_jsonl_fh = None
        self._rec_path: Optional[Path] = None
        self._rec_annot_path: Optional[Path] = None
        self._rec_jsonl_path: Optional[Path] = None
        self._rec_last_saved: Optional[str] = None
        self._rec_frames = 0
        self._rec_fps = RECORD_FPS
        self._rec_last_ts = 0.0
        self._rec_next_ts = 0.0
        self._rec_size: Optional[tuple[int, int]] = None
        self._arm_cache_mtime: float = -1.0
        self._arm_cache_raw: Optional[dict] = None
        self.width = width
        self.height = height
        self.cam_fps = int(cam_fps)
        self.jpeg: Optional[bytes] = None
        self._viewer_at = 0.0   # /stream 이 마지막으로 화면을 가져간 시각 (monotonic) — 보는 사람이 없으면 그리지 않는다
        self._drawn_at = 0.0
        self.fps = 0.0
        self.recog: dict = {"state": "준비 중"}
        self.want_bg = not self.bg_free
        self.bg_gen = 0
        self.running = True
        from vision.dtra_see import StableVoter
        self.voter = StableVoter(n=3, min_conf=0.5)
        self.auto_bg = AutoBgGuard()
        self._seq: int = 0
        self._active_obj: bool = False
        self._active_is_cup: bool = False
        self._active_center_norm: Optional[tuple[float, float]] = None
        self._entry_hold_frames: int = 0
        self.cup: dict = _unknown_cup(seq=0)
        self._cup_ts: float = time.time()
        self.fake = fake
        self.clf = None
        self.bank = bank
        self.bank_error = ""
        self.cam_index = cam_index
        self.cam_error = ""
        self.roi = None
        self.roi_note = ""
        self.lid_roi = None
        self.lid_roi_note = ""
        self.lid_voter = StableVoter(n=3, min_conf=CHECK_LID_MIN_CONF)
        self._lid_seq: int = 0
        self._lid_active_obj: bool = False
        self._lid_last_status: str = "UNKNOWN"
        self._prev_lid_small: Optional[np.ndarray] = None
        self._lid_motion_thresh: float = (
            ARM_CHECK_LID_MOTION_THRESH if self.role == "arm_cam" else CHECK_LID_MOTION_THRESH
        )
        default_lid_bank = ARM_CHECK_LID_BANK if self.role == "arm_cam" else CHECK_LID_BANK
        self.lid_bank = Path(lid_bank) if lid_bank is not None else default_lid_bank
        self.lid_head = None
        self.check_lid: dict = _unknown_check_lid(has_roi=False, roi=None, seq=0, using_dedicated_bank=False)
        self._lid_ts: float = time.time()
        from vision.pickup_offset import (
            DEFAULT_PICKUP_RLS_PATH,
            CmScaleConfig,
            PickupOffsetRLS,
            cm_scale_path,
            load_cm_scale,
            load_pickup_ref,
            pickup_ref_path,
        )

        self._pickup_ref_path = pickup_ref_path(self.role, self.cam_index)
        self._cm_scale_path = cm_scale_path(self.role, self.cam_index)
        self._pickup_rls_path = DEFAULT_PICKUP_RLS_PATH
        self.pickup_ref = None if fake else load_pickup_ref(self._pickup_ref_path)
        self.cm_scale = (
            CmScaleConfig(px_per_cm_x=24.0 if self.role == "arm_cam" else 35.0, px_per_cm_y=24.0 if self.role == "arm_cam" else 35.0)
            if fake
            else load_cm_scale(self.role or "cam1", self.cam_index, override_path=self._cm_scale_path)
        )
        self.pickup_rls = PickupOffsetRLS() if fake else PickupOffsetRLS.load(self._pickup_rls_path)
        if follow:                      # 구동 프로그램(run_dtra_arm --see)이 연 카메라 화면·판별을 받아 보여 줌
            self.cam = None
            return
        if fake:
            from vision.camera import FakeCameraSource
            self.cam = FakeCameraSource(width=width, height=height, fps=self.cam_fps)
        else:
            from vision.camera import OpenCVCameraSource
            try:
                self.cam = OpenCVCameraSource(index=cam_index, width=width, height=height, fps=self.cam_fps)
            except RuntimeError as e:
                self.cam = None
                self.cam_error = f"{e} — 아래 버튼에서 다른 카메라 번호를 선택하세요"
        if not fake:
            from vision.roi import load_roi
            self.roi = load_roi(cam_index)
            self.lid_roi = load_roi(cam_index, zone="check_lid")
        from vision.cup_classifier import CupClassifierConfig, Stage0CupClassifier
        clf = Stage0CupClassifier(
            cfg=CupClassifierConfig(
                enable_bg_free_resonance=True,
                detect_other_trash=not self.bg_free,
            )
        )
        if bank.exists():
            try:
                clf.load_bank(bank)
            except ValueError as e:
                self.bank_error = str(e)
                self.recog = {"state": "구형 기억 파일 — 아래 버튼으로 새로 학습하세요", "hint": self.bank_error}
        self.clf = clf
        from vision.check_lid_head import CheckLidHead

        # ONNX Stage-0 세션이 있으면 보조 뚜껑 구역도 공유해 추론을 ~4배 가속 (Pi 5 대응).
        # _clf_lock 보호 + self.clf 동적 조회 + last_stage0_e 미오염으로 /retina.jpg 깜빡임·경합·누수 차단.
        def _lid_stage0_fn(rgb128: np.ndarray) -> np.ndarray:
            with self._clf_lock:
                c = self.clf
                sess = c.ort_session if c is not None else None
                if sess is not None:
                    arr = np.transpose(rgb128.astype(np.float32), (2, 0, 1))[None]
                    _, _, _, e_side = sess.run(
                        None,
                        {
                            "agentview_f32": arr,
                            "eye_in_hand_f32": arr,
                            "trace_av_in": c._zero_trace,
                            "trace_eih_in": c._zero_trace,
                            "alpha_scale": c._zero_alpha,
                        },
                    )
                    return e_side[0].astype(np.float32)
                np_s0 = c.np_stage0 if c is not None else clf.np_stage0
            return np_s0.extract(rgb128).astype(np.float32)

        lid_stage0_fn = _lid_stage0_fn if clf.ort_session is not None else None
        lid_head = CheckLidHead(stage0=clf.np_stage0, stage0_fn=lid_stage0_fn)
        if (not fake) and self.lid_bank.exists():
            loaded_lid = False
            try:
                loaded_lid = bool(lid_head.load(self.lid_bank))
            except (OSError, ValueError, KeyError):
                loaded_lid = False
            if not loaded_lid:
                self.lid_roi_note = (
                    "구형 뚜껑 학습 파일 — 최신 버전(v5)으로 [빈 구역 / 닫힘 / 해제됨]을 다시 학습해 주세요"
                )
        self.lid_head = lid_head
        self.check_lid = _unknown_check_lid(
            has_roi=self.lid_roi is not None,
            roi=self.lid_roi,
            seq=0,
            using_dedicated_bank=bool(lid_head.is_ready),
        )

    def _invalidate_cup_locked(self, clear_active: bool = False) -> None:
        self.voter.reset()
        self._entry_hold_frames = 0
        if clear_active:
            self._active_obj = False
            self._active_is_cup = False
            self._active_center_norm = None
        self.cup = _unknown_cup(seq=self._seq)
        self._cup_ts = time.time()

    def request_bg_reset(self) -> None:
        """빈 화면 재기억 요청: 진행 중 버스트 폐기 + 투표·/cup 상태 즉시 무효화."""
        with self._state_lock:
            self.bg_gen += 1
            self.want_bg = not self.bg_free
            self._invalidate_cup_locked(clear_active=True)

    def set_bg_free(self, on: Optional[bool] = None) -> dict:
        """배경 무관 공명(Option A) <-> 하이브리드(Option B) 모드를 실시간 전환한다."""
        if self.follow or self.clf is None:
            raise ValueError("배경 모드 전환을 지원하지 않는 모드입니다.")
        with self._state_lock:
            target = (not self.bg_free) if on is None else bool(on)
            self.bg_free = target
            self.bg_gen += 1
            has_bg = self.clf.bg_side is not None and self.clf.bg_e_side is not None
            self.want_bg = False if target else (not has_bg)
            self._invalidate_cup_locked(clear_active=True)
        with self._clf_lock:
            self.clf.cfg.enable_bg_free_resonance = True
            self.clf.cfg.detect_other_trash = not target
        return {"ok": True, "bg_free": target}

    def add_bg_mode_live(self) -> dict:
        """기존 배경 기억을 지우지 않고 현재 빈 화면(조명·그림자·보드 변화)을 다중 배경 뱅크에 1클릭 추가한다."""
        if self.follow or self.clf is None:
            raise ValueError("배경 추가를 지원하지 않는 모드입니다.")
        with self._state_lock:
            frames = list(self._recent_rgb)[-6:]
        if not frames:
            raise ValueError("아직 카메라 프레임이 들어오지 않았습니다.")
        with self._clf_lock:
            n_modes = self.clf.add_background_mode(frames)
            max_modes = int(self.clf.max_bg_modes)
        with self._state_lock:
            self.voter.reset()
        return {"ok": True, "bg_modes": n_modes, "max_bg_modes": max_modes}

    # ── 팔 상태 (run_dtra_arm / adaptive_hook 이 쓰는 파일, mtime 캐시) ───
    def arm_state(self) -> dict:
        try:
            st = STATUS.stat()
            if st.st_mtime != self._arm_cache_mtime or self._arm_cache_raw is None:
                self._arm_cache_raw = json.loads(STATUS.read_text(encoding="utf-8"))
                self._arm_cache_mtime = st.st_mtime
            d = dict(self._arm_cache_raw)
        except (OSError, ValueError):
            self._arm_cache_mtime = -1.0
            self._arm_cache_raw = None
            return {"state": "구동 프로그램 꺼짐", "moving": False}
        ts = float(d.get("time", d.get("ts", 0.0)) or 0.0)
        age = max(0.0, time.time() - ts)
        explicit_moving = d.get("moving")
        d["moving"] = (False if explicit_moving is False else (age < MOVING_SEC))
        d["skill_ko"] = SKILL_KO.get(d.get("skill", ""), d.get("skill", ""))
        d["state"] = "움직이는 중" if d["moving"] else f"멈춤 (마지막 동작 {age:.0f}초 전)"
        return d

    # ── 카메라·인식 루프 ────────────────────────────────────────────────
    def follow_loop(self) -> None:
        from vision.dtra_see import CAM_JPEG, SEE_STATE

        n, t_fps, last_mtime, last_res_time = 0, time.time(), 0.0, 0.0
        while self.running:
            try:
                m = CAM_JPEG.stat().st_mtime
                if m != last_mtime:
                    last_mtime = m
                    with self.lock:
                        self.jpeg = CAM_JPEG.read_bytes()
                    n += 1
                d = json.loads(SEE_STATE.read_text(encoding="utf-8"))
                r = d.get("result")
                if time.time() - d.get("time", 0) > 3:
                    with self._state_lock:
                        self._invalidate_cup_locked()
                        self.recog = {"state": "구동 프로그램 카메라 꺼짐", "hint": "python -m vision.run_dtra_arm --port COM8 --see"}
                elif d.get("paused"):
                    with self._state_lock:
                        self._invalidate_cup_locked()
                        self.recog = {"state": "팔이 움직이는 중 — 판별 쉼", "decision": d.get("decision")}
                elif r:
                    res_time = float(d.get("result_time") or d.get("time") or 0.0)
                    if res_time > last_res_time:
                        last_res_time = res_time
                        self._update_cup(
                            r["status"],
                            r["has_lid"],
                            float(r["confidence"]),
                            bool(r["is_cup"]),
                            geom={
                                "bbox": r.get("bbox"),
                                "center_px": r.get("center_px"),
                                "center_norm": r.get("center_norm"),
                                "width": int(r.get("width", 0) or 0),
                                "height": int(r.get("height", 0) or 0),
                            },
                        )
                    with self._state_lock:
                        self.recog = {
                            "state": "판별 중",
                            "label": STATUS_KO.get(r["status"], r["status"]),
                            "cup_type": r.get("cup_type"),
                            "lid": None if r["has_lid"] is None else ("뚜껑 있음" if r["has_lid"] else "뚜껑 없음"),
                            "confidence": r["confidence"],
                            "u_geom": r.get("u_geom"),
                            "margin": r.get("margin"),
                            "latency_ms": r["latency_ms"],
                            "decision": d.get("decision"),
                        }
                else:
                    with self._state_lock:
                        self._invalidate_cup_locked()
                        self.recog = {"state": d.get("decision") or "준비 중", "decision": d.get("decision")}
            except (OSError, ValueError):
                with self._state_lock:
                    self.recog = {"state": "구동 프로그램 기다리는 중", "hint": "python -m vision.run_dtra_arm --port COM8 --see"}
            if time.time() - t_fps >= 1.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()
            time.sleep(0.05)

    def loop(self) -> None:
        if self.follow:
            return self.follow_loop()
        last_rec, last_lid_rec, n, t_fps = 0.0, 0.0, 0, time.time()
        bg_frames: List[np.ndarray] = []
        bg_seen_gen = -1
        res = None
        dets: list = []
        lid_res = None
        prev_was_empty = False
        while self.running:
            with self._cam_lock:
                cam = self.cam
                ok, bgr = cam.read() if cam is not None else (False, None)
            if not ok or bgr is None:
                time.sleep(0.05)
                continue
            raw_bgr = bgr.copy() if self._rec_active else None
            from vision.roi import crop
            with self._state_lock:
                cur_roi = self.roi
                cur_lid_roi = self.lid_roi
                cur_bg_free = self.bg_free
                cur_want_bg = False if cur_bg_free else self.want_bg
                cur_bg_gen = self.bg_gen
            if cur_bg_gen != bg_seen_gen:
                bg_frames = []
                bg_seen_gen = cur_bg_gen
                res = None
                dets = []
                prev_was_empty = False
                self.auto_bg.reset()
            rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb, (ox, oy) = crop(rgb_full, cur_roi)   # 주 판별 구역 (벨트)
            rgb = np.ascontiguousarray(rgb)
            lid_rgb = None
            lid_box = None
            if cur_lid_roi is not None:
                lid_crop, (lox, loy) = crop(rgb_full, cur_lid_roi)
                lid_rgb = np.ascontiguousarray(lid_crop)
                lid_box = (lox, loy, lid_rgb.shape[1], lid_rgb.shape[0])
            else:
                lid_res = None
                with self._state_lock:
                    self._prev_lid_small = None
            with self._state_lock:
                self._recent_rgb.append(rgb.copy())
                if lid_rgb is not None:
                    self._recent_lid_rgb.append(lid_rgb.copy())
            arm = self.arm_state()
            if self.clf is None:
                with self._state_lock:
                    self.recog = {"state": "분류기 미초기화"}
            elif cur_want_bg:
                bg_frames.append(rgb.copy())
                with self._state_lock:
                    self.recog = {"state": f"빈 화면·잡음 기억 중… ({len(bg_frames)}/24, 컵을 치워 주세요)"}
                if len(bg_frames) >= 24:
                    with self._clf_lock:
                        self.clf.reset_background(bg_frames)
                    bg_frames, res, dets = [], None, []
                    prev_was_empty = True
                    self.auto_bg.reset()
                    with self._state_lock:
                        if self.bg_gen == cur_bg_gen:
                            self.want_bg = False
            elif not self.clf.keys:
                with self._state_lock:
                    if self.bank_error:
                        self.recog = {"state": "구형 기억 파일 — 아래 1클릭 학습 필요", "hint": self.bank_error}
                    else:
                        self.recog = {"state": "컵 미등록 — 컵을 올려두고 아래 [+ 뚜껑O/X] 버튼을 누르세요"}
            elif self.pause_on_arm_move and arm["moving"]:
                res = None
                dets = []
                prev_was_empty = False
                self.auto_bg.reset()
                with self._state_lock:
                    self._invalidate_cup_locked(clear_active=True)
                    self.recog = {"state": "팔이 움직이는 중 — 판별 쉼"}
            elif time.time() - last_rec > 0.1:
                last_rec = time.time()
                try:
                    # Option A(배경 무관 공명) vs Option B(하이브리드 V2 다중 탐지 + 드리프트 시 배경 무관 구제)
                    with self._clf_lock:
                        if cur_bg_free:
                            dets = self.clf.predict_bg_free(rgb)
                            bg_side_ref = None
                        else:
                            dets = self.clf.predict_multi(rgb, update_background=prev_was_empty)
                            bg_side_ref = self.clf.bg_side
                        rgb128 = self.clf._prep_rgb128(rgb)
                    res = dets[0]
                    prev_was_empty = res.status == "EMPTY"
                    if (not cur_bg_free) and self.auto_bg.observe(rgb128, bg_side_ref, bool(res.is_cup), res.status):
                        res = None
                        dets = []
                        prev_was_empty = False
                        self.request_bg_reset()
                        with self._state_lock:
                            self.recog = {
                                "state": "카메라 이동·조명 급변 감지 — 빈 화면 자동 재기억 중…",
                                "decision": "자동 배경 복구",
                            }
                        if self._want_draw(raw_bgr is not None):
                            self._draw(bgr, None, arm, (ox, oy, rgb.shape[1], rgb.shape[0]), roi=cur_roi)
                        if raw_bgr is not None:
                            self._maybe_record_frame(raw_bgr, annot_bgr=bgr, cup=self.cup_state(), roi=cur_roi)
                        continue
                    h_f, w_f = bgr.shape[:2]
                    self._update_cup(
                        res.status,
                        res.has_lid,
                        float(res.confidence),
                        bool(res.is_cup),
                        bbox128=res.bbox,
                        center128=res.center_xy,
                        frame_wh=(w_f, h_f),
                        roi_box=(ox, oy, rgb.shape[1], rgb.shape[0]),
                        margin=float(res.margin),
                    )
                    with self._state_lock:
                        self.recog = {
                            "state": "판별 중",
                            "label": STATUS_KO.get(res.status, res.status),
                            "cup_type": res.cup_type,
                            "lid": None if res.has_lid is None else ("뚜껑 있음" if res.has_lid else "뚜껑 없음"),
                            "confidence": round(float(res.confidence), 2),
                            "u_geom": round(float(res.u_geom), 3),
                            "margin": round(float(res.margin), 3),
                            "latency_ms": round(float(res.latency_ms), 1),
                            "is_cup": bool(res.is_cup),
                            "num_objects": len([d for d in dets if d.status != "EMPTY"]),
                        }
                except Exception as e:  # noqa: BLE001 — 패널은 멈추지 않는다
                    res = None
                    dets = []
                    with self._state_lock:
                        self.recog = {"state": "판별 오류", "hint": str(e)}
            # 보조 ROI(`check_lid`, CAM 1 및 arm_cam 공통): 지정된 경우에만 10Hz 독립 추론 + 움직임 게이트 (미지정 시 0ms)
            if lid_rgb is not None and (time.time() - last_lid_rec > 0.1):
                last_lid_rec = time.time()
                if self.pause_on_arm_move and arm["moving"]:
                    lid_res = None
                    with self._lid_lock:
                        head_m = self.lid_head
                        ded_m = bool(head_m is not None and head_m.is_ready)
                        tr_m = bool(head_m is not None and head_m.is_trained)
                        cv_m = head_m.cv_acc if head_m is not None else None
                    self._mark_check_lid_moving(
                        roi=cur_lid_roi,
                        using_dedicated_bank=ded_m,
                        trained_head=tr_m,
                        cv_acc=cv_m,
                    )
                else:
                    try:
                        lid_res = self._process_check_lid_frame(lid_rgb, roi=cur_lid_roi)
                    except Exception:  # noqa: BLE001 — 보조 구역 오류가 주 벨트 루프를 멈추지 않음
                        lid_res = None
            if self._want_draw(raw_bgr is not None):
                self._draw(
                    bgr,
                    dets if dets else res,
                    arm,
                    (ox, oy, rgb.shape[1], rgb.shape[0]),
                    roi=cur_roi,
                    lid_res=lid_res,
                    lid_box=lid_box,
                    lid_roi=cur_lid_roi,
                )
            if raw_bgr is not None:
                self._maybe_record_frame(raw_bgr, annot_bgr=bgr, cup=self.cup_state(), roi=cur_roi)
            n += 1
            if time.time() - t_fps >= 1.0:
                self.fps, n, t_fps = n / (time.time() - t_fps), 0, time.time()

    def _want_draw(self, recording: bool) -> bool:
        """화면 그리기·JPEG 인코딩(프레임당 2~4ms)을 할지.
        녹화 중이면 매 프레임(_annot 영상에 그린 프레임이 필요). 아니면 /stream 을 보는 사람이 있을 때만,
        스트림이 가져가는 만큼(STREAM_DRAW_SEC 간격)만 — 콘솔은 이 화면이 아니라 원본 프레임을 쓴다"""
        if recording:
            return True
        now = time.monotonic()
        if now - self._viewer_at > STREAM_IDLE_SEC or now - self._drawn_at < STREAM_DRAW_SEC:
            return False
        self._drawn_at = now
        return True

    def _draw(self, bgr: np.ndarray, res, arm: dict, box=None, roi=None, lid_res=None, lid_box=None, lid_roi=None) -> None:
        h0, w0 = bgr.shape[:2]
        ox, oy, cw, ch = box if box is not None else (0, 0, w0, h0)
        # 저해상도(예: 320x240 암캠) 입력이라도 디스플레이 오버레이 글씨가 뭉개지지 않도록 640폭 기준으로 선명하게 렌더링
        disp = bgr
        scale_d = 1.0
        if w0 < 640 and w0 > 0:
            scale_d = 640.0 / float(w0)
            disp = cv2.resize(bgr, (int(round(w0 * scale_d)), int(round(h0 * scale_d))), interpolation=cv2.INTER_LINEAR)
        h, w = disp.shape[:2]
        d_ox = int(round(ox * scale_d))
        d_oy = int(round(oy * scale_d))
        d_cw = max(1, int(round(cw * scale_d)))
        d_ch = max(1, int(round(ch * scale_d)))

        with self._state_lock:
            pref = self.pickup_ref
        if pref is not None:                             # 픽업 기준점 (시안 십자선, 설정된 경우에만 표시)
            px = int(round(pref.ref_center_norm[0] * w))
            py = int(round(pref.ref_center_norm[1] * h))
            cv2.drawMarker(disp, (px, py), (255, 220, 40), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)

        if self.role != "arm_cam":
            if roi is not None:                          # 판별 구역 (노란 테두리)
                cv2.rectangle(disp, (d_ox, d_oy), (d_ox + d_cw - 1, d_oy + d_ch - 1), (0, 215, 255), 2)
                # "ROI" 배지는 우측 하단 안쪽에 배치해 상단 컵 라벨과 절대 겹치지 않게 분리
                roi_lbl = "ROI"
                (rw, rh), rbase = cv2.getTextSize(roi_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                rx1 = min(w - 2, d_ox + d_cw - 3)
                ry1 = min(h - 2, d_oy + d_ch - 3)
                rx0 = max(2, rx1 - rw - 8)
                ry0 = max(2, ry1 - rh - rbase - 4)
                cv2.rectangle(disp, (rx0, ry0), (rx1, ry1), (0, 175, 220), -1)
                cv2.putText(disp, roi_lbl, (rx0 + 4, ry1 - rbase - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (15, 15, 15), 1, cv2.LINE_AA)

            items = res if isinstance(res, list) else ([res] if res is not None else [])
            sx, sy = d_cw / 128.0, d_ch / 128.0
            for item in items:
                # 화면 오버레이(어노테이션)는 등록 컵(is_cup=True)만 깔끔하게 표시하고,
                # 비컵/오답(OTHER_TRASH)은 박스 없이 우측 상태창·GET /cup·.jsonl 로그에만 기록한다.
                if item is None or (not item.is_cup) or not any(item.bbox):
                    continue
                u0, v0, u1, v1 = item.bbox
                p0 = (d_ox + int(u0 * sx), d_oy + int(v0 * sy))
                p1 = (d_ox + int(u1 * sx), d_oy + int(v1 * sy))
                color = (60, 210, 80)
                cv2.rectangle(disp, p0, p1, color, 2)

                lbl = f"{item.status} {item.confidence:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                fscale = 0.58
                (tw, th), tbase = cv2.getTextSize(lbl, font, fscale, 2)
                pad_x, pad_y = 6, 4
                pill_w = tw + 2 * pad_x
                pill_h = th + tbase + 2 * pad_y
                # 박스 바로 위 여백이 충분하면 바깥 위쪽에, 화면 상단에 딱 붙었으면 박스 안쪽 상단(테두리 아래 4px)에 배치
                lx0 = max(2, min(p0[0], w - pill_w - 2))
                if p0[1] - pill_h - 4 >= 2:
                    ly1 = p0[1] - 4
                    ly0 = ly1 - pill_h
                else:
                    ly0 = min(h - pill_h - 2, p0[1] + 4)
                    ly1 = ly0 + pill_h
                cv2.rectangle(disp, (lx0, ly0), (lx0 + pill_w, ly1), (22, 130, 52), -1)
                cv2.putText(disp, lbl, (lx0 + pad_x, ly1 - pad_y - tbase + 1), font, fscale, (255, 255, 255), 2, cv2.LINE_AA)

        # 보조 뚜껑 확인 구역 (`check_lid`, 시안 테두리 + 우측 하단 LID ROI 배지)
        if lid_roi is not None and lid_box is not None:
            lox, loy, lcw, lch = lid_box
            dl_ox = int(round(lox * scale_d))
            dl_oy = int(round(loy * scale_d))
            dl_cw = max(1, int(round(lcw * scale_d)))
            dl_ch = max(1, int(round(lch * scale_d)))
            cv2.rectangle(disp, (dl_ox, dl_oy), (dl_ox + dl_cw - 1, dl_oy + dl_ch - 1), (235, 195, 35), 2)
            lroi_lbl = "LID ROI"
            (lrw, lrh), lrbase = cv2.getTextSize(lroi_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            lrx1 = min(w - 2, dl_ox + dl_cw - 3)
            lry1 = min(h - 2, dl_oy + dl_ch - 3)
            lrx0 = max(2, lrx1 - lrw - 8)
            lry0 = max(2, lry1 - lrh - lrbase - 4)
            cv2.rectangle(disp, (lrx0, lry0), (lrx1, lry1), (210, 170, 25), -1)
            cv2.putText(disp, lroi_lbl, (lrx0 + 4, lry1 - lrbase - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (15, 15, 15), 1, cv2.LINE_AA)
            if (
                lid_res is not None
                and lid_res.is_cup
                and float(lid_res.confidence) >= self.lid_voter.min_conf
            ):
                if lid_res.has_lid is False:
                    lcol, lbg, llbl = (240, 200, 40), (165, 130, 15), f"LID OPEN {lid_res.confidence:.2f}"
                elif lid_res.has_lid is True:
                    suffix = " (RETRY)" if getattr(lid_res, "ambiguous_lid", False) else ""
                    lcol, lbg, llbl = (40, 165, 255), (20, 105, 195), f"LID CLOSED {lid_res.confidence:.2f}{suffix}"
                else:
                    lcol, lbg, llbl = (60, 210, 80), (22, 130, 52), f"{lid_res.status} {lid_res.confidence:.2f}"
                cv2.rectangle(disp, (dl_ox + 2, dl_oy + 2), (dl_ox + dl_cw - 3, dl_oy + dl_ch - 3), lcol, 2)
                (ltw, lth), ltbase = cv2.getTextSize(llbl, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
                lpw, lph = ltw + 12, lth + ltbase + 8
                llx0 = max(2, min(dl_ox, w - lpw - 2))
                lly0 = dl_oy - lph - 4 if (dl_oy - lph - 4 >= 2) else min(h - lph - 2, dl_oy + 4)
                lly1 = lly0 + lph
                cv2.rectangle(disp, (llx0, lly0), (llx0 + lpw, lly1), lbg, -1)
                cv2.putText(disp, llbl, (llx0 + 6, lly1 - 4 - ltbase + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

        tag = f"{arm.get('skill', '-')} {'MOVING' if arm.get('moving') else 'idle'}  {self.fps:.0f} fps"
        (fw, fh), fbase = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.rectangle(disp, (4, h - fh - fbase - 10), (14 + fw, h - 4), (20, 24, 30), -1)
        cv2.putText(disp, tag, (9, h - fbase - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 245), 1, cv2.LINE_AA)
        if disp is not bgr:
            # _annot.mp4 녹화가 원본 해상도를 기대할 수 있으므로 원본 bgr에도 리사이즈 반영
            bgr[:] = cv2.resize(disp, (w0, h0), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            with self.lock:
                self.jpeg = buf.tobytes()

    def _update_cup(
        self,
        status: str,
        has_lid,
        conf: float,
        is_cup: bool,
        bbox128=None,
        center128=None,
        frame_wh=(640, 480),
        roi_box=None,
        geom: Optional[dict] = None,
        margin: Optional[float] = None,
    ) -> None:
        """메인 프로그램용 평탄 12키 결과. 저신뢰(<min_conf)는 투표 전 OTHER_TRASH로 일관 강등한다."""
        from vision.dtra_see import map_detection_geometry

        conf_f = float(conf)
        eff_status = (
            "OTHER_TRASH"
            if (status not in ("EMPTY", "OTHER_TRASH", "UNKNOWN") and conf_f < self.voter.min_conf)
            else status
        )
        eff_is_cup = bool(is_cup) and eff_status not in ("EMPTY", "OTHER_TRASH", "UNKNOWN")
        eff_has_lid = has_lid if eff_is_cup else None

        if geom is None:
            geom = map_detection_geometry(
                status=eff_status,
                bbox128=bbox128,
                center128=center128,
                frame_wh=frame_wh,
                roi_box=roi_box,
            )
        elif eff_status in ("EMPTY", "UNKNOWN"):
            geom = {"bbox": None, "center_px": None, "center_norm": None, "width": 0, "height": 0}

        with self._state_lock:
            cn = geom.get("center_norm")
            cn_xy = (float(cn[0]), float(cn[1])) if isinstance(cn, (list, tuple)) and len(cn) == 2 else None
            # ROI가 좁을 때(예: 폭 0.286)도 연속 컵 위치 점프를 감지하도록 ROI 크기 대비 상대 거리로 계산
            roi_w = max(0.08, float(self.roi[2] - self.roi[0])) if self.roi is not None else 1.0
            roi_h = max(0.08, float(self.roi[3] - self.roi[1])) if self.roi is not None else 1.0
            jumped = False
            if self._active_center_norm is not None and cn_xy is not None:
                dx = (cn_xy[0] - self._active_center_norm[0]) / roi_w
                dy = (cn_xy[1] - self._active_center_norm[1]) / roi_h
                if math.hypot(dx, dy) >= 0.30:
                    jumped = True
            # ROI 좌/우 진입 경계에 반쯤 걸린 채 뚜껑 O/X 마진이 낮을 때는 최대 3프레임(0.3초) 투표를 보류해
            # 진입 순간 1회성 뚜껑 오탐이 그대로 확정되는 사고를 막는다 (정지/안정 상태 교착 방지 상한 3프레임).
            edge_clipped = (
                bbox128 is not None
                and len(bbox128) == 4
                and any(bbox128)
                and (int(bbox128[0]) <= 2 or int(bbox128[2]) >= 125)
            )
            if (
                eff_is_cup
                and eff_has_lid is not None
                and edge_clipped
                and margin is not None
                and float(margin) < 0.22
                and self._entry_hold_frames < 3
            ):
                self._entry_hold_frames += 1
                self.voter.reset()
                is_stable = False
            else:
                self._entry_hold_frames = 0
                # 두 컵이 번갈아 잡힐 때 seq가 폭주하지 않도록, 큰 위치 점프가 생기면 투표기도 1프레임 초기화하지 않고
                # 3연속 새 위치가 확정된 시점에만 seq를 올린다.
                stable_label = self.voter.feed(eff_status, conf_f)
                is_stable = stable_label is not None

            if is_stable:
                if eff_status == "EMPTY":
                    self._active_obj = False
                    self._active_is_cup = False
                    self._active_center_norm = None
                elif eff_status != "UNKNOWN":
                    trash_to_cup = (not self._active_is_cup) and eff_is_cup
                    if (not self._active_obj) or jumped or trash_to_cup:
                        self._seq += 1
                    self._active_obj = True
                    self._active_is_cup = eff_is_cup
                    if cn_xy is not None:
                        self._active_center_norm = cn_xy

            self.cup = {
                "status": eff_status,
                "is_cup": eff_is_cup,
                "has_lid": eff_has_lid,
                "stable": is_stable,
                "confidence": round(conf_f, 3),
                "bbox": geom.get("bbox"),
                "center_px": geom.get("center_px"),
                "center_norm": geom.get("center_norm"),
                "width": int(geom.get("width", 0) or 0),
                "height": int(geom.get("height", 0) or 0),
                "seq": self._seq,
            }
            self._cup_ts = time.time()

    def cup_state(self) -> dict:
        """GET /cup (평탄 12키) — 오래된 결과(>1.5초)나 팔 이동·빈 화면 기억 중이면 UNKNOWN."""
        now = time.time()
        with self._state_lock:
            c = dict(self.cup)
            ts = self._cup_ts
            seq = self._seq
        age = max(0.0, now - ts)
        if age > 1.5:
            c = _unknown_cup(seq=seq)
        c["age_sec"] = round(age, 2)
        return c

    def set_roi(self, roi) -> dict:
        """패널에서 구역 지정/해제. 구역이 바뀌면 빈 화면을 다시 기억하고, 컵 재등록을 안내한다."""
        from vision.roi import save_roi

        saved = save_roi(self.cam_index, roi)
        with self._state_lock:
            self.roi = saved
            self.bg_gen += 1
            self.want_bg = not self.bg_free
            self._invalidate_cup_locked(clear_active=True)
            if saved is None:
                self.roi_note = "구역 해제됨 (화면 전체 판별)"
            else:
                self.roi_note = (
                    "구역 저장됨 (배경 무관 공명 모드로 즉시 판별합니다)"
                    if self.bg_free
                    else "구역 저장됨 (빈 화면을 다시 기억합니다 — 필요하면 아래 1클릭 학습으로 보강하세요)"
                )
        return {"roi": saved}

    def _detect_lid_motion(self, lid_rgb: np.ndarray) -> tuple[bool, float]:
        """보조 `check_lid` ROI 내부 프레임 변화량으로 팔 왕복(이동 중)을 감지한다.

        리셋 직후 첫 프레임(`prev is None`)은 정지 여부가 미확인 상태이므로 기준 프레임만 저장하고
        `moving=True`로 보류해 반동·블러 첫 프레임이 `no_cup` 등 오투표로 들어가는 사고를 차단한다.
        """
        small = cv2.resize(lid_rgb, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        with self._state_lock:
            prev = self._prev_lid_small
            self._prev_lid_small = small
        if prev is None:
            return True, 0.0
        motion = float(np.abs(small - prev).mean())
        return (motion > self._lid_motion_thresh), motion

    def _mark_check_lid_moving(
        self,
        *,
        roi=None,
        using_dedicated_bank: bool = False,
        trained_head: bool = False,
        cv_acc: Optional[float] = None,
        clear_prev: bool = False,
    ) -> None:
        """보조 `check_lid` 구역에 팔 움직임이 감지되면 투표를 비우고 MOVING(미확정)으로 표시한다.

        연속 이동 중에는 `_prev_lid_small`을 유지(`clear_prev=False`)해야 매 2번째 틱마다
        모션 게이트가 풀리는 1틱 발진 버그를 막을 수 있다.
        """
        with self._state_lock:
            self.lid_voter.reset()
            if clear_prev:
                self._prev_lid_small = None
            self.check_lid = {
                "has_roi": roi is not None,
                "roi": list(roi) if roi is not None else None,
                "status": "MOVING",
                "is_cup": False,
                "has_lid": None,
                "lid_removed": False,
                "stable": False,
                "moving": True,
                "confidence": 0.0,
                "seq": int(self._lid_seq),
                "using_dedicated_bank": bool(using_dedicated_bank),
                "trained_head": bool(trained_head),
                "cv_acc": cv_acc,
                "probs": {},
            }
            self._lid_ts = time.time()

    def _process_check_lid_frame(self, lid_rgb: np.ndarray, *, roi=None):
        """보조 `check_lid` 구역 1틱 처리: 움직임 게이트 통과(정지 상태) 시 Where+What 헤드 추론·투표."""
        moving, _ = self._detect_lid_motion(lid_rgb)
        with self._lid_lock:
            head = self.lid_head
            dedicated = bool(head is not None and head.is_ready)
            trained = bool(head is not None and head.is_trained)
            cv_acc = head.cv_acc if head is not None else None
            if moving:
                lid_res = None
            elif dedicated and head is not None:
                lid_res = head.predict(lid_rgb)
            else:
                lid_res = None
        if moving:
            self._mark_check_lid_moving(
                roi=roi,
                using_dedicated_bank=dedicated,
                trained_head=trained,
                cv_acc=cv_acc,
            )
            return None
        if lid_res is not None:
            self._update_check_lid(
                lid_res.status,
                lid_res.has_lid,
                float(lid_res.confidence),
                bool(lid_res.is_cup),
                roi=roi,
                using_dedicated_bank=dedicated,
                moving=False,
                trained_head=bool(lid_res.trained_head),
                cv_acc=cv_acc,
                probs=lid_res.probs,
            )
        return lid_res

    def _update_check_lid(
        self,
        status: str,
        has_lid,
        conf: float,
        is_cup: bool,
        *,
        roi=None,
        using_dedicated_bank: bool = False,
        moving: bool = False,
        trained_head: bool = False,
        cv_acc: Optional[float] = None,
        probs: Optional[dict] = None,
    ) -> None:
        """CAM 1 보조 `check_lid` ROI 전용 투표·상태 갱신 (`GET /cup`과 완전 분리)."""
        conf_f = float(conf)
        eff_status = (
            "OTHER_TRASH"
            if (status not in ("EMPTY", "OTHER_TRASH", "UNKNOWN") and conf_f < self.lid_voter.min_conf)
            else status
        )
        eff_is_cup = bool(is_cup) and eff_status not in ("EMPTY", "OTHER_TRASH", "UNKNOWN")
        eff_has_lid = has_lid if eff_is_cup else None
        lid_removed = bool(eff_is_cup and eff_has_lid is False)

        with self._state_lock:
            stable_label = self.lid_voter.feed(eff_status, conf_f)
            is_stable = stable_label is not None
            if is_stable:
                if eff_status == "EMPTY":
                    self._lid_active_obj = False
                    self._lid_last_status = "EMPTY"
                elif eff_status != "UNKNOWN":
                    if (not self._lid_active_obj) or (eff_status != self._lid_last_status):
                        self._lid_seq += 1
                    self._lid_active_obj = True
                    self._lid_last_status = eff_status
            self.check_lid = {
                "has_roi": roi is not None,
                "roi": list(roi) if roi is not None else None,
                "status": eff_status,
                "is_cup": eff_is_cup,
                "has_lid": eff_has_lid,
                "lid_removed": lid_removed,
                "stable": is_stable,
                "moving": bool(moving),
                "confidence": round(conf_f, 3),
                "seq": int(self._lid_seq),
                "using_dedicated_bank": bool(using_dedicated_bank),
                "trained_head": bool(trained_head),
                "cv_acc": cv_acc,
                "probs": dict(probs) if probs else {},
            }
            self._lid_ts = time.time()

    def check_lid_state(self) -> dict:
        """GET /check-lid — 보조 뚜껑 확인 구역 판별 결과 (CAM 1 및 arm_cam 공통, `GET /cup` 12키 무변경)."""
        now = time.time()
        with self._state_lock:
            cur_roi = self.lid_roi
            c = dict(self.check_lid)
            ts = self._lid_ts
            seq = self._lid_seq
        with self._lid_lock:
            dedicated = bool(self.lid_head is not None and self.lid_head.is_ready)
            trained = bool(self.lid_head is not None and self.lid_head.is_trained)
            cv_acc = self.lid_head.cv_acc if self.lid_head is not None else None
            open_margin = (
                round(float(self.lid_head.open_safety_margin), 4)
                if self.lid_head is not None
                else None
            )
        if cur_roi is None:
            out = _unknown_check_lid(has_roi=False, roi=None, seq=seq, using_dedicated_bank=dedicated)
            out["trained_head"] = trained
            out["cv_acc"] = cv_acc
            out["open_safety_margin"] = open_margin
            out["age_sec"] = 0.0
            return out
        age = max(0.0, now - ts)
        if age > 1.5:
            c = _unknown_check_lid(has_roi=True, roi=cur_roi, seq=seq, using_dedicated_bank=dedicated)
        c["has_roi"] = True
        c["roi"] = list(cur_roi)
        c["using_dedicated_bank"] = dedicated
        c["trained_head"] = trained
        c["cv_acc"] = cv_acc
        c["open_safety_margin"] = open_margin
        c["age_sec"] = round(age, 2)
        return c

    def set_check_lid_roi(self, roi) -> dict:
        """보조 뚜껑 확인 구역(`check_lid` ROI 2)을 저장하거나 해제한다 (`POST /check-lid-roi`, CAM 1 및 arm_cam 공통)."""
        from vision.roi import normalize, save_roi

        saved = normalize(roi) if self.fake else save_roi(self.cam_index, roi, zone="check_lid")
        with self._state_lock:
            self.lid_roi = saved
            self.lid_voter.reset()
            self._lid_active_obj = False
            self._lid_last_status = "UNKNOWN"
            self._prev_lid_small = None
            self._recent_lid_rgb.clear()
            dedicated = bool(self.lid_head is not None and self.lid_head.is_ready)
            self.check_lid = _unknown_check_lid(
                has_roi=saved is not None,
                roi=saved,
                seq=self._lid_seq,
                using_dedicated_bank=dedicated,
            )
            self._lid_ts = time.time()
            self.lid_roi_note = (
                "보조 구역 해제됨"
                if saved is None
                else "뚜껑 확인 구역 저장됨 — [닫힘 / 해제됨 / 빈 구역]을 각 1클릭하면 10ms 자동 보정됩니다"
            )
        return {"ok": True, "roi": list(saved) if saved is not None else None}

    def enroll_live(self, slot: str, replace: bool = False, zone: str = "main") -> dict:
        """패널을 끄지 않고 현재 실시간 화면으로 1-shot 온라인 학습(TACL) 및 즉시 저장한다.

        `zone="check_lid"` 지정 시 CAM 1 보조 뚜껑 확인 구역 전용 뱅크(`check_lid_bank.npz`)에만 저장하며,
        주 벨트 뱅크(`cup_bank.npz`)와 절대 섞이지 않는다.
        """
        if self.follow:
            raise ValueError("follow 모드에서는 패널 직접 학습을 지원하지 않습니다")
        presets = {
            "paper_cup_with_lid": ("paper_cup_with_lid", "paper_cup", True, False, True),
            "paper_cup_no_lid": ("paper_cup_no_lid", "paper_cup", True, False, False),
            "cup_present": ("cup_present", "paper_cup", True, False, None),
            "clear_pet_with_lid": ("clear_pet_with_lid", "clear_pet", True, True, True),
            "clear_pet_no_lid": ("clear_pet_no_lid", "clear_pet", True, True, False),
            "not_cup": ("not_cup_live", "OTHER_TRASH", False, False, None),
            "not_cup_live": ("not_cup_live", "OTHER_TRASH", False, False, None),
        }
        key = str(slot or "").strip()
        if key in presets:
            label, cup_type, is_cup, is_trans, has_lid = presets[key]
        elif key.startswith("not_cup_"):
            label, cup_type, is_cup, is_trans, has_lid = key, "OTHER_TRASH", False, False, None
        else:
            raise ValueError(f"지원하지 않는 슬롯 이름입니다: {key!r}")

        target_zone = str(zone or "main").strip().lower()
        if target_zone == "check_lid":
            if self.lid_head is None:
                raise ValueError("보조 뚜껑 확인 모델이 초기화되지 않았습니다.")
            with self._state_lock:
                if self.lid_roi is None:
                    raise ValueError("먼저 '뚜껑 확인 구역 지정'으로 뚜껑 확인 구역을 지정해 주세요.")
                frames = list(self._recent_lid_rgb)[-CHECK_LID_BURST_FRAMES:]
            if not frames:
                raise ValueError("보조 구역 프레임이 아직 준비되지 않았습니다. 잠시 후 다시 눌러주세요.")
            with self._lid_lock:
                info = self.lid_head.enroll(key, frames, replace=bool(replace))
                saved_path = self.lid_head.save(self.lid_bank)
            with self._state_lock:
                self.lid_voter.reset()
                cv_str = f" · CV {round(float(info['cv_acc']) * 100)}%" if info.get("cv_acc") is not None else ""
                self.lid_roi_note = f"뚜껑 모델 최신 저장 완료 ({info['class_name']} {info['num_samples']}장{cv_str})"
            return {
                "ok": True,
                "zone": "check_lid",
                "label": info["label"],
                "num_samples": int(info["num_samples"]),
                "added_samples": int(info["added_samples"]),
                "self_sim": float(info["self_sim"]),
                "is_cup": bool(info["is_cup"]),
                "trained_head": bool(info["trained_head"]),
                "cv_acc": info["cv_acc"],
                "fit_ms": float(info["fit_ms"]),
                "duplicate_warn": bool(info.get("duplicate_warn", False)),
                "stale_cup_warn": bool(info.get("stale_cup_warn", False)),
                "suspected_mislabels": list(info.get("suspected_mislabels", [])),
                "win_wh": list(info.get("win_wh", [])),
                "ood_resid_thresh": float(info.get("ood_resid_thresh", 0.0)),
                "replace": bool(replace),
                "saved": str(saved_path),
                "skipped_encroaching": 0,
            }

        with self._state_lock:
            frames = list(self._recent_rgb)[-1:]
            cur_bg_free = self.bg_free
        if not frames:
            raise ValueError("아직 카메라 프레임이 들어오지 않았습니다. 잠시 후 다시 눌러주세요.")
        if self.clf is None:
            raise ValueError("분류기가 준비되지 않았습니다.")

        with self._clf_lock:
            if (not cur_bg_free) and (self.clf.bg_side is None or self.clf.bg_e_side is None):
                raise ValueError("먼저 컵을 치우고 '빈 화면 다시 기억'이 끝난 뒤 눌러주세요.")
            # 배경 무관 모드에서는 배경 차분 없이 국소 테두리 링(Center-Surround)으로 1클릭 등록 + rect_260 자동 저장
            saved_bg = None
            if cur_bg_free and self.clf.bg_side is not None:
                saved_bg = (self.clf.bg_side, self.clf.bg_e_side)
                self.clf.bg_side = None
                self.clf.bg_e_side = None
            try:
                info = self.clf.enroll_class(
                    label,
                    frames,
                    cup_type=cup_type,
                    is_cup=is_cup,
                    is_transparent=is_trans,
                    has_lid=has_lid,
                    replace=bool(replace),
                )
                saved_path = self.clf.save_bank(self.bank)
            finally:
                if saved_bg is not None:
                    self.clf.bg_side, self.clf.bg_e_side = saved_bg

        with self._state_lock:
            self.bank_error = ""
            self.voter.reset()
        return {
            "ok": True,
            "zone": "main",
            "label": info["label"],
            "num_samples": int(info["num_samples"]),
            "self_sim": float(info["self_sim"]),
            "is_cup": bool(info["is_cup"]),
            "replace": bool(replace),
            "saved": str(saved_path),
            "skipped_encroaching": int(info.get("skipped_encroaching", 0)),
        }

    def set_recording(
        self,
        on: Optional[bool] = None,
        fps: float = RECORD_FPS,
        out_dir: Path = RECORD_DIR,
    ) -> dict:
        """15fps 로 원본(`.mp4`) + 오버레이(`_annot.mp4`) + 프레임별 12키 로그(`.jsonl`) 3종을 동시 녹화한다."""
        with self._rec_lock:
            target_on = (not self._rec_active) if on is None else bool(on)
            if target_on:
                if self._rec_active:
                    return {
                        "recording": True,
                        "path": str(self._rec_path) if self._rec_path else None,
                        "annot_path": str(self._rec_annot_path) if self._rec_annot_path else None,
                        "jsonl_path": str(self._rec_jsonl_path) if self._rec_jsonl_path else None,
                        "frames": self._rec_frames,
                        "fps": self._rec_fps,
                    }
                out_dir = Path(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                prefix = self.role if self.role else f"cam{self.cam_index}"
                stem = f"{prefix}_{stamp}"
                suffix = 1
                while (out_dir / f"{stem}.mp4").exists():
                    stem = f"{prefix}_{stamp}_{suffix}"
                    suffix += 1
                self._rec_path = out_dir / f"{stem}.mp4"
                self._rec_annot_path = out_dir / f"{stem}_annot.mp4"
                self._rec_jsonl_path = out_dir / f"{stem}.jsonl"
                self._rec_fps = max(1.0, float(fps))
                self._rec_frames = 0
                self._rec_last_ts = 0.0
                self._rec_next_ts = 0.0
                self._rec_size = None
                self._rec_writer = None
                self._rec_annot_writer = None
                self._rec_jsonl_fh = None
                self._rec_active = True
                return {
                    "recording": True,
                    "path": str(self._rec_path),
                    "annot_path": str(self._rec_annot_path),
                    "jsonl_path": str(self._rec_jsonl_path),
                    "frames": 0,
                    "fps": self._rec_fps,
                }
            # 녹화 중지
            was_path = str(self._rec_path) if self._rec_path else None
            was_annot = str(self._rec_annot_path) if self._rec_annot_path else None
            was_jsonl = str(self._rec_jsonl_path) if self._rec_jsonl_path else None
            frames = self._rec_frames
            self._rec_active = False
            for w_obj in (self._rec_writer, self._rec_annot_writer):
                if w_obj is not None:
                    try:
                        w_obj.release()
                    except Exception:  # noqa: BLE001
                        pass
            self._rec_writer = None
            self._rec_annot_writer = None
            if self._rec_jsonl_fh is not None:
                try:
                    self._rec_jsonl_fh.close()
                except Exception:  # noqa: BLE001
                    pass
                self._rec_jsonl_fh = None
            if was_path and frames > 0:
                self._rec_last_saved = was_path
            self._rec_path = None
            self._rec_annot_path = None
            self._rec_jsonl_path = None
            self._rec_size = None
            return {
                "recording": False,
                "path": self._rec_last_saved,
                "annot_path": was_annot if frames > 0 else None,
                "jsonl_path": was_jsonl if frames > 0 else None,
                "frames": frames,
                "fps": self._rec_fps,
            }

    def _maybe_record_frame(
        self,
        bgr: np.ndarray,
        now: Optional[float] = None,
        annot_bgr: Optional[np.ndarray] = None,
        cup: Optional[dict] = None,
        roi=None,
    ) -> None:
        t = time.time() if now is None else float(now)
        with self._rec_lock:
            if not self._rec_active or self._rec_path is None:
                return
            interval = 1.0 / max(1.0, self._rec_fps)
            # 드리프트 없는 데드라인 스케줄링: 30fps 카메라에서 15fps 녹화 시 66.6ms < 66.7ms 누락(1.5배속) 방지
            if self._rec_frames > 0 and (t + 0.002) < self._rec_next_ts:
                return
            h, w = bgr.shape[:2]
            if self._rec_writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(self._rec_path), fourcc, self._rec_fps, (w, h))
                if not writer.isOpened():
                    self._rec_active = False
                    self._rec_path = None
                    self._rec_annot_path = None
                    self._rec_jsonl_path = None
                    return
                self._rec_writer = writer
                if self._rec_annot_path is not None:
                    aw = cv2.VideoWriter(str(self._rec_annot_path), fourcc, self._rec_fps, (w, h))
                    self._rec_annot_writer = aw if aw.isOpened() else None
                if self._rec_jsonl_path is not None:
                    self._rec_jsonl_fh = self._rec_jsonl_path.open("w", encoding="utf-8")
                self._rec_size = (w, h)
            elif self._rec_size != (w, h):
                for w_obj in (self._rec_writer, self._rec_annot_writer):
                    if w_obj is not None:
                        w_obj.release()
                if self._rec_jsonl_fh is not None:
                    self._rec_jsonl_fh.close()
                self._rec_writer = None
                self._rec_annot_writer = None
                self._rec_jsonl_fh = None
                self._rec_active = False
                self._rec_last_saved = str(self._rec_path)
                self._rec_path = None
                self._rec_annot_path = None
                self._rec_jsonl_path = None
                return
            self._rec_writer.write(bgr)
            if self._rec_annot_writer is not None:
                self._rec_annot_writer.write(bgr if annot_bgr is None else annot_bgr)
            if self._rec_jsonl_fh is not None:
                rec_line = {
                    "frame": self._rec_frames,
                    "time": round(t, 3),
                    "roi": roi,
                    "cup": cup if cup is not None else self.cup_state(),
                }
                self._rec_jsonl_fh.write(json.dumps(rec_line, ensure_ascii=False) + "\n")
                self._rec_jsonl_fh.flush()
            if self._rec_frames == 0:
                self._rec_next_ts = t + interval
            else:
                self._rec_next_ts += interval
                if t - self._rec_next_ts > 2.0 * interval:
                    self._rec_next_ts = t + interval
            self._rec_frames += 1
            self._rec_last_ts = t

    def switch_camera(self, new_index: int) -> dict:
        """실행 중 카메라 인덱스를 안전하게 전환한다. 실패 시 기존 카메라를 유지한다."""
        if self.follow or self.fake:
            raise ValueError("가짜 카메라 또는 follow 모드에서는 카메라를 바꿀 수 없습니다")
        idx = int(new_index)
        if not 0 <= idx <= 15:
            raise ValueError("카메라 번호는 0~15 사이여야 합니다")
        self.set_recording(False)
        from vision.camera import OpenCVCameraSource
        from vision.roi import load_roi

        with self._cam_lock:
            if idx == self.cam_index and self.cam is not None:
                return {"ok": True, "camera": idx}
            try:
                new_cam = OpenCVCameraSource(index=idx, width=self.width, height=self.height, fps=self.cam_fps)
            except RuntimeError as e:
                with self._state_lock:
                    self.cam_error = f"카메라 {idx}번을 열 수 없습니다 (미연결 또는 다른 프로그램 사용 중)"
                raise ValueError(str(e)) from e
            old_cam = self.cam
            self.cam = new_cam
            if old_cam is not None:
                try:
                    old_cam.release()
                except Exception:  # noqa: BLE001
                    pass
            new_roi = load_roi(idx)
            new_lid_roi = load_roi(idx, zone="check_lid")
            with self._state_lock:
                self.cam_index = idx
                self.cam_error = ""
                self.roi = new_roi
                self.roi_note = ""
                self.lid_roi = new_lid_roi
                self.lid_roi_note = ""
                self.lid_voter.reset()
                self._recent_lid_rgb.clear()
                self.bg_gen += 1
                self.want_bg = not self.bg_free
                self._invalidate_cup_locked(clear_active=True)
        return {"ok": True, "camera": idx, "roi": new_roi}

    def state(self) -> dict:
        with self._state_lock:
            recog = dict(self.recog)
            roi = self.roi
            roi_note = self.roi_note
            lid_roi = self.lid_roi
            lid_roi_note = self.lid_roi_note
            cam_index = self.cam_index
            cam_error = self.cam_error
        with self._rec_lock:
            recording = self._rec_active
            rec_path = str(self._rec_path) if self._rec_active and self._rec_path else self._rec_last_saved
            rec_frames = self._rec_frames
            rec_fps = self._rec_fps
        with self._clf_lock:
            has_keys = bool(self.clf and self.clf.keys)
            slots = list(self.clf.class_names) if has_keys else []
            slot_counts = (
                {n: int(len(self.clf.val_queries[i])) for i, n in enumerate(self.clf.class_names)}
                if has_keys
                else {}
            )
            bg_modes = len(self.clf.bg_modes_side) if self.clf else 0
        with self._lid_lock:
            lid_slot_counts = self.lid_head.slot_counts() if self.lid_head is not None else {}
            lid_cv_acc = self.lid_head.cv_acc if self.lid_head is not None else None
            lid_trained = bool(self.lid_head is not None and self.lid_head.is_trained)
            lid_open_margin = (
                round(float(self.lid_head.open_safety_margin), 4)
                if self.lid_head is not None
                else None
            )
        return {
            "fps": round(self.fps, 1),
            "role": self.role,
            "recog": recog,
            "cup": self.cup_state(),
            "check_lid": self.check_lid_state(),
            "arm": self.arm_state(),
            "roi": roi,
            "roi_note": roi_note,
            "lid_roi": lid_roi,
            "lid_roi_note": lid_roi_note,
            "lid_slot_counts": lid_slot_counts,
            "lid_cv_acc": lid_cv_acc,
            "lid_trained": lid_trained,
            "lid_open_safety_margin": lid_open_margin,
            "cam_index": cam_index,
            "cam_error": cam_error,
            "recording": recording,
            "rec_path": rec_path,
            "rec_frames": rec_frames,
            "rec_fps": rec_fps,
            "camera": "구동 프로그램 카메라" if self.follow else ("가짜 카메라" if self.fake else f"실제 카메라 #{cam_index}"),
            "bank": str(self.bank) if has_keys else None,
            "bank_path": str(self.bank),
            "slots": slots,
            "slot_counts": slot_counts,
            "bg_modes": bg_modes,
            "bg_free": bool(self.bg_free),
            "offset": self.offset_state(),
        }

    def offset_state(self) -> dict:
        """픽업 기준점 대비 위치 오차(cm, #110)·정규화 오차 및 온라인 RLS 권장 관절 보정각을 반환한다 (`GET /offset`, `/cup-offset`)."""
        from vision.pickup_offset import compute_offset_payload

        cup = self.cup_state()
        with self._state_lock:
            ref = self.pickup_ref
            rls = self.pickup_rls
            scale = self.cm_scale
            fwh = (int(self.width), int(self.height))
            return compute_offset_payload(cup, ref, rls, cm_scale=scale, frame_wh=fwh)

    def set_pickup_ref(
        self,
        ref_center_norm=None,
        clear: bool = False,
        max_offset_norm: Optional[float] = None,
        mm_per_norm_x: Optional[float] = None,
        mm_per_norm_y: Optional[float] = None,
        belt_axis=None,
    ) -> dict:
        """티칭 정위치 픽업 기준점(`ref_center_norm`, `ref_center_px`)을 1클릭 또는 명시 좌표로 저장/해제한다 (`POST /pickup-ref`)."""
        from vision.pickup_offset import PickupRef, save_pickup_ref

        if clear:
            with self._state_lock:
                self.pickup_ref = None
                if not self.fake:
                    save_pickup_ref(self._pickup_ref_path, None)
            return {"ok": True, "has_ref": False, "ref": None}

        ref_px = None
        if ref_center_norm is None:
            cup = self.cup_state()
            cn = cup.get("center_norm")
            if not (cup.get("is_cup") and isinstance(cn, (list, tuple)) and len(cn) == 2):
                raise ValueError("먼저 컵을 픽업 정위치에 올려 등록 컵으로 감지된 상태에서 눌러주세요.")
            rc = (float(cn[0]), float(cn[1]))
            cpx = cup.get("center_px")
            if isinstance(cpx, (list, tuple)) and len(cpx) == 2:
                ref_px = [float(cpx[0]), float(cpx[1])]
        else:
            if not isinstance(ref_center_norm, (list, tuple)) or len(ref_center_norm) != 2:
                raise ValueError("ref_center_norm 은 [x, y] 2개 숫자여야 합니다.")
            rc = (float(ref_center_norm[0]), float(ref_center_norm[1]))

        if ref_px is None:
            ref_px = [round(rc[0] * float(self.width), 1), round(rc[1] * float(self.height), 1)]

        with self._state_lock:
            prev = self.pickup_ref
            ref = PickupRef.from_dict(
                {
                    "ref_center_norm": [rc[0], rc[1]],
                    "ref_center_px": ref_px,
                    "frame_wh": [int(self.width), int(self.height)],
                    "max_offset_norm": (
                        float(max_offset_norm)
                        if max_offset_norm is not None
                        else (prev.max_offset_norm if prev is not None else 0.15)
                    ),
                    "belt_axis": (
                        list(belt_axis)
                        if belt_axis is not None
                        else (list(prev.belt_axis) if prev is not None else [1.0, 0.0])
                    ),
                    "mm_per_norm_x": (
                        float(mm_per_norm_x)
                        if mm_per_norm_x is not None
                        else (prev.mm_per_norm_x if prev is not None else None)
                    ),
                    "mm_per_norm_y": (
                        float(mm_per_norm_y)
                        if mm_per_norm_y is not None
                        else (prev.mm_per_norm_y if prev is not None else None)
                    ),
                }
            )
            self.pickup_ref = ref
            if not self.fake:
                save_pickup_ref(self._pickup_ref_path, ref)
        return {"ok": True, "has_ref": True, "ref": ref.to_dict()}

    def calibrate_pickup_scale(
        self,
        *,
        known_dx_cm: float = 0.0,
        known_dy_cm: float = 0.0,
        px_per_cm_x: Optional[float] = None,
        px_per_cm_y: Optional[float] = None,
        sign_x: Optional[int] = None,
        sign_y: Optional[int] = None,
        swap_xy: Optional[bool] = None,
        max_offset_cm: Optional[float] = None,
        reset: bool = False,
    ) -> dict:
        """이슈 #110: 기준점 대비 실제 cm 이동(예: +2.0cm) 또는 명시 파라미터로 px->cm 스케일을 보정·저장한다 (`POST /pickup-scale`)."""
        from vision.pickup_offset import CmScaleConfig, calibrate_scale_from_shift, load_cm_scale, save_cm_scale

        if reset:
            base = (
                CmScaleConfig(px_per_cm_x=24.0 if self.role == "arm_cam" else 35.0, px_per_cm_y=24.0 if self.role == "arm_cam" else 35.0)
                if self.fake
                else load_cm_scale(self.role or "cam1", self.cam_index, use_override=False)
            )
            with self._state_lock:
                self.cm_scale = base
                if not self.fake:
                    save_cm_scale(self._cm_scale_path, None)
            return {"ok": True, "reset": True, "scale": base.to_dict()}

        if px_per_cm_x is not None or px_per_cm_y is not None or max_offset_cm is not None or sign_x is not None or sign_y is not None or swap_xy is not None:
            with self._state_lock:
                cur = self.cm_scale
                updated = CmScaleConfig(
                    px_per_cm_x=cur.px_per_cm_x if px_per_cm_x is None else float(px_per_cm_x),
                    px_per_cm_y=cur.px_per_cm_y if px_per_cm_y is None else float(px_per_cm_y),
                    sign_x=cur.sign_x if sign_x is None else int(sign_x),
                    sign_y=cur.sign_y if sign_y is None else int(sign_y),
                    swap_xy=cur.swap_xy if swap_xy is None else bool(swap_xy),
                    max_offset_cm=cur.max_offset_cm if max_offset_cm is None else float(max_offset_cm),
                    max_age_sec=cur.max_age_sec,
                    calibrated=True if (px_per_cm_x is not None or px_per_cm_y is not None) else cur.calibrated,
                )
                self.cm_scale = updated
                if not self.fake:
                    save_cm_scale(self._cm_scale_path, updated)
            return {"ok": True, "scale": updated.to_dict()}

        with self._state_lock:
            ref = self.pickup_ref
            base = self.cm_scale
        if ref is None:
            raise ValueError("먼저 컵을 티칭 정위치에 두고 [◎ 픽업 기준점]을 저장해 주세요.")
        cup = self.cup_state()
        cpx = cup.get("center_px")
        if not (cup.get("is_cup") and isinstance(cpx, (list, tuple)) and len(cpx) == 2):
            raise ValueError("먼저 컵을 실제 cm만큼 옮겨 등록 컵으로 감지된 상태에서 보정을 눌러주세요.")
        ref_px = ref.resolve_ref_px(frame_wh=(int(self.width), int(self.height)))
        updated = calibrate_scale_from_shift(
            ref_px,
            cpx,
            known_dx_cm=float(known_dx_cm),
            known_dy_cm=float(known_dy_cm),
            base_scale=base,
        )
        with self._state_lock:
            self.cm_scale = updated
            if not self.fake:
                save_cm_scale(self._cm_scale_path, updated)
        return {"ok": True, "scale": updated.to_dict()}

    def record_pickup_feedback(
        self,
        offset_norm=None,
        delta_deg=None,
        succeeded: bool = True,
        attempt: int = 0,
        reset: bool = False,
    ) -> dict:
        """Pi 제어기·암캠의 파지 성공/실패 결과를 받아 온라인 RLS를 갱신하거나 다음 재시도 탐색각을 제안한다."""
        auto_off = None
        if (not reset) and (offset_norm is None):
            auto_off = self.offset_state().get("offset_norm")
        with self._state_lock:
            if reset:
                self.pickup_rls.reset()
                if not self.fake:
                    self.pickup_rls.save(self._pickup_rls_path)
                return {"ok": True, "reset": True, "n_updates": 0}

            if offset_norm is None:
                if auto_off is None:
                    raise ValueError("offset_norm 이 없고 현재 감지된 컵 기준 오차도 없습니다.")
                off_xy = (float(auto_off[0]), float(auto_off[1]))
            else:
                if not isinstance(offset_norm, (list, tuple)) or len(offset_norm) != 2:
                    raise ValueError("offset_norm 은 [dx, dy] 2개 숫자여야 합니다.")
                off_xy = (float(offset_norm[0]), float(offset_norm[1]))

            ref = self.pickup_ref
            belt_err = None
            if ref is not None:
                ax, ay = ref.normalized_axis()
                belt_err = off_xy[0] * ax + off_xy[1] * ay

            if bool(succeeded):
                if not isinstance(delta_deg, dict):
                    raise ValueError("succeeded=True 시 적용한 delta_deg 딕셔너리({1: ...})가 필요합니다.")
                pred = self.pickup_rls.update(off_xy, delta_deg)
                if not self.fake:
                    self.pickup_rls.save(self._pickup_rls_path)
                return {
                    "ok": True,
                    "updated": True,
                    "n_updates": int(self.pickup_rls.n_updates),
                    "predicted_delta_deg": {str(k): v for k, v in pred.items()},
                }

            nxt = self.pickup_rls.suggest_retry_delta(off_xy, attempt=int(attempt) + 1, belt_error_norm=belt_err)
            return {
                "ok": True,
                "updated": False,
                "n_updates": int(self.pickup_rls.n_updates),
                "next_attempt": int(attempt) + 1,
                "next_delta_deg": {str(k): v for k, v in nxt.items()},
            }

    def retina_jpeg_bytes(self, tile_size: int = 180) -> Optional[bytes]:
        """가장 최근 Stage 0 20채널 망막 응답을 2×2 JPEG로 인코딩한다 (미요청 시 연산 0ms)."""
        with self._clf_lock:
            e_map = None if (self.clf is None or self.clf.last_stage0_e is None) else self.clf.last_stage0_e.copy()
        if e_map is None:
            return None
        from vision.cup_classifier import render_retina_quad

        quad = render_retina_quad(e_map, tile_size=tile_size)
        ok, enc = cv2.imencode(".jpg", quad, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        return enc.tobytes() if ok else None


PAGE = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>비전 실시간 패널</title><style>
:root{--bg:#111418;--card:#1b2027;--fg:#e8ecf1;--dim:#8b95a3;--ok:#3ccf6e;--warn:#f0b429;--bad:#ef5350}
body{margin:0;background:var(--bg);color:var(--fg);font-family:system-ui,'Malgun Gothic',sans-serif}
main{display:grid;grid-template-columns:minmax(0,2fr) minmax(270px,1fr);gap:14px;padding:14px;max-width:1440px;margin:0 auto}
@media(max-width:820px){main{grid-template-columns:1fr}}
.card{background:var(--card);border-radius:12px;padding:14px 16px}
h2{font-size:14px;margin:0 0 10px;color:var(--dim);font-weight:600}
img{width:100%;border-radius:8px;display:block;background:#000}
.big{font-size:20px;font-weight:700;margin:2px 0 6px;height:28px;line-height:28px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.row{display:flex;justify-content:space-between;padding:4px 0;border-bottom:1px solid #262c35;font-size:13px;font-variant-numeric:tabular-nums}
.dim{color:var(--dim);font-size:12px}
.msg{min-height:18px;line-height:18px;margin-top:4px}
button{background:#2b3440;color:var(--fg);border:0;border-radius:8px;padding:7px 11px;cursor:pointer;font-size:12px}
button.active{background:var(--ok);color:#09110c;font-weight:700}
.bar{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-top:10px}
.bar input{width:48px;background:#111418;color:var(--fg);border:1px solid #354050;border-radius:6px;padding:5px 6px;font-size:12px}
.err{color:var(--bad);font-size:12px;margin-top:6px}
.oktxt{color:var(--ok);font-size:12px;margin-top:6px}
.sec{margin-top:12px;padding-top:10px;border-top:1px solid #262c35}
.btn-lid{background:#1f5e3b;font-weight:600}.btn-nolid{background:#1f4b6e;font-weight:600}.btn-neg{background:#6e2424;font-weight:600}
details{margin-top:10px;border-top:1px solid #262c35;padding-top:8px}
summary{cursor:pointer;color:var(--dim);font-size:12px;user-select:none}
pre.json{background:#111418;border:1px solid #262c35;border-radius:8px;padding:8px 10px;font-size:11px;color:#b8c7dc;overflow-x:auto;margin:6px 0 0;line-height:1.35}
a.link{color:#6eb5ff;text-decoration:none;font-size:12px}
.side{display:flex;flex-direction:column;gap:14px}
.pill{display:inline-block;padding:2px 9px;border-radius:99px;font-size:12px;font-weight:700}
</style></head><body><main>
<section class="card">
<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
<h2 style="margin:0">① 실시간 카메라</h2><span class="dim" id="cam"></span></div>
<img id="cam_img" src="/stream" alt="비전 카메라 실시간 화면" style="cursor:crosshair">
<div class="bar">
<span class="dim">카메라 #</span><input id="camNum" type="number" min="0" max="15" value="0">
<button onclick="switchCam(Number(document.getElementById('camNum').value))">변경</button>
<button id="retBtn" onclick="toggleRetina()" style="margin-left:auto">👁 AI 망막 뷰: OFF</button>
<button id="recBtn" onclick="toggleRec()">● 녹화</button></div>
<div class="dim" id="recInfo" style="margin-top:4px"></div>
<div class="err" id="camErr"></div>
<div id="retBox" class="sec" style="display:none">
<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:6px;margin-bottom:8px">
<span style="font-size:13px;font-weight:600">👁 AI 인공 망막 시점 (Stage 0 · 20ch)</span>
<span class="dim">DoG 4 · V1 Gabor 8 · 색대립 4 · 광택/투명 4</span></div>
<img id="retImg" alt="AI 인공 망막 20채널 실시간 뷰" style="max-width:420px;margin:0 auto;border:1px solid #262c35"></div></section>
<div class="side" id="sideCol">
<section class="card" id="mainCard">
<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px">
<h2 style="margin:0">② 인식 · 실시간 학습</h2><span id="cupBadge"></span></div>
<div class="big" id="label">-</div>
<div id="recog">
<div class="row"><span class="dim">뚜껑</span><span id="rLid">-</span></div>
<div class="row"><span class="dim">확신</span><span id="rConf">-</span></div>
<div class="row"><span class="dim">지연</span><span id="rLat">-</span></div></div>
<div class="sec">
<div class="bar" style="margin-top:0">
<button class="btn-lid" id="btnLid" onclick="enrollLive('paper_cup_with_lid')">+ 뚜껑O 컵</button>
<button class="btn-nolid" id="btnNoLid" onclick="enrollLive('paper_cup_no_lid')">+ 뚜껑X 컵</button>
<button class="btn-lid" id="btnCupOnly" onclick="enrollLive('cup_present')" style="display:none">+ 컵 있음 (뚜껑무관)</button>
<button class="btn-neg" id="btnNeg" onclick="enrollLive('not_cup')">✕ 컵 아님</button></div>
<div id="slotInfo" class="dim msg"></div>
<div id="learnInfo" class="dim msg"></div></div>
<div class="bar"><button id="roiBtn" onclick="startRoi()">판별 구역 지정</button><button onclick="setRoi(null)">구역 해제</button><button id="refBtn" onclick="setPickupRef(false)">◎ 픽업 기준점</button></div>
<div class="dim msg" id="offInfo"></div>
<div class="dim msg" id="roiInfo"></div>
<div class="dim msg" id="rHint"></div>
<details><summary>⚙ 고급 설정 (덮어쓰기 · 배경 · 기준점)</summary>
<label class="dim" style="display:inline-flex;align-items:center;gap:5px;margin-top:8px;cursor:pointer"><input id="repChk" type="checkbox"> 기존 슬롯 덮어쓰기</label>
<div class="bar"><button id="bgFreeBtn" onclick="toggleBgFree()">배경 무관 공명: ON</button>
<button onclick="fetch('/bg',{method:'POST'})">빈 화면 기억</button>
<button onclick="setPickupRef(true)">기준점 해제</button>
<button onclick="calScale2cm()">📏 +2cm 스케일 보정</button>
<button onclick="resetPickupRls()">보정 RLS 초기화</button></div>
<div class="dim" id="bgInfo" style="margin-top:4px"></div></details></section>
<section class="card" id="cupCard">
<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
<h2 style="margin:0">③ 메인 전달값 (GET /cup)</h2><a class="link" href="/cup" target="_blank">/cup 열기 ↗</a></div>
<div id="cupRows"></div>
<details><summary>원본 JSON 보기</summary><pre class="json" id="cupJson">{}</pre></details></section>
<section class="card" id="lidCard">
<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">
<h2 style="margin:0" id="lidTitle">④ 뚜껑 해제 확인 (보조 ROI)</h2><span id="lidBadge"></span></div>
<div class="bar" style="margin-top:0">
<button onclick="startLidRoi()">뚜껑 확인 구역 지정</button>
<button onclick="setLidRoi(null)">구역 해제</button>
<a class="link" href="/check-lid" target="_blank" style="margin-left:auto">/check-lid ↗</a></div>
<div class="dim msg" id="lidRoiInfo"></div>
<div class="bar" style="margin-top:6px">
<button class="btn-lid" onclick="enrollLid('paper_cup_with_lid')">+ 뚜껑 닫힘</button>
<button class="btn-nolid" onclick="enrollLid('paper_cup_no_lid')">+ 뚜껑 해제됨</button>
<button class="btn-neg" onclick="enrollLid('not_cup')">✕ 빈 구역</button></div>
<label class="dim" style="display:inline-flex;align-items:center;gap:5px;margin-top:6px;cursor:pointer"><input id="lidRepChk" type="checkbox"> 기존 뚜껑 슬롯 덮어쓰기</label>
<div id="lidSlotInfo" class="dim msg"></div>
<div id="lidLearnInfo" class="dim msg"></div></section>
<details class="card" id="armUnusedWrap" style="display:none;margin-top:0;border-top:0"><summary>⚙ 고급 · 파지 확인 / 픽업 위치 보정 (필요 시 펼치기)</summary><div id="armUnusedBody" style="display:flex;flex-direction:column;gap:12px;margin-top:10px"></div></details>
</div></main><script>
function escHtml(s){return String(s??'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');}
function row(k,v){return `<div class="row"><span class="dim">${escHtml(k)}</span><span>${escHtml(v)}</span></div>`}
let lastCamIdx=null,isRec=false,isBgFree=false,enrollBusy=false,armLayoutDone=false;
let showRetina=false,retTimer=null,retLoading=false;
function refreshRetina(){if(!showRetina||retLoading)return;retLoading=true;
const img=document.getElementById('retImg'),tmp=new Image();
tmp.onload=()=>{if(showRetina)img.src=tmp.src;retLoading=false;};
tmp.onerror=()=>{retLoading=false;};
tmp.src='/retina.jpg?t='+Date.now();}
function toggleRetina(){showRetina=!showRetina;
const btn=document.getElementById('retBtn'),box=document.getElementById('retBox');
btn.textContent=showRetina?'👁 AI 망막 뷰: ON':'👁 AI 망막 뷰: OFF';
btn.classList.toggle('active',showRetina);box.style.display=showRetina?'block':'none';
if(showRetina){refreshRetina();if(!retTimer)retTimer=setInterval(refreshRetina,120);}
else if(retTimer){clearInterval(retTimer);retTimer=null;retLoading=false;}}
async function toggleRec(){try{await fetch('/record',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({on:!isRec})});}catch(e){}}
async function toggleBgFree(){const el=document.getElementById('bgInfo');
try{const res=await fetch('/bg-mode',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({bg_free:!isBgFree})});
const d=await res.json();
el.textContent=res.ok?(d.bg_free?'✓ 배경 무관 공명(Option A)':'✓ 하이브리드(Option B)'):(d.error||'모드 전환 실패');}catch(e){el.textContent='모드 전환 요청 실패';}}
async function enrollLive(slot,zone){if(enrollBusy)return;enrollBusy=true;const isLid=zone==='check_lid';const el=document.getElementById(isLid?'lidLearnInfo':'learnInfo');const chkEl=document.getElementById(isLid?'lidRepChk':'repChk');const rep=!!(chkEl&&chkEl.checked);
el.className='dim';el.textContent='학습 중... (물체를 가만히 두세요)';
try{const res=await fetch('/enroll',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({slot,replace:rep,zone:zone||'main'})});
const d=await res.json();
if(res.ok){if(rep&&chkEl)chkEl.checked=false;el.className='oktxt';if(isLid){const cv=d.cv_acc!=null?`, 분리도 ${Math.round(d.cv_acc*100)}%`:'';const ft=d.trained_head?` · ${Number(d.fit_ms||0).toFixed(1)}ms 헤드 자동 보정${cv}`:' (다른 상태도 등록하면 자동 보정)';const warns=[];if(d.duplicate_warn)warns.push('동일 화면 중복');if(d.stale_cup_warn)warns.push('닫힘·해제됨도 덮어쓰기 권장');const mis=d.suspected_mislabels||[];if(mis.length)warns.push(`오라벨 의심 ${mis.length}장`);const wtxt=warns.length?` · ⚠ ${warns.join(' / ')}`:'';el.textContent=`✓ 저장됨 (누적 ${d.num_samples}장)${ft}${wtxt}`;}else{const sk=d.skipped_encroaching?`, 침범 차단 ${d.skipped_encroaching}개`:'';el.textContent=`✓ ${d.label} 저장됨 (누적 ${d.num_samples}개, 유사도 ${d.self_sim.toFixed(2)}${sk})`;}}
else{el.className='err';el.textContent=d.error||'학습 실패';}}catch(e){el.className='err';el.textContent='학습 요청 실패';}finally{enrollBusy=false;}}
function enrollLid(slot){return enrollLive(slot,'check_lid');}
async function switchCam(idx){const el=document.getElementById('camErr');el.textContent='카메라 #'+idx+' 전환 중...';
try{const res=await fetch('/camera',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({camera:idx})});
const d=await res.json();el.textContent=res.ok?'':(d.error||'카메라 전환 실패');}catch(e){el.textContent='카메라 전환 요청 실패';}}
async function setPickupRef(clear){const el=document.getElementById('roiInfo');
try{const res=await fetch('/pickup-ref',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(clear?{clear:true}:{})});
const d=await res.json();el.textContent=res.ok?(clear?'픽업 기준점 해제됨':`✓ 기준점 저장 [${d.ref.ref_center_norm[0]}, ${d.ref.ref_center_norm[1]}]`):(d.error||'기준점 저장 실패');}catch(e){el.textContent='기준점 요청 실패';}}
async function resetPickupRls(){const el=document.getElementById('bgInfo');
try{const res=await fetch('/pickup-feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({reset:true})});
el.textContent=res.ok?'✓ 오차 보정 RLS 0.0 초기화 완료':'초기화 실패';}catch(e){el.textContent='초기화 요청 실패';}}
async function calScale2cm(){const el=document.getElementById('bgInfo');
try{const res=await fetch('/pickup-scale',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({known_dx_cm:2.0})});
const d=await res.json();
el.textContent=res.ok?`✓ px/cm 보정 완료 (${d.scale.px_per_cm_x} px/cm, 부호 ${d.scale.sign_x>0?'+':'-'})`:(d.error||'스케일 보정 실패');}catch(e){el.textContent='스케일 보정 요청 실패';}}
async function tick(){try{const s=await (await fetch('/state')).json();const r=s.recog,c=s.cup||{},cl=s.check_lid||{};
const isArm=s.role==='arm_cam';
if(s.role){document.title=`[${s.role}] 비전 실시간 패널`;
document.getElementById('btnLid').style.display=isArm?'none':'';
document.getElementById('btnNoLid').style.display=isArm?'none':'';
document.getElementById('btnCupOnly').style.display=isArm?'':'none';
document.getElementById('btnCupOnly').textContent='+ 컵 있음 (파지 O)';
document.getElementById('btnNeg').textContent=isArm?'✕ 컵 없음 (빈손)':'✕ 컵 아님';
if(isArm&&!armLayoutDone){armLayoutDone=true;
const side=document.getElementById('sideCol'),lidCard=document.getElementById('lidCard'),wrap=document.getElementById('armUnusedWrap'),body=document.getElementById('armUnusedBody');
document.getElementById('lidTitle').textContent='② 암캠 뚜껑 해제 확인 (LID ROI)';
side.insertBefore(lidCard,side.firstChild);
body.appendChild(document.getElementById('mainCard'));
body.appendChild(document.getElementById('cupCard'));
wrap.open=false;wrap.style.display='';}}
document.getElementById('lidCard').style.display='';
document.getElementById('cam').textContent=`${s.role?'['+s.role+'] ':''}${s.camera} · ${s.fps} fps`+(!isArm&&s.roi?' · ROI':'')+(s.lid_roi?' · LID ROI':'');
if(s.cam_index!=null&&s.cam_index!==lastCamIdx){lastCamIdx=s.cam_index;document.getElementById('camNum').value=s.cam_index;}
if(s.cam_error)document.getElementById('camErr').textContent=s.cam_error;
isRec=!!s.recording;isBgFree=!!s.bg_free;
const bfb=document.getElementById('bgFreeBtn');
if(bfb){bfb.textContent=isBgFree?'배경 무관 공명: ON':'배경 무관 공명: OFF';bfb.classList.toggle('active',isBgFree);}
const rb=document.getElementById('recBtn');
rb.textContent=isRec?`■ 중지 (${s.rec_frames}f)`:'● 녹화';
rb.style.background=isRec?'var(--bad)':'#2b3440';
document.getElementById('recInfo').textContent=isRec?`녹화 중: ${s.rec_path}`:(s.rec_path?`저장됨: ${s.rec_path}`:'');
if(s.roi_note&&roiPts===null)document.getElementById('roiInfo').textContent=s.roi_note;
if(s.lid_roi_note&&roiTarget!=='lid')document.getElementById('lidRoiInfo').textContent=s.lid_roi_note;
document.getElementById('label').textContent=r.label||r.state||'-';
document.getElementById('rLid').textContent=r.lid||'-';
document.getElementById('rConf').textContent=(r.confidence!=null&&r.label)?String(r.confidence):'-';
document.getElementById('rLat').textContent=(r.latency_ms!=null&&r.label)?(r.latency_ms+' ms'):'-';
document.getElementById('rHint').textContent=r.hint||'';
const sc=s.slot_counts||{};const ks=Object.keys(sc);
document.getElementById('slotInfo').textContent=ks.length?('기억: '+ks.map(k=>k==='not_cup_live'?`오답 ${sc[k]}/48`:`${k} ${sc[k]}`).join(' · ')):'등록된 기억 없음';
const lsc=s.lid_slot_counts||{};const lks=Object.keys(lsc);
const lcv=s.lid_cv_acc!=null?` · 분리도 ${Math.round(s.lid_cv_acc*100)}% (자동 보정)`:(s.lid_trained?' · 자동 보정 완료':'');
document.getElementById('lidSlotInfo').textContent=lks.length?('보조 기억: '+lks.map(k=>k==='paper_cup_with_lid'?`닫힘 ${lsc[k]}`:(k==='paper_cup_no_lid'?`해제됨 ${lsc[k]}`:(k==='not_cup_live'?`빈구역 ${lsc[k]}`:`${k} ${lsc[k]}`))).join(' · ')+lcv):'보조 기억 없음 ([닫힘 / 해제됨 / 빈 구역] 각 1클릭 → 자동 보정)';
const lBg=!cl.has_roi?'#2b3440':((cl.moving||cl.status==='MOVING')?'#3b4252':(cl.stable?(cl.lid_removed?'var(--ok)':(cl.has_lid===true?'var(--warn)':'#2b3440')):'#2b3440'));
const lFg=(cl.has_roi&&!cl.moving&&cl.status!=='MOVING'&&cl.stable&&(cl.lid_removed||cl.has_lid===true))?'#09110c':'var(--fg)';
const lTxt=!cl.has_roi?'구역 미지정':((cl.moving||cl.status==='MOVING')?'이동 중':(cl.stable?(cl.lid_removed?`해제됨 ${cl.confidence}`:(cl.has_lid===true?`닫힘 ${cl.confidence}`:'빈 구역')):'대기'));
document.getElementById('lidBadge').innerHTML=`<span class="pill" style="background:${lBg};color:${lFg}">${escHtml(lTxt)}</span>`;
const off=s.offset||{};
if(!off.has_ref){document.getElementById('offInfo').textContent='';}
else if(off.dx_cm!=null&&off.dy_cm!=null){const cal=off.calibrated?'실측':'추정';document.getElementById('offInfo').textContent=`위치 오차: dx=${off.dx_cm>=0?'+':''}${Number(off.dx_cm).toFixed(2)}cm, dy=${off.dy_cm>=0?'+':''}${Number(off.dy_cm).toFixed(2)}cm (${off.ok?'허용 내':(off.reason||'범위 초과')}) · ${cal} ${off.px_per_cm?off.px_per_cm[0]:'-'}px/cm`;}
else{document.getElementById('offInfo').textContent=`픽업 기준점 [${off.ref_center_norm[0]}, ${off.ref_center_norm[1]}] 설정됨 (${off.reason||'컵 대기 중'})`;}
const stBg=c.stable?(c.is_cup?'var(--ok)':'var(--warn)'):'#2b3440';
const stFg=c.stable?'#09110c':'var(--fg)';
const stTxt=c.stable?(c.is_cup?'확정 · 등록 컵':'확정 · '+c.status):'대기';
document.getElementById('cupBadge').innerHTML=`<span class="pill" style="background:${stBg};color:${stFg}">${escHtml(stTxt)}</span>`;
const cn=c.center_norm?`[${c.center_norm[0]}, ${c.center_norm[1]}]`:'null';
document.getElementById('cupRows').innerHTML=row('is_cup',String(c.is_cup))+row('has_lid',String(c.has_lid))+row('stable',String(c.stable))+row('seq',String(c.seq))+row('center_norm',cn);
document.getElementById('cupJson').textContent=JSON.stringify(c,null,2);}catch(e){}}
let roiPts=null,roiTarget='main';
function startRoi(){roiTarget='main';roiPts=[];document.getElementById('roiInfo').textContent='화면에서 왼쪽 위 → 오른쪽 아래를 차례로 클릭하세요';}
function startLidRoi(){roiTarget='lid';roiPts=[];document.getElementById('lidRoiInfo').textContent='화면에서 뚜껑 확인 구역의 왼쪽 위 → 오른쪽 아래를 클릭하세요';}
async function setRoi(r){try{const res=await fetch('/roi',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({roi:r})});
let d={};try{d=await res.json();}catch(_){}
document.getElementById('roiInfo').textContent=res.ok?(r?'구역 저장됨':'구역 해제됨'):(d.error||'구역이 너무 작습니다');}
catch(e){document.getElementById('roiInfo').textContent='구역 저장 실패';}finally{roiPts=null;roiTarget='main';}}
async function setLidRoi(r){try{const res=await fetch('/check-lid-roi',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({roi:r})});
let d={};try{d=await res.json();}catch(_){}
document.getElementById('lidRoiInfo').textContent=res.ok?(r?'뚜껑 확인 구역 저장됨':'보조 구역 해제됨'):(d.error||'구역이 너무 작습니다');}
catch(e){document.getElementById('lidRoiInfo').textContent='보조 구역 저장 실패';}finally{roiPts=null;roiTarget='main';}}
document.getElementById('cam_img').addEventListener('click',e=>{if(roiPts===null)return;const b=e.target.getBoundingClientRect();
roiPts.push([(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height]);
const infoId=roiTarget==='lid'?'lidRoiInfo':'roiInfo';
if(roiPts.length===1){document.getElementById(infoId).textContent='이제 오른쪽 아래를 클릭하세요';}
else{const[a,c]=roiPts;if(roiTarget==='lid')setLidRoi([a[0],a[1],c[0],c[1]]);else setRoi([a[0],a[1],c[0],c[1]]);}});
setInterval(tick,300);tick();
</script></body></html>"""


def make_handler(panel: Panel):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path_only = self.path.split("?", 1)[0]
            if path_only == "/":
                body = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path_only == "/cup":
                self._send_json(200, panel.cup_state())
            elif path_only == "/check-lid":
                self._send_json(200, panel.check_lid_state())
            elif path_only in ("/offset", "/cup-offset"):
                self._send_json(200, panel.offset_state())
            elif path_only == "/state":
                self._send_json(200, panel.state())
            elif path_only == "/retina.jpg":
                jpg = panel.retina_jpeg_bytes()
                if jpg is None:
                    self.send_response(204)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    self.wfile.write(jpg)
            elif path_only == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while panel.running:
                        panel._viewer_at = time.monotonic()
                        with panel.lock:
                            jpg = panel.jpeg
                        if jpg:
                            self.wfile.write(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                + str(len(jpg)).encode("ascii")
                                + b"\r\n\r\n"
                                + jpg
                                + b"\r\n"
                            )
                        time.sleep(0.06)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/roi":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    self._send_json(200, panel.set_roi(body.get("roi")))
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/check-lid-roi":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    self._send_json(200, panel.set_check_lid_roi(body.get("roi")))
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/camera":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}")
                    self._send_json(200, panel.switch_camera(body.get("camera")))
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/record":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                    self._send_json(200, panel.set_recording(body.get("on")))
                except (ValueError, TypeError, OSError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/enroll":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                    self._send_json(
                        200,
                        panel.enroll_live(
                            body.get("slot", ""),
                            replace=bool(body.get("replace", False)),
                            zone=str(body.get("zone") or "main"),
                        ),
                    )
                except (ValueError, RuntimeError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/bg-mode":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                    self._send_json(200, panel.set_bg_free(body.get("bg_free")))
                except (ValueError, RuntimeError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/bg-add":
                try:
                    self._send_json(200, panel.add_bg_mode_live())
                except (ValueError, RuntimeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/pickup-ref":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                    self._send_json(
                        200,
                        panel.set_pickup_ref(
                            ref_center_norm=body.get("ref_center_norm"),
                            clear=bool(body.get("clear", False)),
                            max_offset_norm=body.get("max_offset_norm"),
                            mm_per_norm_x=body.get("mm_per_norm_x"),
                            mm_per_norm_y=body.get("mm_per_norm_y"),
                            belt_axis=body.get("belt_axis"),
                        ),
                    )
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/pickup-scale":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                    self._send_json(
                        200,
                        panel.calibrate_pickup_scale(
                            known_dx_cm=float(body.get("known_dx_cm", 0.0) or 0.0),
                            known_dy_cm=float(body.get("known_dy_cm", 0.0) or 0.0),
                            px_per_cm_x=body.get("px_per_cm_x"),
                            px_per_cm_y=body.get("px_per_cm_y"),
                            sign_x=body.get("sign_x"),
                            sign_y=body.get("sign_y"),
                            swap_xy=body.get("swap_xy"),
                            max_offset_cm=body.get("max_offset_cm"),
                            reset=bool(body.get("reset", False)),
                        ),
                    )
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/pickup-feedback":
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                    body = json.loads(self.rfile.read(n) or b"{}") if n else {}
                    self._send_json(
                        200,
                        panel.record_pickup_feedback(
                            offset_norm=body.get("offset_norm"),
                            delta_deg=body.get("delta_deg"),
                            succeeded=bool(body.get("succeeded", True)),
                            attempt=int(body.get("attempt", 0)),
                            reset=bool(body.get("reset", False)),
                        ),
                    )
                except (ValueError, TypeError, json.JSONDecodeError) as e:
                    self._send_json(400, {"ok": False, "error": str(e)})
                return
            if self.path == "/bg":
                panel.request_bg_reset()
                self.send_response(204)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
            else:
                self.send_error(404)

    return H


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="로봇팔 카메라 실시간 패널")
    ap.add_argument("--role", default="", help="카메라 역할명 (예: cam1, arm_cam — 탭 제목·녹화 파일명 구분)")
    ap.add_argument("--camera", type=int, default=2, help="카메라 번호 (CAM 1 웹캠 기본 2, 암캠 기본 3 — config.yaml 참조)")
    ap.add_argument("--fake-cam", action="store_true", help="카메라 없이 화면 구성만 확인")
    ap.add_argument("--follow", action="store_true",
                    help="카메라를 직접 열지 않고 run_dtra_arm --see 의 화면·판단을 보여 줌 (같이 쓸 때)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=int, default=15, help="카메라 캡처 FPS (기본 15 — USB 허브 대역폭 절감)")
    ap.add_argument("--bank", default=str(CUP_BANK), help=f"컵 기억 파일 (기본 {CUP_BANK})")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = 같은 네트워크의 다른 기기에서도 보기")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bg-free", action="store_true", help="배경 차분 없이 순수 Object-Centric 공명 모드로 실행 (암캠 권장)")
    ap.add_argument("--pause-on-arm-move", action="store_true", help="팔 이동 중 판별 일시 정지 (팔 부착 암캠용)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args(argv)

    panel = Panel(
        args.camera,
        args.fake_cam,
        args.width,
        args.height,
        Path(args.bank),
        follow=args.follow,
        cam_fps=args.fps,
        bg_free=args.bg_free,
        role=args.role,
        pause_on_arm_move=args.pause_on_arm_move,
    )
    worker = threading.Thread(target=panel.loop, daemon=True)
    worker.start()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(panel))
    srv.daemon_threads = True
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}/"
    print(f"패널: {url}   (끝내려면 Ctrl+C)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n종료")
    finally:
        panel.running = False
        srv.server_close()
        worker.join(timeout=2.0)
        panel.set_recording(False)
        if panel.cam is not None:
            panel.cam.release()
    return 0


if __name__ == "__main__":
    sys.exit(main())
