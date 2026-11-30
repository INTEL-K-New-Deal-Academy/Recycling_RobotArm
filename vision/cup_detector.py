"""컵 찾기 — 학습 없이 배경 비교 + 팔 자기 마스크 제외 + 실시간 배경 갱신.

담당: D (승준, @5Color). 설계 문서 7.11~7.13절(역전파 없는 구조).

동작
  1. 작업 시작 때 빈 벨트 화면을 배경으로 기억한다(`reset_background`).
  2. 매 프레임 배경과 비교해 달라진 픽셀을 찾는다. 색은 같고 밝기만 줄어든 픽셀(그림자)은 뺀다.
  3. 배경을 찍은 뒤 팔이 움직여 달라진 자리(`vision/self_mask.py`, CAD + 관절값 + 자기보정 카메라)만 뺀다.
     팔이 가만히 있으면 이미 배경에 들어 있으므로 빼지 않는다(빼면 그리퍼 옆 컵 가장자리까지 깎인다).
  4. 가장 큰 덩어리에서 빨대처럼 가는 부분을 지우고(3x3 열림) 무게중심을 구한다.
     화면 경계에 크게 잘린 덩어리(경계 픽셀 수 / √면적 > 0.5)는 쓰지 않는다(잘리면 중심이 끌려감).
  5. 컵도 팔도 아닌 픽셀은 배경을 천천히 따라가게 갱신한다(조명이 서서히 바뀌는 것에 적응 = 실시간 학습).
출력: 컵 중심 픽셀(u, v). 로봇 좌표 변환·평행이동 t̂는 `dtra.core.t3_phase_gated_adapter.T3Estimator`가 맡는다.
런타임 의존성: NumPy + OpenCV (Pi 5용, torch 없음).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class CupDetectorConfig:
    rel_thresh: float = 0.35  # foreground = diff >= rel_thresh * max diff (and >= abs_thresh)
    abs_thresh: float = 18.0
    min_area_px: int = 20
    max_border_ratio: float = 0.5  # reject blobs clipped by the border: border pixels / sqrt(area)
    self_mask_dilate_px: int = 2
    bg_alpha: float = 0.05  # background follow rate on pixels that are neither cup nor arm
    fg_dilate_px: int = 3  # keep a margin around the cup out of the background update


def shadow_free_diff(img: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """max-channel |img - bg|, zeroed where the change looks like a cast shadow (same chroma, darker)."""
    x = img.astype(np.float32)
    b = bg.astype(np.float32)
    s, sb = x.sum(-1) + 3.0, b.sum(-1) + 3.0
    dchr = np.linalg.norm(x / s[..., None] - b / sb[..., None], axis=-1)
    ratio = s / sb  # < 1: the pixel got darker than the background
    d = np.abs(x - b).max(-1)
    # a cast shadow only DARKENS the background without changing its chromaticity; a white lid on a dark
    # belt is also chroma-neutral but BRIGHTER, so it must not be removed (bug fixed 2026-11-30)
    shadow = (ratio > 0.2) & (ratio < 0.92) & (dchr < 0.04)
    return np.where(shadow, 0.0, d)


class CupDetector:
    """One camera. Background-difference cup centroid with arm self-mask exclusion and online background update."""

    def __init__(self, cfg: Optional[CupDetectorConfig] = None) -> None:
        self.cfg = cfg or CupDetectorConfig()
        self.bg: Optional[np.ndarray] = None
        self.bg_self_mask: Optional[np.ndarray] = None
        self.last: Dict[str, object] = {}

    def reset_background(self, empty_frame: np.ndarray, self_mask: Optional[np.ndarray] = None) -> None:
        """Remember the empty-belt frame and (optionally) where the arm was when it was taken."""
        self.bg = empty_frame.astype(np.float32).copy()
        self.bg_self_mask = None if self_mask is None else self_mask.astype(bool).copy()

    def detect(self, frame: np.ndarray, self_mask: Optional[np.ndarray] = None, update_background: bool = True) -> Optional[np.ndarray]:
        """frame (H,W,3) uint8 -> cup centroid (u, v) in pixel-centre coordinates, or None."""
        import cv2

        if self.bg is None:
            raise RuntimeError("call reset_background(empty_frame) first")
        cfg = self.cfg
        h, w = frame.shape[:2]
        d = shadow_free_diff(frame, self.bg)
        excl = np.zeros((h, w), dtype=bool)
        if self_mask is not None:
            # Only where the arm's image footprint CHANGED since the background was taken: a static arm is
            # already in the background, and masking it would also shave off the cup next to the gripper.
            changed = self_mask.astype(bool) if self.bg_self_mask is None else (self_mask.astype(bool) ^ self.bg_self_mask)
            if changed.any():
                k = 2 * cfg.self_mask_dilate_px + 1
                excl = cv2.dilate(changed.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
                d = np.where(excl, 0.0, d)
        peak = float(d.max())
        fg = d >= max(cfg.abs_thresh, cfg.rel_thresh * peak)
        fg_open = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg_open, connectivity=8)
        uv: Optional[np.ndarray] = None
        info: Dict[str, object] = {"peak": peak, "n_blobs": int(n - 1)}
        blob = np.zeros((h, w), dtype=bool)
        if n > 1:
            j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            blob = lab == j
            vs, us = np.nonzero(blob)
            n_border = int(((us == 0) | (vs == 0) | (us == w - 1) | (vs == h - 1)).sum())
            border = n_border / max(float(np.sqrt(blob.sum())), 1.0)  # clipped edge length relative to blob size
            info.update({"area_px": int(blob.sum()), "border_ratio": round(border, 3)})
            if blob.sum() >= cfg.min_area_px and border <= cfg.max_border_ratio:
                wts = d[vs, us]
                uv = np.array([np.sum(wts * (us + 0.5)) / wts.sum(), np.sum(wts * (vs + 0.5)) / wts.sum()])
        if update_background:
            k = 2 * cfg.fg_dilate_px + 1
            keep = cv2.dilate((fg | blob).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) | excl
            a = np.where(keep, 0.0, cfg.bg_alpha)[..., None]
            self.bg = (1.0 - a) * self.bg + a * frame.astype(np.float32)
        info["uv"] = None if uv is None else uv.round(3).tolist()
        self.last = info
        return uv
