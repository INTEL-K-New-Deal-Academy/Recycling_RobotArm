"""그림자를 뺀 배경 차이 — `shadow_free_diff` 하나만 남은 모듈.

담당: D (승준, @5Color).

`vision/cup_classifier.py` 가 배경 비교로 컵 자리를 찾을 때 쓴다. 매 픽셀에서 배경과의 채널별 최대 차이를 구하되,
색(색도)은 같고 밝기만 줄어든 픽셀(그림자)은 0으로 둔다. 흰 뚜껑처럼 색은 같아도 더 밝아진 픽셀은 남긴다.
예전에 있던 배경 차분 컵 탐지기(`CupDetector`)는 쓰는 곳이 없어 지웠다 (#157).
런타임 의존성: NumPy (Pi 5용, torch 없음).
"""

from __future__ import annotations

import numpy as np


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
