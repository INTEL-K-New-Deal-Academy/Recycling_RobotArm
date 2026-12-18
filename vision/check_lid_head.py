"""CAM 1 보조 `check_lid` ROI 전용 Where+What 분리 판별기 (`vision/check_lid_head.py`).

본질적 설계 철학 (Zero-Torch, 메인 `cup_manifold.py`와 완전 동일한 2단계 통합 원리):
  1. 1단계 — Where + OOD (단일 컵 매니폴드 O(1) 적분 이미지 스캔):
     - 구역이 넓어도, 컵이 무게 처짐·반동으로 상하좌우 ±20px 이상 흔들려도 O(1) 슬라이딩으로
       "그리퍼에 들린 컵"의 정확한 창 `(u0, v0, bw, bh)`를 먼저 찾는다.
     - 컵 매니폴드 직교 PCA 잔차가 자동 보정 임계값(`ood_resid_thresh`) 이상이면
       즉시 `빈 구역(no_cup)`으로 판정 → `열림`과 `빈 구역`의 라벨 충돌을 원천 소멸시킨다.
  2. 2단계 — What (정렬된 컵 창 기준 `닫힘 vs 열림` 2-클래스 닫힌해 Ridge, **Foveal Zoom 고해상도**):
     - 1단계가 찾아낸 정렬 컵 창 `(u0, v0, bw, bh)`를 **원본 고해상도 RGB에서 직접 크롭**해 `192×192 → 96×96`
       고해상도 망막(Stage-0 20ch + Weber-적응 Tonic ON/OFF 2ch + Black-Hat 미세 틈새·미세 에지 2ch = 24ch)을 추출한다.
     - **중심와 13영역(중심원 1 + 안쪽 링 4분할 + 외곽 결합선 8방위 45°)** + **V2/V4 24×24 채널 공분산(Gram 상삼각 300D)**
       5-스트림 균형 풀링(`898D`)으로, 뚜껑이 완전히 열린 빈 구멍뿐 아니라 **컵 위에 얹힌 채 한쪽 테두리만 몇 mm 들린
       살짝 열림(틈새 그림자·이중 테두리)**까지 희석 없이 정밀하게 포착한다.
     - `vision.cup_manifold`의 공통 수학 연산(Dual/Woodbury 고속 Ridge, O(1) 적분 스캔)을 재사용하고,
       Stage-1 + Stage-2 통합 out-of-fold LOGO 교차검증으로 누수 없는 `cv_acc`와 오라벨을 산출한다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision.cup_classifier import PureNumpyStage0
from vision.cup_manifold import (
    estimate_auto_box64,
    hflip_stage0,
    l2_normalize,
    pool_vbands,
    scan_vbands_integral,
    shift_stage0,
)

HEAD_FORMAT = "check_lid_manifold_v5"
CHECK_LID_N_BANDS = 6
CHECK_LID_FOVEAL_IN_SIZE = 192                                                       # Foveal Zoom 입력 (192x192 -> 96x96 망막)
CHECK_LID_FOVEAL_SECTORS = 13                                                        # 중심원 1 + 안쪽 링 4분할 + 외곽 결합선 8방위(45°)
CHECK_LID_TONIC_SECTORS = 5                                                          # 중심원 1 + 안쪽 링 4분할 (r<=0.70, 외곽 배경 명도 간섭 차단)
CHECK_LID_DETAIL_DIM = CHECK_LID_FOVEAL_SECTORS * 4 + 4                              # 56D (13영역 mean+p90 52D + 8방위 회전불변 비대칭 4D)
CHECK_LID_GRAM_DIM = (24 * 25) // 2                                                  # 300D (24x24 채널 공분산 상삼각)
CHECK_LID_MAN_DIM = 20 * (CHECK_LID_N_BANDS + 1)                                     # 140D (VB6 mean + Global) — Where+OOD
CHECK_LID_HEAD_DIM = (
    (20 * 2) * CHECK_LID_FOVEAL_SECTORS
    + 2 * CHECK_LID_TONIC_SECTORS
    + CHECK_LID_DETAIL_DIM
    + CHECK_LID_GRAM_DIM
)                                                                                    # 886D — What
CHECK_LID_FEAT_DIM = CHECK_LID_HEAD_DIM
_GRAM_TRIU_IDX = np.triu_indices(24)
_BH_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_BH_K11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
_FOVEAL_MASK_CACHE: Dict[Tuple[int, int], Tuple[List[np.ndarray], np.ndarray]] = {}
CANONICAL_CLASSES: Tuple[str, ...] = ("empty", "closed", "open")
CUP_CLASSES: Tuple[str, ...] = ("closed", "open")
SLOT_TO_CLASS: Dict[str, str] = {
    "paper_cup_with_lid": "closed",
    "clear_pet_with_lid": "closed",
    "closed": "closed",
    "paper_cup_no_lid": "open",
    "clear_pet_no_lid": "open",
    "open": "open",
    "not_cup": "empty",
    "not_cup_live": "empty",
    "empty": "empty",
}
CLASS_TO_STATUS: Dict[str, Tuple[str, bool, Optional[bool]]] = {
    "empty": ("OTHER_TRASH", False, None),
    "closed": ("paper_cup_with_lid", True, True),
    "open": ("paper_cup_no_lid", True, False),
}

# 정렬된 컵 창 기준 미세 정합 오차(stride=2 스캔 ±2px, 상하 미세 흔들림 ±3px) 흡수 증강
_ALIGN_SHIFTS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
)
_ALIGN_HFLIP_SHIFTS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
)


@dataclass
class CheckLidPrediction:
    status: str                  # "paper_cup_with_lid" | "paper_cup_no_lid" | "OTHER_TRASH" | "UNKNOWN"
    is_cup: bool
    has_lid: Optional[bool]
    lid_removed: bool
    confidence: float            # calibrated probability [0, 1]
    margin: float                # top1 - top2 probability margin
    probs: Dict[str, float]      # {"empty": ..., "closed": ..., "open": ...}
    trained_head: bool           # True if Where+What (>=2 classes) was fitted
    ambiguous_lid: bool          # True if open/closed tie was conservatively routed to closed
    latency_ms: float
    cup_bbox64: Optional[Tuple[int, int, int, int]] = None
    where_resid: float = 0.0


def _estimate_cup_box_from_diff(
    e_cup: np.ndarray,
    e_empty_med: Optional[np.ndarray],
) -> Tuple[int, int, int, int]:
    """빈 구역 중앙값 대비 변화량(또는 경계 대비)으로 64x64 기준 타이트한 컵 박스 (u0, v0, w, h)를 찾는다."""
    if e_empty_med is not None:
        diff = np.linalg.norm(e_cup - e_empty_med, axis=0).astype(np.float32)
        peak = float(diff.max())
        if peak > 1e-3:
            floor = max(0.30 * peak, float(np.percentile(diff, 55)))
            w_map = np.maximum(diff - floor, 0.0)
            tot = float(w_map.sum())
            if tot > 1e-6:
                xs = np.arange(64, dtype=np.float32)[None, :]
                ys = np.arange(64, dtype=np.float32)[:, None]
                cx = float((w_map * xs).sum() / tot)
                cy = float((w_map * ys).sum() / tot)
                sx = float(np.sqrt(((w_map * (xs - cx) ** 2).sum()) / tot))
                sy = float(np.sqrt(((w_map * (ys - cy) ** 2).sum()) / tot))
                w = int(np.clip(round(3.2 * sx), 18, 56))
                h = int(np.clip(round(3.6 * sy), 20, 60))
                u0 = max(0, min(64 - w, int(round(cx - 0.5 * w))))
                v0 = max(0, min(64 - h, int(round(cy - 0.5 * h))))
                return u0, v0, w, h
    return estimate_auto_box64([e_cup])


def _softmax(logits: np.ndarray, temp: float = 0.22) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / max(float(temp), 1e-4)
    z = z - float(np.max(z))
    e = np.exp(z)
    s = float(np.sum(e))
    return (e / max(s, 1e-12)).astype(np.float32)


def _compute_tonic_on_off(lum_crop: np.ndarray) -> np.ndarray:
    """정렬된 컵 창 내부의 조명 무관(Weber-Fechner 적응) 망막 지속 명도 ON/OFF 2채널을 계산한다.

    - ON(ch 0): 컵 평균보다 밝은 면 (하얀/반투명 뚜껑 표면)
    - OFF(ch 1): 컵 평균보다 어두운 면 (열린 컵 내부의 어두운 빈 구멍·검은 빨대)
    """
    y = np.asarray(lum_crop, dtype=np.float32)
    mu = float(y.mean())
    sd = float(y.std()) + 12.0
    z = (y - mu) / sd
    return np.stack([np.maximum(z, 0.0), np.maximum(-z, 0.0)], axis=0).astype(np.float32)


def _compute_fine_detail_channels(y_hi: np.ndarray) -> np.ndarray:
    """고해상도 명도 맵(192x192)에서 조명 무관 미세 틈새(Black-Hat) + 미세 이중 테두리(Top-Hat) 2채널을 계산해 2x2 max-pool(96x96)한다.

    - ch 0 (Dark Crevice / Black-Hat): 뚜껑이 살짝 들릴 때 컵 테두리와 뚜껑 사이에 생기는 얇은 어두운 틈새 그림자 포착
    - ch 1 (Bright Thin Rim / Top-Hat): 컵 림과 어긋난 뚜껑 테두리·반투명 돔 림의 얇은 밝은 이중 윤곽선 포착
    - 넓은 배경 경계(벽·책상 단차)에는 반응이 거의 0이라 배경 이동에 강건하다.
    """
    y = np.asarray(y_hi, dtype=np.float32)
    # 전역 밝기 변화(±25% 등)에 둔감하도록 표준편차 기준 Weber 정규화
    y_norm = y / (float(y.std()) + 12.0)
    bh5 = cv2.morphologyEx(y_norm, cv2.MORPH_BLACKHAT, _BH_K5)
    bh11 = cv2.morphologyEx(y_norm, cv2.MORPH_BLACKHAT, _BH_K11)
    crev = (0.55 * bh5 + 0.45 * bh11).astype(np.float32)
    th5 = cv2.morphologyEx(y_norm, cv2.MORPH_TOPHAT, _BH_K5)
    th11 = cv2.morphologyEx(y_norm, cv2.MORPH_TOPHAT, _BH_K11)
    ridge = (0.55 * th5 + 0.45 * th11).astype(np.float32)

    h2 = (y.shape[0] // 2) * 2
    w2 = (y.shape[1] // 2) * 2
    crev_p = np.maximum(
        np.maximum(crev[0:h2:2, 0:w2:2], crev[0:h2:2, 1:w2:2]),
        np.maximum(crev[1:h2:2, 0:w2:2], crev[1:h2:2, 1:w2:2]),
    )
    ridge_p = np.maximum(
        np.maximum(ridge[0:h2:2, 0:w2:2], ridge[0:h2:2, 1:w2:2]),
        np.maximum(ridge[1:h2:2, 0:w2:2], ridge[1:h2:2, 1:w2:2]),
    )
    return np.stack([crev_p, ridge_p], axis=0).astype(np.float32)


def _get_foveal_masks(h: int, w: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """중심와 13영역(중심원 1 + 안쪽 링 4분할 + 외곽 결합선 8방위 45°)과 Gram 영역 마스크를 캐시한다."""
    key = (int(h), int(w))
    cached = _FOVEAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    rr = np.sqrt(xx * xx + yy * yy)
    ang = (np.degrees(np.arctan2(yy, xx)) + 360.0) % 360.0

    m0 = rr <= 0.38
    if not m0.any():
        m0[h // 2, w // 2] = True
    m_mid = (rr > 0.38) & (rr <= 0.70)
    # 외곽 결합선 링 상한(rr <= 1.02)을 두어 정사각형 네 귀퉁이(배경 코너 rr>1.02)가 8방위 특징을 오염시키지 않게 한다.
    m_seam = (rr > 0.70) & (rr <= 1.02)

    raw_masks: List[np.ndarray] = [m0]
    # 안쪽 링 4사분면 (뚜껑 상단 면·빨대 위치)
    for qi in range(4):
        a0, a1 = qi * 90.0, (qi + 1) * 90.0
        raw_masks.append(m_mid & (ang >= a0) & (ang < a1))
    # 외곽 결합선 8방위 (45°씩 — 컵-뚜껑 결합선 국소 들뜸 틈새 분리 포착)
    for wi in range(8):
        a0, a1 = wi * 45.0, (wi + 1) * 45.0
        raw_masks.append(m_seam & (ang >= a0) & (ang < a1))

    masks = [m if m.any() else m0 for m in raw_masks]
    mask_idxs = [np.flatnonzero(m).astype(np.int32) for m in masks]
    fov_m = rr <= 0.96
    if not fov_m.any():
        fov_m = np.ones((h, w), dtype=bool)
    fov_idx = np.flatnonzero(fov_m).astype(np.int32)
    _FOVEAL_MASK_CACHE[key] = (mask_idxs, fov_idx)
    return mask_idxs, fov_idx


def _pool_foveal_gram(
    e20_crop: np.ndarray,
    tonic2_crop: np.ndarray,
    detail2_crop: np.ndarray,
) -> np.ndarray:
    """고해상도 Foveal Zoom(96x96) 컵 창에서 중심와 13영역 + V2/V4 채널 공분산(24×24 Gram) 5-스트림 균형 특징(886D)을 추출한다.

    1) 중심와 13영역 Stage-0 mean           (260D, L2=1.0, 가중치 1.00) — 중심 1 + 안쪽 4 + 외곽 결합선 8방위
    2) 중심와 13영역 Stage-0 max            (260D, L2=1.0, 가중치 0.55) — 얇은 투명 돔 림·빨대 피크 보존
    3) 중심와 내부 5영역 Tonic ON/OFF mean  (10D,  L2=1.0, 가중치 0.28) — 정중앙 하얀 뚜껑 면 vs 어두운 빈 구멍
    4) 중심와 13영역 Crevice/Rim + 비대칭   (56D,  L2=1.0, 가중치 0.25) — 국소 방위별 들뜸 틈새·이중 테두리 피크
    5) V2/V4 채널 공분산 Gram 상삼각         (300D, L2=1.0, 가중치 0.90) — 24ch 동시 발화(재질·틈새·에지 결속)
    """
    h, w = int(e20_crop.shape[1]), int(e20_crop.shape[2])
    mask_idxs, fov_idx = _get_foveal_masks(h, w)
    e20_f = e20_crop.reshape(20, -1)
    ton_f = tonic2_crop.reshape(2, -1)
    det_f = detail2_crop.reshape(2, -1)

    mean_parts: List[np.ndarray] = []
    max_parts: List[np.ndarray] = []
    tonic_parts: List[np.ndarray] = []
    detail_parts: List[np.ndarray] = []
    seam_p90_list: List[np.ndarray] = []
    for idx_m, midx in enumerate(mask_idxs):
        ce = e20_f[:, midx]
        cd = det_f[:, midx]
        mean_parts.append(ce.mean(axis=1))
        max_parts.append(ce.max(axis=1))
        if idx_m < CHECK_LID_TONIC_SECTORS:  # 중심원 + 안쪽 4분할(r<=0.70)에서만 지속 명도 추출 (외곽 배경 간섭 차단)
            tonic_parts.append(ton_f[:, midx].mean(axis=1))
        n_pix = int(cd.shape[1])
        k90 = max(0, min(n_pix - 1, int(round(0.90 * (n_pix - 1)))))
        cd_p90 = np.partition(cd, k90, axis=1)[:, k90]
        detail_parts.append(np.concatenate([cd.mean(axis=1), cd_p90], axis=0))
        if idx_m >= CHECK_LID_TONIC_SECTORS:  # 외곽 결합선 8방위 (W0~W7)
            seam_p90_list.append(cd_p90)

    # 회전·좌우반전 불변 결합선 비대칭 통계 4D: 8방위 중 최강 틈새/에지 피크(max) + 편차(max - min)
    seam_arr = np.stack(seam_p90_list, axis=0)  # (8, 2)
    seam_max = seam_arr.max(axis=0)
    seam_span = seam_max - seam_arr.min(axis=0)
    detail_parts.append(np.concatenate([seam_max, seam_span], axis=0))

    v_mean = l2_normalize(np.concatenate(mean_parts, axis=0).astype(np.float32))
    v_max = l2_normalize(np.concatenate(max_parts, axis=0).astype(np.float32))
    v_tonic = l2_normalize(np.concatenate(tonic_parts, axis=0).astype(np.float32))
    # 희소 틈새·테두리 피크가 Ridge 가중치를 독식하지 않도록 sqrt 파워 압축 + 균형 가중치 적용
    d_raw = np.concatenate(detail_parts, axis=0).astype(np.float32)
    v_detail = l2_normalize(np.sqrt(np.maximum(d_raw, 0.0) + 1e-6).astype(np.float32))

    # V2/V4 2차 통계: 중심~결합선(rr <= 0.96) 영역에서 24ch 채널 공분산(Gram) + signed-sqrt 파워 정규화
    x_mat = np.concatenate([e20_f[:, fov_idx], ton_f[:, fov_idx], det_f[:, fov_idx]], axis=0)  # (24, N)
    gram = (x_mat @ x_mat.T) / max(float(x_mat.shape[1]), 1.0)
    g_tri = gram[_GRAM_TRIU_IDX]
    g_tri = np.sign(g_tri) * np.sqrt(np.abs(g_tri) + 1e-8)
    v_gram = l2_normalize(g_tri.astype(np.float32))

    return l2_normalize(
        np.concatenate([v_mean, 0.55 * v_max, 0.28 * v_tonic, 0.25 * v_detail, 0.90 * v_gram], axis=0).astype(np.float32)
    )


def _solve_balanced_krr(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    reg: float = 0.01,
    gamma_scale: float = 1.5,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """클래스 균형 가중 비선형 RBF+Cos² 커널 Ridge 닫힌해(비정규화 절편 포함)를 계산한다.

    선형 Ridge가 고차원(886D, 분산 ~0.02)에서 다중 모드(빨대색·무게 처짐·각도)를
    단일 평면으로 자르며 과소적합되는 문제를 해소한다. 대역폭 `gamma`는 학습셋 중앙값만으로 산출한다.
    """
    Xf = np.asarray(X, dtype=np.float64)
    yf = np.asarray(y, dtype=np.int32)
    n = Xf.shape[0]
    counts = np.bincount(yf, minlength=k).astype(np.float64)
    w = np.zeros(n, dtype=np.float64)
    for c in range(k):
        if counts[c] > 0:
            w[yf == c] = 1.0 / (float(k) * counts[c])
    if sample_weights is not None:
        w *= np.maximum(np.asarray(sample_weights, dtype=np.float64), 1e-6)
    w /= max(float(w.sum()), 1e-12)

    dots = np.clip(Xf @ Xf.T, -1.0, 1.0)
    dist2 = np.maximum(0.0, 2.0 - 2.0 * dots)
    pos_d = dist2[dist2 > 1e-6]
    med = float(np.median(pos_d)) if pos_d.size > 0 else 1.0
    gamma = float(gamma_scale) / max(med, 1e-3)
    K = 0.7 * np.exp(-gamma * dist2) + 0.3 * (np.maximum(0.0, dots) ** 2)

    Y = np.zeros((n, k), dtype=np.float64)
    Y[np.arange(n), yf] = 1.0

    # min sum_i w_i ||f(x_i) - y_i||^2 + reg * ||f||_H^2,  f(x) = K(x, X) alpha + b
    M = np.zeros((n + 1, n + 1), dtype=np.float64)
    M[:n, :n] = K + np.diag(max(float(reg), 1e-6) / np.maximum(w, 1e-12))
    M[:n, n] = 1.0
    M[n, :n] = 1.0
    rhs = np.zeros((n + 1, k), dtype=np.float64)
    rhs[:n] = Y
    try:
        sol = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return (
        Xf.astype(np.float32),
        sol[:n].astype(np.float32),
        sol[n].astype(np.float32),
        float(gamma),
    )


def _predict_balanced_krr(
    q: np.ndarray,
    X_sup: np.ndarray,
    alpha: np.ndarray,
    b: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """단일 L2 정규화 특징 벡터 `q` (D,)에 대한 비선형 RBF+Cos² 커널 로짓 (k,)을 계산한다."""
    dots = np.clip(X_sup @ np.asarray(q, dtype=np.float32), -1.0, 1.0)
    dist2 = np.maximum(0.0, 2.0 - 2.0 * dots)
    k_vec = 0.7 * np.exp(-np.float32(gamma) * dist2) + 0.3 * (np.maximum(0.0, dots) ** 2)
    return (k_vec @ alpha + b).astype(np.float32)


class CheckLidHead:
    """보조 `check_lid` 구역 전용 Where+What 분리 Zero-Torch 판별기 (`check_lid_manifold_v5`)."""

    def __init__(
        self,
        reg_lambda: float = 0.18,
        temperature: float = 0.22,
        max_samples_per_class: int = 40,
        open_safety_margin: float = 0.06,
        k_sub: int = 4,
        scan_stride: int = 2,
        stage0: Optional[PureNumpyStage0] = None,
        stage0_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        krr_reg: float = 0.01,
        krr_gamma_scale: float = 1.5,
    ) -> None:
        self.reg_lambda = float(reg_lambda)
        self.krr_reg = float(krr_reg)
        self.krr_gamma_scale = float(krr_gamma_scale)
        self.temperature = float(temperature)
        self.max_samples_per_class = int(max_samples_per_class)
        self._base_open_safety_margin = float(open_safety_margin)
        self.open_safety_margin = float(open_safety_margin)
        self.k_sub = int(k_sub)
        self.scan_stride = int(scan_stride)
        self.stage0 = stage0 if stage0 is not None else PureNumpyStage0()
        # 선택적 고속 Stage-0 콜백 (예: Stage0CupClassifier ONNX 세션 공유 -> Pi 5에서도 ~4x 고속)
        self._stage0_fn = stage0_fn

        # 세션 내 원본 Stage-0 맵 + 고해상도 RGB 캐시 (재정렬·Foveal Zoom 재보정용)
        self.raw_maps: Dict[str, List[np.ndarray]] = {}
        self.raw_rgbs: Dict[str, List[np.ndarray]] = {}
        # (u0, v0, bw, bh) 불변 시 Foveal Zoom 중복 추출을 건너뛰기 위한 세션 특징 캐시
        self._aligned_cache: Dict[str, List[Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]]] = {}
        # 저장/복원 및 증분 학습용 특징 캐시
        self.raw_man_samples: Dict[str, List[np.ndarray]] = {}   # closed/open -> [(5, 140), ...]
        self.raw_head_samples: Dict[str, List[np.ndarray]] = {}  # closed/open -> [(5, 886), ...]
        self.full_bases: Dict[str, List[np.ndarray]] = {}        # empty/closed/open -> [(140,), ...]
        self.empty_map_med: Optional[np.ndarray] = None          # (20, 64, 64) float32
        self.empty_min_resids: List[float] = []

        # 1단계: Where + OOD (단일 컵 매니폴드 PCA 잔차)
        self.win_wh: Tuple[int, int] = (32, 36)
        self.mu_man: Optional[np.ndarray] = None
        self.Uk: Optional[np.ndarray] = None
        self.ood_resid_thresh: float = 0.30
        self.cup_resid_med: float = 0.05

        # 2단계: What (정렬된 컵 창 기준 closed vs open 2-클래스 비선형 RBF+Cos² 커널 Ridge)
        self.active_classes: List[str] = []
        self.cup_classes: List[str] = []
        self.krr_X: Optional[np.ndarray] = None
        self.krr_alpha: Optional[np.ndarray] = None
        self.krr_b: Optional[np.ndarray] = None
        self.krr_gamma: float = 1.0
        self.mean_vec: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.class_centroids: Dict[str, np.ndarray] = {}
        self.cv_acc: Optional[float] = None
        self.suspected_mislabels: List[dict] = []
        self.fit_ms: float = 0.0

    @property
    def is_ready(self) -> bool:
        return any(self._class_count(c) > 0 for c in CANONICAL_CLASSES)

    @property
    def is_trained(self) -> bool:
        has_where = self.mu_man is not None and self.Uk is not None
        if len(self.cup_classes) >= 2 and self.krr_alpha is not None and has_where:
            return True
        if len(self.cup_classes) == 1 and self._class_count("empty") > 0 and has_where:
            return True
        return False

    def _class_count(self, cls: str) -> int:
        if cls in self.raw_maps and len(self.raw_maps[cls]) > 0:
            return len(self.raw_maps[cls])
        if cls in self.full_bases and len(self.full_bases[cls]) > 0:
            return len(self.full_bases[cls])
        if cls in self.raw_man_samples:
            return len(self.raw_man_samples[cls])
        return 0

    def slot_counts(self) -> Dict[str, int]:
        """UI 표시용 슬롯 카운트 (기존 키 이름 호환)."""
        key_map = {
            "closed": "paper_cup_with_lid",
            "open": "paper_cup_no_lid",
            "empty": "not_cup_live",
        }
        out: Dict[str, int] = {}
        for cls in CANONICAL_CLASSES:
            cnt = self._class_count(cls)
            if cnt > 0:
                out[key_map[cls]] = cnt
        return out

    def _extract_stage0(self, rgb: np.ndarray) -> np.ndarray:
        """RGB 프레임에서 20ch 64x64 원시 Stage-0 망막 응답을 추출한다 (`cup_manifold.py`와 동일)."""
        if rgb.shape[0] != 128 or rgb.shape[1] != 128:
            rgb128 = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
        else:
            rgb128 = rgb
        if self._stage0_fn is not None:
            return np.asarray(self._stage0_fn(rgb128), dtype=np.float32)
        return self.stage0.retina_response(rgb128).astype(np.float32, copy=False)

    @staticmethod
    def _prep_cached_rgb(rgb: np.ndarray) -> np.ndarray:
        """세션 캐시용 고해상도 RGB를 메모리 과부하 없이(긴 변 최대 256px) 보존한다."""
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        if max(h, w) > 256:
            scale = 256.0 / float(max(h, w))
            return cv2.resize(rgb, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def _extract_foveal_what_maps(
        self,
        rgb_full: np.ndarray,
        u0: int,
        v0: int,
        bw: int,
        bh: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """원본 고해상도 RGB에서 정렬된 컵 창만 직접 크롭해 192x192 -> 96x96 Foveal Zoom 24ch 맵을 추출한다."""
        h_f, w_f = int(rgb_full.shape[0]), int(rgb_full.shape[1])
        x0 = max(0, min(w_f - 1, int(round(u0 * w_f / 64.0))))
        x1 = max(x0 + 1, min(w_f, int(round((u0 + bw) * w_f / 64.0))))
        y0 = max(0, min(h_f - 1, int(round(v0 * h_f / 64.0))))
        y1 = max(y0 + 1, min(h_f, int(round((v0 + bh) * h_f / 64.0))))
        crop_rgb = rgb_full[y0:y1, x0:x1]
        interp = cv2.INTER_AREA if (crop_rgb.shape[0] >= CHECK_LID_FOVEAL_IN_SIZE and crop_rgb.shape[1] >= CHECK_LID_FOVEAL_IN_SIZE) else cv2.INTER_LINEAR
        rgb_hi = cv2.resize(crop_rgb, (CHECK_LID_FOVEAL_IN_SIZE, CHECK_LID_FOVEAL_IN_SIZE), interpolation=interp)

        e20_hi = self.stage0.retina_response(rgb_hi).astype(np.float32, copy=False)
        xf = np.clip(rgb_hi.astype(np.float32), 0.0, 255.0)
        y_hi = 0.299 * xf[..., 0] + 0.587 * xf[..., 1] + 0.114 * xf[..., 2]
        lum_half = (0.25 * (y_hi[0::2, 0::2] + y_hi[0::2, 1::2] + y_hi[1::2, 0::2] + y_hi[1::2, 1::2])).astype(np.float32)
        tonic_hi = _compute_tonic_on_off(lum_half)
        detail_hi = _compute_fine_detail_channels(y_hi)
        return e20_hi, tonic_hi, detail_hi

    def _crop_augmented_pair(
        self,
        e_map: np.ndarray,
        rgb_full: np.ndarray,
        u0: int,
        v0: int,
        bw: int,
        bh: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """정렬된 (u0, v0, bw, bh) 컵 창에서 5개 이동 증강 뷰의 (Where 140D, What 898D) 쌍을 추출한다.

        - 좌우 반전(hflip)을 제거해 훅 당김 방향에 따른 국소 방위(예: 7~10시 들뜸 틈새)를 그대로 보존한다.
        """
        crop_where = e_map[:, v0 : v0 + bh, u0 : u0 + bw]
        crop_where_flip = hflip_stage0(crop_where)
        e20_hi, tonic_hi, detail_hi = self._extract_foveal_what_maps(rgb_full, u0, v0, bw, bh)
        e20_hi_flip = hflip_stage0(e20_hi)
        tonic_hi_flip = tonic_hi[:, :, ::-1].copy()
        detail_hi_flip = detail_hi[:, :, ::-1].copy()
        hi_h, hi_w = int(e20_hi.shape[1]), int(e20_hi.shape[2])
        man_vecs: List[np.ndarray] = []
        head_vecs: List[np.ndarray] = []
        for dy, dx in _ALIGN_SHIFTS:
            sc_w = shift_stage0(crop_where, dy, dx)
            man_vecs.append(pool_vbands(sc_w, CHECK_LID_N_BANDS))
            dy_hi = int(round(dy * hi_h / max(bh, 1)))
            dx_hi = int(round(dx * hi_w / max(bw, 1)))
            head_vecs.append(
                _pool_foveal_gram(
                    shift_stage0(e20_hi, dy_hi, dx_hi),
                    shift_stage0(tonic_hi, dy_hi, dx_hi),
                    shift_stage0(detail_hi, dy_hi, dx_hi),
                )
            )
        # 좌우 반전(hflip) 증강 3뷰: 배경 좌우 비대칭 억제 + 반대쪽(우측) 들뜸 틈새까지 일반화
        for dy, dx in _ALIGN_HFLIP_SHIFTS:
            man_vecs.append(pool_vbands(shift_stage0(crop_where_flip, dy, dx), CHECK_LID_N_BANDS))
            dy_hi = int(round(dy * hi_h / max(bh, 1)))
            dx_hi = int(round(dx * hi_w / max(bw, 1)))
            head_vecs.append(
                _pool_foveal_gram(
                    shift_stage0(e20_hi_flip, dy_hi, dx_hi),
                    shift_stage0(tonic_hi_flip, dy_hi, dx_hi),
                    shift_stage0(detail_hi_flip, dy_hi, dx_hi),
                )
            )
        return np.stack(man_vecs, axis=0).astype(np.float32), np.stack(head_vecs, axis=0).astype(np.float32)

    def _scan_where(
        self,
        e_map: np.ndarray,
        bw: int,
        bh: int,
        mu: np.ndarray,
        Uk: np.ndarray,
    ) -> Tuple[float, Tuple[int, int, int, int], np.ndarray]:
        """O(1) 2D 적분 이미지로 전 화면을 스캔해 컵 매니폴드 직교 잔차가 최소인 창을 찾는다."""
        feats, xs, ys = scan_vbands_integral(
            e_map, bw, bh, n_bands=CHECK_LID_N_BANDS, scan_stride=self.scan_stride
        )
        d = feats - mu
        coeff = d @ Uk
        resid_sq = np.sum((d - coeff @ Uk.T) ** 2, axis=1)
        resids = np.sqrt(np.maximum(resid_sq, 0.0))
        bi = int(np.argmin(resids))
        gy, gx = divmod(bi, len(xs))
        u0, v0 = int(xs[gx]), int(ys[gy])
        return float(resids[bi]), (u0, v0, bw, bh), feats[bi]

    @staticmethod
    def resolve_class(slot: str) -> str:
        key = str(slot or "").strip()
        if key in SLOT_TO_CLASS:
            return SLOT_TO_CLASS[key]
        if key.startswith("not_cup_"):
            return "empty"
        raise ValueError(f"보조 뚜껑 구역에서 지원하지 않는 슬롯입니다: {slot!r}")

    def enroll(
        self,
        slot: str,
        frames_rgb: Sequence[np.ndarray],
        replace: bool = False,
    ) -> dict:
        """실시간 프레임을 등록하고 Where+OOD 매니폴드와 정렬 What Ridge 헤드를 즉시 재적합한다."""
        cls = self.resolve_class(slot)
        if not frames_rgb:
            raise ValueError("등록할 보조 구역 프레임이 비어 있습니다.")

        new_maps = [self._extract_stage0(f) for f in frames_rgb]
        new_rgbs = [self._prep_cached_rgb(f) for f in frames_rgb]
        new_bases = [pool_vbands(m, CHECK_LID_N_BANDS) for m in new_maps]

        # 동일 정지 화면 연타 경고(유사도 >= 0.996)
        dup_warn = False
        prev_bases = [] if replace else list(self.full_bases.get(cls, []))
        if prev_bases:
            pmat = np.stack(prev_bases, axis=0)
            for nb in new_bases:
                if float((pmat @ nb).max()) >= 0.996:
                    dup_warn = True
                    break

        is_loaded_incremental = (
            (not replace)
            and (cls not in self.raw_maps)
            and (len(self.full_bases.get(cls, [])) > 0 or len(self.raw_man_samples.get(cls, [])) > 0)
        )
        # 로드된 이전 세션 컵 특징이 남아 있는 상태에서 empty만 덮어쓰면 배경·창 불일치 가능 -> 경고 표시
        stale_cup_warn = bool(
            replace
            and cls == "empty"
            and any(
                len(self.raw_man_samples.get(c, [])) > 0 and len(self.raw_maps.get(c, [])) == 0
                for c in CUP_CLASSES
            )
        )

        if replace:
            self.raw_maps[cls] = list(new_maps)
            self.raw_rgbs[cls] = list(new_rgbs)
            self._aligned_cache[cls] = []
            self.full_bases[cls] = list(new_bases)
            if cls in CUP_CLASSES:
                self.raw_man_samples[cls] = []
                self.raw_head_samples[cls] = []
            else:
                self.empty_min_resids = []
        elif is_loaded_incremental:
            self.full_bases.setdefault(cls, []).extend(new_bases)
            if cls in CUP_CLASSES:
                bw, bh = self.win_wh
                self.raw_man_samples.setdefault(cls, [])
                self.raw_head_samples.setdefault(cls, [])
                for m, rf in zip(new_maps, new_rgbs):
                    if self.mu_man is not None and self.Uk is not None:
                        _, (u0, v0, _, _), _ = self._scan_where(m, bw, bh, self.mu_man, self.Uk)
                    else:
                        bu0, bv0, bw_i, bh_i = _estimate_cup_box_from_diff(m, self.empty_map_med)
                        u0 = max(0, min(64 - bw, int(round(bu0 + 0.5 * bw_i - 0.5 * bw))))
                        v0 = max(0, min(64 - bh, int(round((bv0 + bh_i) - bh))))
                    mg, hg = self._crop_augmented_pair(m, rf, u0, v0, bw, bh)
                    self.raw_man_samples[cls].append(mg)
                    self.raw_head_samples[cls].append(hg)
                if len(self.raw_man_samples[cls]) > self.max_samples_per_class:
                    self.raw_man_samples[cls] = self.raw_man_samples[cls][-self.max_samples_per_class :]
                    self.raw_head_samples[cls] = self.raw_head_samples[cls][-self.max_samples_per_class :]
            else:
                if self.mu_man is not None and self.Uk is not None:
                    bw, bh = self.win_wh
                    for m in new_maps:
                        r_e, _, _ = self._scan_where(m, bw, bh, self.mu_man, self.Uk)
                        self.empty_min_resids.append(r_e)
                if len(self.empty_min_resids) > self.max_samples_per_class:
                    self.empty_min_resids = self.empty_min_resids[-self.max_samples_per_class :]
        else:
            self.raw_maps.setdefault(cls, []).extend(new_maps)
            self.raw_rgbs.setdefault(cls, []).extend(new_rgbs)
            self.full_bases.setdefault(cls, []).extend(new_bases)
            if len(self.raw_maps[cls]) > self.max_samples_per_class:
                self.raw_maps[cls] = self.raw_maps[cls][-self.max_samples_per_class :]
                self.raw_rgbs[cls] = self.raw_rgbs[cls][-self.max_samples_per_class :]
                if cls in self._aligned_cache:
                    self._aligned_cache[cls] = self._aligned_cache[cls][-self.max_samples_per_class :]

        if len(self.full_bases.get(cls, [])) > self.max_samples_per_class:
            self.full_bases[cls] = self.full_bases[cls][-self.max_samples_per_class :]

        self._refit()

        bases = self.full_bases.get(cls, [])
        if bases:
            bmat = np.stack(bases, axis=0)
            cent = l2_normalize(bmat.mean(axis=0))
            self_sim = float((bmat @ cent).mean())
        else:
            self_sim = 1.0
        status_name, is_cup, _ = CLASS_TO_STATUS[cls]
        return {
            "label": status_name if cls != "empty" else "not_cup_live",
            "class_name": cls,
            "num_samples": self._class_count(cls),
            "added_samples": len(new_maps),
            "self_sim": round(self_sim, 4),
            "is_cup": bool(is_cup),
            "trained_head": self.is_trained,
            "cv_acc": self.cv_acc,
            "fit_ms": round(self.fit_ms, 2),
            "skipped_encroaching": 0,
            "duplicate_warn": dup_warn,
            "stale_cup_warn": stale_cup_warn,
            "suspected_mislabels": list(self.suspected_mislabels),
            "feature_dim": CHECK_LID_HEAD_DIM,
            "win_wh": list(self.win_wh),
            "ood_resid_thresh": round(float(self.ood_resid_thresh), 4),
        }

    def _rebuild_aligned_cup_features_from_maps(self) -> None:
        """세션 내 원본 Stage-0 맵이 있으면 빈 구역 차분 + 하단(컵 몸통) 정렬로 컵 창을 재추정해 특징을 생성한다."""
        if len(self.raw_maps.get("empty", [])) > 0:
            self.empty_map_med = np.median(np.stack(self.raw_maps["empty"], axis=0), axis=0).astype(np.float32)

        cup_map_classes = [c for c in CUP_CLASSES if len(self.raw_maps.get(c, [])) > 0]
        if not cup_map_classes:
            return

        per_cls_boxes: Dict[str, List[Tuple[int, int, int, int]]] = {}
        all_ws: List[int] = []
        all_hs: List[int] = []
        for c in cup_map_classes:
            bxs = [_estimate_cup_box_from_diff(m, self.empty_map_med) for m in self.raw_maps[c]]
            per_cls_boxes[c] = bxs
            all_ws.extend(b[2] for b in bxs)
            all_hs.extend(b[3] for b in bxs)

        bw = int(np.clip(round(float(np.median(all_ws))), 18, 56))
        bh = int(np.clip(round(float(np.percentile(all_hs, 75))), 20, 60))
        self.win_wh = (bw, bh)

        for c in cup_map_classes:
            man_list: List[np.ndarray] = []
            head_list: List[np.ndarray] = []
            new_cache: List[Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]] = []
            rgbs_c = self.raw_rgbs.get(c, [])
            prev_cache = self._aligned_cache.get(c, [])
            for idx_m, (m, (bu0, bv0, bw_i, bh_i)) in enumerate(zip(self.raw_maps[c], per_cls_boxes[c])):
                cx = bu0 + 0.5 * bw_i
                v_bot = bv0 + bh_i
                u0 = max(0, min(64 - bw, int(round(cx - 0.5 * bw))))
                v0 = max(0, min(64 - bh, int(round(v_bot - bh))))
                key_box = (u0, v0, bw, bh)
                if idx_m < len(prev_cache) and prev_cache[idx_m][0] == key_box:
                    mg, hg = prev_cache[idx_m][1], prev_cache[idx_m][2]
                else:
                    rf = rgbs_c[idx_m] if idx_m < len(rgbs_c) else np.zeros((128, 128, 3), dtype=np.uint8)
                    mg, hg = self._crop_augmented_pair(m, rf, u0, v0, bw, bh)
                man_list.append(mg)
                head_list.append(hg)
                new_cache.append((key_box, mg, hg))
            self.raw_man_samples[c] = man_list
            self.raw_head_samples[c] = head_list
            self._aligned_cache[c] = new_cache

    def _fit_where_subspace(self, man_groups: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        Xm = np.concatenate(man_groups, axis=0).astype(np.float32)
        mu = Xm.mean(axis=0).astype(np.float32)
        _, s, vt = np.linalg.svd(Xm - mu, full_matrices=False)
        k = min(self.k_sub, len(s))
        Uk = vt[:k].T.astype(np.float32)
        return mu, Uk

    @staticmethod
    def _calibrate_ood_thresh(cup_resids: Sequence[float], emp_resids: Sequence[float]) -> float:
        """오라벨 1장에 무너지지 않는 강건 분위수(p90 컵 / p20 빈 구역)로 OOD 임계값을 자동 보정한다.

        - 실제 컵이 미세 이동·조명 변화·팔 진입 후 각도 변동으로 `컵 안 보임(no_cup)` 오정지되지 않도록
          학습/LOO 컵 잔차 상위 90%(r_cup_hi) 대비 충분한 안전 하한선(`min_safe_cup`)을 보장한다.
        - 빈 구역 샘플에 팔·배경이 섞여 잔차가 컵과 겹칠 때는 임계값을 0.16대로 깎아내리지 않고
          안전 하한선을 유지한다.
        """
        r_cup_hi = float(np.percentile(cup_resids, 90)) if cup_resids else 0.12
        min_safe_cup = float(np.clip(max(0.22, r_cup_hi + 0.08), 0.22, 0.42))
        if emp_resids:
            r_emp_lo = float(np.percentile(emp_resids, 20))
            if r_emp_lo > min_safe_cup + 0.03:
                tau = 0.35 * r_cup_hi + 0.65 * r_emp_lo
                return float(np.clip(tau, min_safe_cup, 0.55))
            # 빈 구역과 컵의 1단계 PCA 잔차가 충분히 분리되지 않을 때는 과도한 저하(0.16 등)를 막는다.
            return float(np.clip(max(0.25, r_cup_hi + 0.09), 0.25, 0.45))
        return float(np.clip(max(0.20, r_cup_hi + 0.06), 0.20, 0.40))

    @staticmethod
    def _calibrate_open_safety_margin(
        closed_oof_diffs: Sequence[float],
        base_margin: float = 0.06,
        alpha: float = 0.05,
        max_margin: float = 0.165,
    ) -> float:
        """비대칭 비용 OOF 분위수(Conformal-inspired) 자동 보정: `closed` 비적합도 `s = P(open) - P(closed)`에서 안전 마진을 산출한다.

        - 닫힌 컵을 열림으로 오탐(False Open)하면 뚜껑이 닫힌 채 붓는 치명적 실패가 발생한다.
        - 수동 임계값 하드코딩 대신, OOF 분위수 인덱스 `k = ceil((1 - alpha) * (n + 1))`
          (명백한 오라벨 `s >= 0.50` 제외)으로 경험적 False-Open 경계를 추정하고
          `[base_margin, max_margin]` 범위로 보정한다 (`max_margin=0.165`로 과도한 `open` 리콜 저하·3회 재시도 정지를 방지).
        - 클래스 분리가 깨끗한 데이터셋에서는 `base_margin`(0.06)을 그대로 유지한다.
        """
        clean = sorted(float(d) for d in closed_oof_diffs if float(d) < 0.50)
        n = len(clean)
        if n < 4:
            return float(base_margin)
        k = min(n, max(1, int(np.ceil((1.0 - float(alpha)) * (n + 1)))))
        q_conf = clean[k - 1]
        return float(np.clip(max(float(base_margin), q_conf), float(base_margin), float(max_margin)))

    def _refit(self) -> None:
        t0 = time.perf_counter()
        self._rebuild_aligned_cup_features_from_maps()

        self.active_classes = [c for c in CANONICAL_CLASSES if self._class_count(c) > 0]
        self.cup_classes = [c for c in CUP_CLASSES if len(self.raw_man_samples.get(c, [])) > 0]
        self.suspected_mislabels = []
        self.class_centroids = {}
        for c in self.active_classes:
            bases = self.full_bases.get(c, [])
            if bases:
                self.class_centroids[c] = l2_normalize(np.stack(bases, axis=0).mean(axis=0))

        if not self.cup_classes:
            self.mu_man = None
            self.Uk = None
            self.krr_X = None
            self.krr_alpha = None
            self.krr_b = None
            self.mean_vec = None
            self.W = None
            self.b = None
            self.cv_acc = None
            self.fit_ms = (time.perf_counter() - t0) * 1000.0
            return

        # 1단계: Where + OOD 단일 컵 매니폴드 적합
        all_cup_man = [grp for c in self.cup_classes for grp in self.raw_man_samples[c]]
        self.mu_man, self.Uk = self._fit_where_subspace(all_cup_man)

        bw, bh = self.win_wh
        cup_resids: List[float] = []
        for c in self.cup_classes:
            if len(self.raw_maps.get(c, [])) > 0:
                for m in self.raw_maps[c]:
                    r_v, _, _ = self._scan_where(m, bw, bh, self.mu_man, self.Uk)
                    cup_resids.append(r_v)
            else:
                for grp in self.raw_man_samples[c]:
                    d = grp[0] - self.mu_man
                    cup_resids.append(float(np.linalg.norm(d - (d @ self.Uk) @ self.Uk.T)))
        # 인샘플(in-sample) 잔차 과소추정을 막기 위해 샘플이 4장 이상이면 out-of-fold 컵 잔차를 반영한다.
        # 표본이 많을 때(>10장)는 5-fold SVD로 제한해 재적합 지연(1.1초 -> ~90ms)을 12배 단축한다.
        n_man = len(all_cup_man)
        if n_man >= 4:
            oof_resids: List[float] = []
            man_folds = [[i] for i in range(n_man)] if n_man <= 10 else [list(range(f, n_man, 5)) for f in range(5)]
            for val_idxs in man_folds:
                val_set = set(val_idxs)
                tr_g = [g for j_g, g in enumerate(all_cup_man) if j_g not in val_set]
                if not tr_g:
                    continue
                mu_l, Uk_l = self._fit_where_subspace(tr_g)
                for idx_g in val_idxs:
                    d_l = all_cup_man[idx_g][0] - mu_l
                    oof_resids.append(float(np.linalg.norm(d_l - (d_l @ Uk_l) @ Uk_l.T)))
            if oof_resids:
                cup_resids = oof_resids
        self.cup_resid_med = float(np.median(cup_resids)) if cup_resids else 0.05

        if len(self.raw_maps.get("empty", [])) > 0:
            self.empty_min_resids = [
                self._scan_where(m, bw, bh, self.mu_man, self.Uk)[0] for m in self.raw_maps["empty"]
            ]
        self.ood_resid_thresh = self._calibrate_ood_thresh(cup_resids, self.empty_min_resids)

        if len(self.cup_classes) < 2:
            self.krr_X = None
            self.krr_alpha = None
            self.krr_b = None
            self.mean_vec = None
            self.W = None
            self.b = None
            self.cv_acc = None
            self.fit_ms = (time.perf_counter() - t0) * 1000.0
            return

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        cup_groups: List[Tuple[int, int, np.ndarray, np.ndarray, Optional[np.ndarray]]] = []
        for ci, c in enumerate(self.cup_classes):
            maps_c = self.raw_maps.get(c, [])
            for local_idx, (mgrp, hgrp) in enumerate(zip(self.raw_man_samples[c], self.raw_head_samples[c])):
                xs.append(hgrp)
                ys.append(np.full(hgrp.shape[0], ci, dtype=np.int32))
                raw_m = maps_c[local_idx] if local_idx < len(maps_c) else None
                cup_groups.append((ci, local_idx, mgrp, hgrp, raw_m))

        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        self.cv_acc, outliers, closed_oof_diffs = self._compute_logo_cv(cup_groups)
        self.suspected_mislabels = outliers
        self.open_safety_margin = self._calibrate_open_safety_margin(
            closed_oof_diffs,
            base_margin=self._base_open_safety_margin,
        )

        # 1-step 강건 방어:
        # (a) Stage-1 매니폴드 오염 차단: 클래스당 4장 이상일 때 빈 구역으로 판명된 오라벨(`predicted == "empty"`)은
        #     Where 부분공간(Uk)과 OOD 임계값에서 제외해 빈 구역이 컵 매니폴드에 편입되지 않게 막는다.
        cls_counts = {ci: len(self.raw_head_samples[c]) for ci, c in enumerate(self.cup_classes)}
        empty_bad_keys = {
            (o["class_name"], int(o["sample_index"]))
            for o in outliers
            if o.get("predicted") == "empty" and float(o["pred_prob"]) >= 0.75
        }
        if empty_bad_keys:
            clean_man = [
                mgrp
                for ci, local_idx, mgrp, _, _ in cup_groups
                if not (cls_counts[ci] >= 4 and (self.cup_classes[ci], local_idx) in empty_bad_keys)
            ]
            if clean_man:
                self.mu_man, self.Uk = self._fit_where_subspace(clean_man)
                clean_cup_r = [
                    float(np.linalg.norm((mgrp[0] - self.mu_man) - ((mgrp[0] - self.mu_man) @ self.Uk) @ self.Uk.T))
                    for mgrp in clean_man
                ]
                if len(self.raw_maps.get("empty", [])) > 0:
                    self.empty_min_resids = [
                        self._scan_where(m, bw, bh, self.mu_man, self.Uk)[0] for m in self.raw_maps["empty"]
                    ]
                self.ood_resid_thresh = self._calibrate_ood_thresh(clean_cup_r, self.empty_min_resids)

        # (b) Stage-2 Ridge 강건 가중치 감쇠: 오라벨 1장이 경계를 망가뜨리지 않도록 가중치를 0.20으로 낮춘다.
        bad_keys = {
            (o["class_name"], int(o["sample_index"]))
            for o in outliers
            if float(o["pred_prob"]) >= 0.80 or o.get("predicted") == "empty"
        }
        if bad_keys:
            sw_parts = []
            for ci, local_idx, _, hgrp, _ in cup_groups:
                c_name = self.cup_classes[ci]
                w_val = 0.20 if (cls_counts[ci] >= 4 and (c_name, local_idx) in bad_keys) else 1.0
                sw_parts.append(np.full(hgrp.shape[0], w_val, dtype=np.float64))
            sample_w = np.concatenate(sw_parts, axis=0)
        else:
            sample_w = None

        self.krr_X, self.krr_alpha, self.krr_b, self.krr_gamma = _solve_balanced_krr(
            X,
            y,
            k=len(self.cup_classes),
            reg=self.krr_reg,
            gamma_scale=self.krr_gamma_scale,
            sample_weights=sample_w,
        )
        self.mean_vec = None
        self.W = self.krr_alpha
        self.b = self.krr_b
        self.fit_ms = (time.perf_counter() - t0) * 1000.0

    def _compute_logo_cv(
        self,
        cup_groups: List[Tuple[int, int, np.ndarray, np.ndarray, Optional[np.ndarray]]],
    ) -> Tuple[Optional[float], List[dict], List[float]]:
        """누수 없는 End-to-End LOGO 교차검증 (Stage-1 Where+OOD와 Stage-2 What을 모두 fold 내부에서 적합)."""
        num_cup = len(self.cup_classes)
        counts = [0] * num_cup
        for ci, _, _, _, _ in cup_groups:
            counts[ci] += 1
        if any(cnt < 2 for cnt in counts):
            return None, [], []

        closed_ci = self.cup_classes.index("closed") if "closed" in self.cup_classes else -1
        open_ci = self.cup_classes.index("open") if "open" in self.cup_classes else -1
        closed_oof_diffs: List[float] = []

        bw, bh = self.win_wh
        total = len(cup_groups)
        folds = [[i] for i in range(total)] if total <= 10 else [list(range(f, total, 5)) for f in range(5)]

        correct = 0
        evaluated = 0
        outliers: List[dict] = []
        for val_indices in folds:
            val_set = set(val_indices)
            tr_man = []
            tr_x = []
            tr_y = []
            present = set()
            for i, (ci, _, mgrp, hgrp, _) in enumerate(cup_groups):
                if i not in val_set:
                    tr_man.append(mgrp)
                    tr_x.append(hgrp)
                    tr_y.append(np.full(hgrp.shape[0], ci, dtype=np.int32))
                    present.add(ci)
            if len(present) < num_cup:
                continue

            # Fold 내부에서만 Stage-1 부분공간(Uk_f) + OOD 임계(ood_f) + Stage-2 Ridge(W_f) 적합
            mu_m_f, Uk_f = self._fit_where_subspace(tr_man)
            tr_cup_resids = [
                float(np.linalg.norm((mgrp[0] - mu_m_f) - ((mgrp[0] - mu_m_f) @ Uk_f) @ Uk_f.T))
                for mgrp in tr_man
            ]
            ood_f = self._calibrate_ood_thresh(tr_cup_resids, self.empty_min_resids)
            X_sup_f, alpha_f, b_f, gamma_f = _solve_balanced_krr(
                np.concatenate(tr_x, axis=0),
                np.concatenate(tr_y, axis=0),
                k=num_cup,
                reg=self.krr_reg,
                gamma_scale=self.krr_gamma_scale,
            )

            for vi in val_indices:
                ci, local_idx, mgrp, hgrp, raw_m = cup_groups[vi]
                if raw_m is not None:
                    r_val, _, _ = self._scan_where(raw_m, bw, bh, mu_m_f, Uk_f)
                else:
                    dv = mgrp[0] - mu_m_f
                    r_val = float(np.linalg.norm(dv - (dv @ Uk_f) @ Uk_f.T))

                # Stage-1 OOD 탈락(컵을 빈 구역으로 오인)도 정직하게 오분류 및 오라벨 의심으로 기록
                if r_val >= ood_f:
                    excess = (r_val - ood_f) / max(ood_f, 0.10)
                    p_emp = float(np.clip(0.70 + 0.28 * np.tanh(1.5 * excess), 0.70, 0.98))
                    if p_emp >= 0.75:
                        outliers.append(
                            {
                                "class_name": self.cup_classes[ci],
                                "sample_index": int(local_idx),
                                "predicted": "empty",
                                "pred_prob": round(p_emp, 3),
                            }
                        )
                    evaluated += 1
                    continue

                logits = _predict_balanced_krr(hgrp[0], X_sup_f, alpha_f, b_f, gamma_f)
                probs = _softmax(logits, temp=self.temperature)
                if ci == closed_ci and closed_ci >= 0 and open_ci >= 0:
                    closed_oof_diffs.append(float(probs[open_ci] - probs[closed_ci]))
                pred_ci = int(np.argmax(probs))
                if pred_ci == ci:
                    correct += 1
                elif float(probs[pred_ci]) >= 0.75:
                    outliers.append(
                        {
                            "class_name": self.cup_classes[ci],
                            "sample_index": int(local_idx),
                            "predicted": self.cup_classes[pred_ci],
                            "pred_prob": round(float(probs[pred_ci]), 3),
                        }
                    )
                evaluated += 1

        # 빈 구역(empty)도 자기 자신을 제외한 out-of-fold 임계값으로 정직하게 검증
        n_emp = len(self.empty_min_resids)
        if n_emp >= 2:
            full_cup_r = [
                float(np.linalg.norm((mgrp[0] - self.mu_man) - ((mgrp[0] - self.mu_man) @ self.Uk) @ self.Uk.T))
                for _, _, mgrp, _, _ in cup_groups
            ]
            for ej, e_r in enumerate(self.empty_min_resids):
                other_emp = [r for k, r in enumerate(self.empty_min_resids) if k != ej]
                ood_emp_f = self._calibrate_ood_thresh(full_cup_r, other_emp)
                if e_r >= ood_emp_f:
                    correct += 1
                evaluated += 1
        elif n_emp == 1:
            if self.empty_min_resids[0] >= self.ood_resid_thresh:
                correct += 1
            evaluated += 1

        if evaluated == 0:
            return None, [], closed_oof_diffs
        return round(float(correct) / float(evaluated), 4), outliers, closed_oof_diffs

    def predict(self, rgb: np.ndarray) -> CheckLidPrediction:
        """보조 구역 RGB 프레임 1장을 Where+OOD → 정렬 What Ridge 2단계로 판별한다."""
        t0 = time.perf_counter()
        if not self.is_ready:
            return CheckLidPrediction(
                status="UNKNOWN",
                is_cup=False,
                has_lid=None,
                lid_removed=False,
                confidence=0.0,
                margin=0.0,
                probs={},
                trained_head=False,
                ambiguous_lid=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        e_map = self._extract_stage0(rgb)

        if self.mu_man is None or self.Uk is None or not self.cup_classes:
            q_full = pool_vbands(e_map, CHECK_LID_N_BANDS)
            only_cls = self.active_classes[0]
            sim = float(np.clip(q_full @ self.class_centroids[only_cls], 0.0, 1.0))
            st_name, is_cup, has_lid = CLASS_TO_STATUS[only_cls] if sim >= 0.85 else ("OTHER_TRASH", False, None)
            return CheckLidPrediction(
                status=st_name,
                is_cup=is_cup,
                has_lid=has_lid,
                lid_removed=bool(is_cup and has_lid is False),
                confidence=round(sim, 4),
                margin=round(sim, 4),
                probs={only_cls: round(sim, 4)},
                trained_head=False,
                ambiguous_lid=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # 1단계: Where + OOD — O(1) 슬라이딩으로 구역 내 어디에 있든 컵 위치를 먼저 찾는다
        bw, bh = self.win_wh
        best_resid, (u0, v0, _, _), _ = self._scan_where(e_map, bw, bh, self.mu_man, self.Uk)

        # 빈 구역이 등록돼 있고 잔차가 OOD 임계를 넘었더라도(재시도 뒤 컵 틀어짐·처짐·반쯤 들린 뚜껑 등),
        # 전역 망막 유사도가 빈 구역보다 컵에 명확히 가까우면 거짓 `컵 안 보임(no_cup)` 프로세스 즉사를 구제한다.
        # 실측 뱅크 기준 컵(min +0.021) vs 빈 구역(max -0.034)이 완전 분리되므로 ood+0.25까지 안전하게 구제 가능.
        is_ood_empty = best_resid >= self.ood_resid_thresh
        if (
            is_ood_empty
            and best_resid < self.ood_resid_thresh + 0.25
            and len(self.full_bases.get("empty", [])) > 0
        ):
            cup_bases = [b for c in self.cup_classes for b in self.full_bases.get(c, [])]
            if cup_bases:
                q_full = pool_vbands(e_map, CHECK_LID_N_BANDS)
                sim_emp = float((np.stack(self.full_bases["empty"], axis=0) @ q_full).max())
                sim_cup = float((np.stack(cup_bases, axis=0) @ q_full).max())
                req_gap = 0.015 if best_resid < self.ood_resid_thresh + 0.06 else 0.020
                if sim_cup >= sim_emp + req_gap:
                    is_ood_empty = False

        if is_ood_empty:
            excess = (best_resid - self.ood_resid_thresh) / max(self.ood_resid_thresh, 0.10)
            p_empty = float(np.clip(0.70 + 0.28 * np.tanh(1.5 * excess), 0.70, 0.98))
            rem = max(0.0, 1.0 - p_empty)
            probs_empty: Dict[str, float] = {"empty": round(p_empty, 4)}
            for c in self.cup_classes:
                probs_empty[c] = round(rem / float(len(self.cup_classes)), 4)
            return CheckLidPrediction(
                status="OTHER_TRASH",
                is_cup=False,
                has_lid=None,
                lid_removed=False,
                confidence=round(p_empty, 4),
                margin=round(p_empty - rem, 4),
                probs=probs_empty,
                trained_head=self.is_trained,
                ambiguous_lid=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cup_bbox64=None,
                where_resid=round(best_resid, 4),
            )

        if len(self.cup_classes) == 1 or self.krr_X is None or self.krr_alpha is None or self.krr_b is None:
            only_cup = self.cup_classes[0]
            conf_c = float(np.clip(1.0 - best_resid, 0.55, 0.99))
            st_name, is_cup, has_lid = CLASS_TO_STATUS[only_cup]
            probs_one = {only_cup: round(conf_c, 4), "empty": round(1.0 - conf_c, 4)}
            return CheckLidPrediction(
                status=st_name,
                is_cup=is_cup,
                has_lid=has_lid,
                lid_removed=bool(is_cup and has_lid is False),
                confidence=round(conf_c, 4),
                margin=round(max(0.0, 2.0 * conf_c - 1.0), 4),
                probs=probs_one,
                trained_head=self.is_trained,
                ambiguous_lid=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                cup_bbox64=(u0, v0, u0 + bw, v0 + bh),
                where_resid=round(best_resid, 4),
            )

        # 2단계: What — 찾아낸 정렬 컵 창 (u0, v0, bw, bh)을 원본 고해상도 RGB에서 직접 크롭해 Foveal Zoom(192->96) + 13영역 + 24x24 Gram RBF+Cos² KRR
        e20_hi, tonic_hi, detail_hi = self._extract_foveal_what_maps(rgb, u0, v0, bw, bh)
        q_head = _pool_foveal_gram(e20_hi, tonic_hi, detail_hi)
        logits = _predict_balanced_krr(q_head, self.krr_X, self.krr_alpha, self.krr_b, self.krr_gamma)
        p_cup_arr = _softmax(logits, temp=self.temperature)

        p_emp_small = float(np.clip(0.02 + 0.08 * (best_resid / max(self.ood_resid_thresh, 0.10)), 0.01, 0.12))
        scale = 1.0 - p_emp_small
        probs: Dict[str, float] = {"empty": round(p_emp_small, 4)}
        for i, c in enumerate(self.cup_classes):
            probs[c] = round(float(p_cup_arr[i] * scale), 4)

        order = np.argsort(p_cup_arr)[::-1]
        top1_cls = self.cup_classes[int(order[0])]
        p1 = float(probs[top1_cls])
        top2_cls = self.cup_classes[int(order[1])]
        p2 = float(probs[top2_cls])
        margin = max(0.0, p1 - p2)

        chosen_cls = top1_cls
        conf = float(p_cup_arr[int(order[0])])
        ambiguous_lid = False
        if top1_cls == "open" and ("closed" in self.cup_classes):
            open_ci = self.cup_classes.index("open")
            closed_ci = self.cup_classes.index("closed")
            raw_open_gap = float(p_cup_arr[open_ci] - p_cup_arr[closed_ci])
            if raw_open_gap < self.open_safety_margin:
                chosen_cls = "closed"
                ambiguous_lid = True
        if chosen_cls == "closed":
            # Stage-1이 컵 존재를 이미 확인한 상태의 보수적 '닫힘(재시도)' 판정이
            # cam_panel의 CHECK_LID_MIN_CONF(0.55) 컷에 잘려 unknown -> CAM 1 백업으로 이탈하지 않도록 하한 보장
            closed_ci = self.cup_classes.index("closed")
            conf = max(float(p_cup_arr[closed_ci]), 0.60)

        st_name, is_cup, has_lid = CLASS_TO_STATUS[chosen_cls]
        return CheckLidPrediction(
            status=st_name,
            is_cup=is_cup,
            has_lid=has_lid,
            lid_removed=bool(is_cup and has_lid is False),
            confidence=round(float(conf), 4),
            margin=round(float(margin), 4),
            probs=probs,
            trained_head=True,
            ambiguous_lid=ambiguous_lid,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            cup_bbox64=(u0, v0, u0 + bw, v0 + bh),
            where_resid=round(best_resid, 4),
        )

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "format": np.array([HEAD_FORMAT], dtype=str),
            "reg_lambda": np.array([self.reg_lambda], dtype=np.float32),
            "krr_reg": np.array([self.krr_reg], dtype=np.float32),
            "krr_gamma_scale": np.array([self.krr_gamma_scale], dtype=np.float32),
            "temperature": np.array([self.temperature], dtype=np.float32),
            "open_safety_margin": np.array([self.open_safety_margin], dtype=np.float32),
            "base_open_safety_margin": np.array([self._base_open_safety_margin], dtype=np.float32),
            "k_sub": np.array([self.k_sub], dtype=np.int32),
            "scan_stride": np.array([self.scan_stride], dtype=np.int32),
            "win_wh": np.array(self.win_wh, dtype=np.int32),
            "ood_resid_thresh": np.array([self.ood_resid_thresh], dtype=np.float32),
            "classes": np.array(self.active_classes, dtype=str),
            "cup_classes": np.array(self.cup_classes, dtype=str),
        }
        if self.empty_map_med is not None:
            payload["empty_map_med"] = self.empty_map_med.astype(np.float16)
        if self.empty_min_resids:
            payload["empty_min_resids"] = np.array(self.empty_min_resids, dtype=np.float32)
        for c in CANONICAL_CLASSES:
            bases = self.full_bases.get(c, [])
            if bases:
                payload[f"bases_{c}"] = np.stack(bases, axis=0).astype(np.float32)
        for c in CUP_CLASSES:
            mg = self.raw_man_samples.get(c, [])
            hg = self.raw_head_samples.get(c, [])
            if mg and hg:
                payload[f"samples_man_{c}"] = np.stack(mg, axis=0).astype(np.float16)
                payload[f"samples_head_{c}"] = np.stack(hg, axis=0).astype(np.float16)
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **payload)
        tmp.replace(p)
        return p

    def load(self, path: Path | str) -> bool:
        p = Path(path)
        if not p.exists():
            return False
        try:
            with np.load(p, allow_pickle=False) as data:
                fmt = str(data["format"][0]) if "format" in data.files else ""
                if fmt != HEAD_FORMAT:
                    return False
                if "reg_lambda" in data.files:
                    self.reg_lambda = float(data["reg_lambda"][0])
                if "krr_reg" in data.files:
                    self.krr_reg = float(data["krr_reg"][0])
                if "krr_gamma_scale" in data.files:
                    self.krr_gamma_scale = float(data["krr_gamma_scale"][0])
                if "temperature" in data.files:
                    self.temperature = float(data["temperature"][0])
                if "base_open_safety_margin" in data.files:
                    self._base_open_safety_margin = float(data["base_open_safety_margin"][0])
                if "open_safety_margin" in data.files:
                    self.open_safety_margin = float(data["open_safety_margin"][0])
                if "k_sub" in data.files:
                    self.k_sub = int(data["k_sub"][0])
                if "scan_stride" in data.files:
                    self.scan_stride = int(data["scan_stride"][0])
                if "win_wh" in data.files:
                    wh = data["win_wh"]
                    self.win_wh = (int(wh[0]), int(wh[1]))
                saved_ood = float(data["ood_resid_thresh"][0]) if "ood_resid_thresh" in data.files else None

                self.raw_maps = {}
                self.raw_rgbs = {}
                self._aligned_cache = {}
                self.raw_man_samples = {}
                self.raw_head_samples = {}
                self.full_bases = {}
                self.empty_map_med = data["empty_map_med"].astype(np.float32) if "empty_map_med" in data.files else None
                self.empty_min_resids = (
                    [float(x) for x in data["empty_min_resids"]] if "empty_min_resids" in data.files else []
                )

                for c in CANONICAL_CLASSES:
                    bk = f"bases_{c}"
                    if bk in data.files:
                        arr = np.asarray(data[bk], dtype=np.float32)
                        if arr.ndim == 2 and arr.shape[0] > 0:
                            self.full_bases[c] = [arr[i] for i in range(arr.shape[0])]
                for c in CUP_CLASSES:
                    mk = f"samples_man_{c}"
                    hk = f"samples_head_{c}"
                    if mk in data.files and hk in data.files:
                        ma = np.asarray(data[mk], dtype=np.float32)
                        ha = np.asarray(data[hk], dtype=np.float32)
                        if (
                            ma.ndim == 3
                            and ha.ndim == 3
                            and ma.shape[0] == ha.shape[0]
                            and ma.shape[0] > 0
                            and ma.shape[2] == CHECK_LID_MAN_DIM
                            and ha.shape[2] == CHECK_LID_HEAD_DIM
                        ):
                            self.raw_man_samples[c] = [
                                np.stack([l2_normalize(v) for v in ma[i]], axis=0) for i in range(ma.shape[0])
                            ]
                            self.raw_head_samples[c] = [
                                np.stack([l2_normalize(v) for v in ha[i]], axis=0) for i in range(ha.shape[0])
                            ]
        except (ValueError, OSError, KeyError):
            # 구버전(object dtype pickle 포함) 또는 손상 파일은 안전하게 거부하고 재학습 유도
            return False

        self._refit()
        if saved_ood is not None:
            # 구버전 뱅크에 0.16 등 비정상적으로 낮은 OOD 임계값이 박혀 있어도
            # 재보정된 안전 하한선 아래로 떨어지지 않도록 보호한다.
            self.ood_resid_thresh = max(float(saved_ood), float(self.ood_resid_thresh))
        return self.is_ready
