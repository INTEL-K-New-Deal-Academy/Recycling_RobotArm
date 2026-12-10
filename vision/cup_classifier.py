"""컵 종류·이물질 판별기 — Stage 0 고정 망막 필터 + 배경 비교 + 1-shot 슬롯 등록.

담당: D (승준, @5Color). 설계 문서 7.11, 7.14절 (역전파·사전학습 없는 실시간 구조).

핵심 원리
  1. 빈 벨트 화면을 배경으로 기억한다 (`reset_background`).
  2. `RetinaStage0` 고정 필터(39.3 KB ONNX 또는 순수 NumPy/OpenCV 동일 수식)로
     전경과 배경의 20채널 시각 응답(DoG·Gabor·색대립·투명 에지)과 4그룹 변화량을 뽑는다.
  3. 검출된 물체 상자(bbox)에서:
     - 크기 포락선(면적·폭): 지름이 큰 팝콘통 등 비규격 물체를 즉시 `OTHER_TRASH`로 거른다.
     - 컵 아랫벽(뚜껑 아래 몸통 구간)의 배경 투과 상관(`cos(E_fg, E_bg)`)과 내부 에지 밀도:
       불투명 종이컵(`cgv_red`, `white_paper`, `kraft`)과 배경·빨대가 비치는 투명컵(`clear_pet`)을 구분한다.
     - 상단 돌출 비율(세로/가로 비, 상단 폭 비율): 뚜껑·빨대 유무(`has_lid`)를 구분한다.
  4. 몇 장의 예시만으로 슬롯을 등록(`enroll_class`, No-Encroachment 키 정제 + `<=96` 대표 벡터)하고,
     별도 `.npz` 파일(`vision/weights/dtra_stage0_cup_bank.npz` 등)로 저장·복원한다.
     기존 `vision/weights/dtra_bank.npz`는 절대 건드리지 않는다.
  5. 선택 스위치(`enable_resnet_fallback=True`)를 켜면 마진이 아주 낮을 때만 ONNX 보조 라우터에 위임한다.

런타임 의존성: NumPy + OpenCV (+ 선택 ONNX Runtime). PyTorch(`torch`)를 전혀 임포트하지 않는다.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from vision.cup_detector import shadow_free_diff
from vision.cup_manifold import ManifoldRidgeEngine

log = logging.getLogger("vision.cup_classifier")

_FEATURE_VERSION = 3
_FEATURE_DIM = 308  # 240(4x3 masked centered Stage0) + 20(ch profile) + 12(silhouette) + 12(opacity/lid) + 24(top)
_DEFAULT_STAGE0_ONNX = Path(__file__).resolve().parent / "models" / "dtra_bvc_stage0_opset17.onnx"
_STAGE0_GROUPS: Dict[str, Tuple[int, int]] = {
    "dog": (0, 4),
    "gabor": (4, 12),
    "color": (12, 16),
    "transparent": (16, 20),
}
_DEFAULT_GROUP_SIGMAS: Tuple[float, float, float, float] = (0.165, 1.56, 0.028, 0.067)


@dataclass
class CupClassification:
    """메인 제어기 및 DTRA 파이프라인과 호환되는 컵 종류 판별 결과."""

    status: str  # 등록 클래스명(예: paper_cup_with_lid, clear_pet_no_lid) 또는 OTHER_TRASH / EMPTY
    cup_type: str  # "paper_cup" | "clear_pet" | "OTHER_TRASH" | "EMPTY"
    is_cup: bool
    is_transparent: bool
    has_lid: Optional[bool]
    confidence: float
    u_geom: float
    margin: float
    center_xy: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    latency_ms: float
    backend: str
    used_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CupClassifierConfig:
    input_size: int = 128
    min_fg_area_s0: int = 12  # 64x64 격자 기준 최소 전경 픽셀 수 (~48 px @ 128x128)
    fg_rel_thresh: float = 0.24
    fg_abs_thresh: float = 0.075
    bg_noise_k: float = 2.8  # 빈 화면 픽셀별 표준편차 대비 전경 판정 배수 (벨트 진동 흡수 + 투명컵 보존 균형)
    area_envelope_scale: float = 1.45  # 등록된 컵 최대 면적 대비 허용 배율 (팝콘통 등 대형 이물질 차단)
    width_envelope_scale: float = 1.32  # 등록된 컵 최대 가로폭 대비 허용 배율
    slot_min_area_ratio: float = 0.58  # 슬롯별 최소 면적 대비 하한 (작은 캔·소형컵이 큰 영화관 컵 슬롯 통과 차단)
    slot_min_width_ratio: float = 0.72  # 슬롯별 최소 가로폭 하한
    slot_min_height_ratio: float = 0.76  # 슬롯별 최소 세로높이 하한 (키 작은 캔 등 절대 크기 차단)
    slot_max_height_ratio: float = 1.28  # 슬롯별 최대 세로높이 상한
    empty_area_ratio: float = 0.05  # 등록된 컵 최소 면적 대비 이 비율 미만 초소형 잡음(점 노이즈·진동)만 EMPTY, 소형 이물질(고무줄·스푼·비닐)은 OTHER_TRASH 보존
    u_geom_threshold: float = 0.30  # 대표 벡터 코사인 거리(1 - sim) OOD 상한 임계값
    u_geom_min_threshold: float = 0.15  # 한 각도 연사 시 과민 OOD 방지용 하한 임계값
    shape_u_threshold: float = 0.30  # 이중 서브스페이스(실루엣+불투명도·뚜껑 24D) ART 경계도 OOD 상한
    gloss_ood_delta: float = 0.12  # 무광 종이컵 대비 금속 광택(V4 Specular) 허용 여유
    gloss_ood_scale: float = 1.85  # 무광 종이컵 최대 광택 대비 배율 상한 (금속 캔 차단)
    self_sim_ood_scale: float = 2.0  # (1 - self_sim) * scale + margin 으로 클래스별 OOD 임계 산출
    self_sim_ood_margin: float = 0.10
    negative_slot_margin: float = 0.02  # 음성 슬롯(is_cup=False)이 유효 컵 슬롯을 이기려면 필요한 최소 점수 차
    enroll_hflip_aug: bool = True  # 등록 시 배경 정렬을 유지한 채 물체 특징만 좌우 반전 프로토타입 자동 추가
    color_weight: float = 0.95  # Stage 0 색상 채널(12:16) 가중치 (빨간 컵·은색 캔·흰 뚜껑 색대립 강화)
    max_exemplars_per_class: int = 96
    max_negative_exemplars: int = 48  # 오답 정예 보초(Bounded Coreset) 상한: 96+장 포화·보로노이 침범 원천 방지
    neg_encroachment_ceiling: float = 0.90  # 오답 입장 심사(No-Encroachment Gate): 등록 컵과 이 이상 닮은 오염 샷은 저장 거부
    neg_dedup_cos: float = 0.96  # 오답 온라인 중복 억제 임계값 (동일 각도 연사 시 병합)
    self_mask_dilate_px: int = 2
    bg_alpha: float = 0.05
    fg_dilate_px: int = 3
    enable_bg_free_resonance: bool = True  # 배경 차분 없이 Stage 0 적분 영상 + 국소 테두리 링(Center-Surround)으로 컵 직접 공명 탐지
    detect_other_trash: bool = True  # False면 Option A(순수 컵 공명 전용, 암캠 권장), True면 Option B(하이브리드, 벨트캠 권장)
    bg_free_coarse_thresh: float = 0.56  # Coarse 260D 슬라이딩 공명 후보 채택 하한
    bg_free_u_threshold: float = 0.24  # Fine 272D/rect_260 배경 무관 ART 경계도 상한 (0.76 미만 저유사 오탐 차단)
    bg_free_sil_threshold: float = 0.38  # 배경 무관 국소 테두리 링 마스크 실루엣 ART 경계도 상한
    bg_free_color_threshold: float = 0.30  # 배경 무관 진짜 (20,4,3) 52D 색대립 OOD 상한 (미등록 투명컵 0.31·손+캔 0.32+ 차단, 흰 보드 컵 0.27 보존)
    bg_free_body_color_threshold: float = 0.38  # V4 부위 결속(Part-Binding): 컵 몸통(row 2..3)+전역 색프로파일 28D OOD 상한
    bg_free_top_color_threshold: float = 0.45  # V4 부위 결속(Part-Binding): 상단 입구/뚜껑(row 0..1) 24D 색대립 OOD 상한 (손+캔 융합 차단)
    bg_free_ring_contrast_min: float = 0.14  # 국소 테두리 링 대비 최소 전경 대비(빈 배경·대형 물체 부분 크롭 차단)
    enable_manifold_bg_free: bool = True  # 본질 단순화: 140D VB6+Global 단일 매니폴드 PCA 잔차 + 닫힌해 Ridge 엔진 사용
    manifold_ood_resid_thresh: float = 0.250  # 단일 컵 매니폴드 직교 PCA 잔차 OOD 상한 (0.25 미만 = 등록 컵)
    enable_resnet_fallback: bool = False
    fallback_margin_threshold: float = 0.025


def _l2_normalize_np(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32, copy=False)


def _extract_color_opponent_parts(
    mat260: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stage 0 260D 특징에서 올바른 (20, 4, 3) 색대립(12:16) 전체 52D + 상단(row 0..1) 24D + 하단 몸통(row 2..3) 24D를 추출한다."""
    a = np.atleast_2d(np.asarray(mat260, dtype=np.float32))
    g = a[:, :240].reshape(a.shape[0], 20, 4, 3)[:, 12:16, :, :]  # (N, 4, 4, 3)
    prof = a[:, 240:260][:, 12:16]  # (N, 4)
    # V4 색대립 대비 선명화(|x|^1.35): 선명한 빨강(R-G+)과 살색·베이지·주황(Y-B+ 혼합) 차이를 극대화
    gs = np.sign(g) * (np.abs(g) ** 1.35)
    ps = np.sign(prof) * (np.abs(prof) ** 1.35)
    full_raw = np.concatenate([gs.reshape(a.shape[0], -1), ps * 2.0], axis=1)  # (N, 52)
    top_raw = gs[:, :, 0:2, :].reshape(a.shape[0], -1)  # (N, 24) 입구/뚜껑 상단 (로고 회전 무관, 손+캔 합체 차단)
    body_raw = np.concatenate([gs[:, :, 2:4, :].reshape(a.shape[0], -1), ps * 2.0], axis=1)  # (N, 28) 몸통+전역 색프로파일
    full_norm = np.linalg.norm(full_raw, axis=1)
    top_norm = np.linalg.norm(top_raw, axis=1)
    body_norm = np.linalg.norm(body_raw, axis=1)
    return (
        _l2_normalize_np(full_raw, axis=-1),
        _l2_normalize_np(top_raw, axis=-1),
        _l2_normalize_np(body_raw, axis=-1),
        full_norm,
        top_norm,
        body_norm,
    )


def _condense_negative_coreset(
    old_vq: Optional[np.ndarray],
    old_rq: Optional[np.ndarray],
    new_vq: np.ndarray,
    new_rq: np.ndarray,
    max_cap: int = 48,
    dedup_cos: float = 0.96,
    merge_cos: float = 0.88,
) -> Tuple[np.ndarray, np.ndarray]:
    """오답(is_cup=False) 슬롯용 온라인 중복 억제 + 다양성 보존 Bounded Coreset 압축.

    - 1단계(중복 억제): 기존 프로토타입과 `cos >= dedup_cos`인 반복 클릭은 개수를 늘리지 않고 이동평균 병합.
    - 2단계(정예 보초 압축): `max_cap`(기본 48)을 초과하면 서로 가장 중복되는 최근접 쌍`(i, j)`을 찾아
      유사하면(`>= merge_cos`) 중점 병합하고, 다르면 오래된 중복(`i`)을 제거해 최대 다양성을 유지한다.
    """
    cap = max(1, int(max_cap))
    vq_list: List[np.ndarray] = [] if (old_vq is None or len(old_vq) == 0) else [v.astype(np.float32, copy=True) for v in old_vq]
    rq_list: List[np.ndarray] = [] if (old_rq is None or len(old_rq) == 0) else [r.astype(np.float32, copy=True) for r in old_rq]

    for v_in, r_in in zip(new_vq, new_rq):
        vn = _l2_normalize_np(v_in.astype(np.float32, copy=False))
        rn = _l2_normalize_np(r_in.astype(np.float32, copy=False))
        if vq_list:
            mat = np.stack(vq_list, axis=0)
            sims = mat @ vn
            best_j = int(np.argmax(sims))
            if float(sims[best_j]) >= dedup_cos:
                vq_list[best_j] = _l2_normalize_np(0.75 * vq_list[best_j] + 0.25 * vn)
                rq_list[best_j] = _l2_normalize_np(0.75 * rq_list[best_j] + 0.25 * rn)
                continue
        vq_list.append(vn)
        rq_list.append(rn)

    vq_arr = np.stack(vq_list, axis=0)
    rq_arr = np.stack(rq_list, axis=0)

    while len(vq_arr) > cap:
        gram = vq_arr @ vq_arr.T
        np.fill_diagonal(gram, -2.0)
        flat_idx = int(np.argmax(gram))
        i, j = divmod(flat_idx, gram.shape[1])
        if i > j:
            i, j = j, i
        pair_sim = float(gram[i, j])
        if pair_sim >= merge_cos:
            vq_arr[i] = _l2_normalize_np(0.5 * (vq_arr[i] + vq_arr[j]))
            rq_arr[i] = _l2_normalize_np(0.5 * (rq_arr[i] + rq_arr[j]))
            keep_mask = np.ones(len(vq_arr), dtype=bool)
            keep_mask[j] = False
        else:
            # 서로 다른 물체끼리 가까울 때는 뭉개지 않고 오래된 쪽(i)을 정리해 최신 경계를 선명하게 유지
            keep_mask = np.ones(len(vq_arr), dtype=bool)
            keep_mask[i] = False
        vq_arr = vq_arr[keep_mask]
        rq_arr = rq_arr[keep_mask]

    return vq_arr.astype(np.float32, copy=False), rq_arr.astype(np.float32, copy=False)


def _estimate_bg_gain(rgb128: np.ndarray, bg128: np.ndarray) -> Optional[np.ndarray]:
    """배경 픽셀 비율 일관성(광범위 조명 변화 0.45x~2.0x 대응)으로 채널별 노출·밝기 게인(`cur / bg`)을 추정한다."""
    x = rgb128.astype(np.float32, copy=False)
    b = bg128.astype(np.float32, copy=False)
    # 1) 전역 비율 중앙값 추정 (조명이 40% 어두워지거나 60% 밝아져도 포착)
    ratios_all = (x + 8.0) / (b + 8.0)  # (H, W, 3)
    lum_ratio = ratios_all.mean(axis=-1)
    med_r = float(np.median(lum_ratio))
    # 전역 비율과 가까운 하위 35% 배경 후보 픽셀만 선택 (전경 물체 픽셀 자동 제외)
    dev = np.abs(lum_ratio - med_r) / max(med_r, 0.25)
    cut = float(np.percentile(dev, 35))
    mask = (dev <= max(cut, 0.06)) & (dev < 0.30)
    if int(mask.sum()) < max(64, int(0.15 * dev.size)):
        return None
    gain = np.clip(np.median(ratios_all[mask], axis=0), 0.45, 2.00).astype(np.float32)
    return gain


def _align_bg_illumination(rgb128: np.ndarray, bg128: np.ndarray) -> np.ndarray:
    """Estimate per-channel exposure/WB gain from lowest-change background pixels and align `bg128`."""
    b = bg128.astype(np.float32, copy=False)
    gain = _estimate_bg_gain(rgb128, b)
    if gain is None:
        return b
    return np.clip(b * gain[None, None, :], 0.0, 255.0)


def _align_input_to_bg(rgb128: np.ndarray, bg128: np.ndarray) -> np.ndarray:
    """Stage 0 입력 전에 현재 프레임의 노출·화이트밸런스를 기준 배경(`bg128`) 스케일로 정렬한다."""
    gain = _estimate_bg_gain(rgb128, bg128)
    if gain is None:
        return rgb128
    if float(np.max(np.abs(gain - 1.0))) < 0.015:
        return rgb128
    x = rgb128.astype(np.float32, copy=False)
    aligned = np.clip((x + 8.0) / gain[None, None, :] - 8.0, 0.0, 255.0)
    return aligned.astype(np.uint8)


def _compute_wall_gloss(
    rgb128: np.ndarray,
    obj_mask64: np.ndarray,
    u0: int,
    v0: int,
    u1: int,
    v1: int,
) -> float:
    """V4 표면 광택 통계(Motoyoshi et al., 2007): 정반사(고휘도·저채도) 비율 + 휘도 양의 왜도 점프."""
    h = max(1, v1 - v0 + 1)
    w = max(1, u1 - u0 + 1)
    u_mid = 0.5 * (u0 + u1)
    wall_h = max(3, round(0.50 * min(w, h)))
    wv0 = max(v0, int(np.clip(v1 - wall_h, 0, 62)))
    wv1 = int(np.clip(v1 - round(0.06 * min(w, h)), wv0 + 2, 64))
    wu0 = int(np.clip(round(u_mid - 0.34 * w), 0, 62))
    wu1 = int(np.clip(round(u_mid + 0.34 * w), wu0 + 2, 64))

    patch = rgb128[wv0 * 2 : wv1 * 2, wu0 * 2 : wu1 * 2]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    s_ch = hsv[..., 1].astype(np.float32)
    v_ch = hsv[..., 2].astype(np.float32)
    m64 = obj_mask64[wv0:wv1, wu0:wu1]
    if m64.size > 0 and m64.any():
        m128 = cv2.resize(m64.astype(np.uint8), (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        if int(m128.sum()) >= 16:
            s_vals = s_ch[m128]
            v_vals = v_ch[m128]
        else:
            s_vals = s_ch.reshape(-1)
            v_vals = v_ch.reshape(-1)
    else:
        s_vals = s_ch.reshape(-1)
        v_vals = v_ch.reshape(-1)
    if v_vals.size < 12:
        return 0.0
    # 유광 금속(빨간 캔 등)은 유채색 몸통 위에 국부적으로 고휘도·저채도 정반사 띠 + 큰 휘도 상단 점프가 나타난다.
    p50_v = float(np.percentile(v_vals, 50))
    p95_v = float(np.percentile(v_vals, 95))
    p75_s = float(np.percentile(s_vals, 75))
    # 몸통 자체가 밝은 흰 무광 종이컵(p75_s < 45 AND p50_v >= 165)이면 본래 흰색이므로 광택 페널티 제외.
    # 반면 어두운/은색 스테인리스 금속 텀블러(p75_s < 45 이지만 p50_v < 165 + 강한 세로 정반사 띠)는 정상 검출한다.
    if p75_s < 45.0 and p50_v >= 165.0:
        return 0.0
    spec_mask = (v_vals >= max(185.0, p50_v + 48.0)) & (s_vals <= 72.0)
    spec_frac = float(spec_mask.mean())
    skew_jump = max(0.0, (p95_v - p50_v) / 255.0 - 0.14)
    # 국부 수평 휘도 기울기(세로 정반사 줄무늬)
    gx = np.abs(np.diff(v_ch, axis=1))
    sharp_glint = float((gx > 28.0).mean()) if gx.size > 0 else 0.0
    return float(round(0.45 * spec_frac + 0.35 * skew_jump + 0.20 * sharp_glint, 4))


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    iw = max(0, x1 - x0)
    ih = max(0, y1 - y0)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(area_a + area_b - inter, 1.0)


def _bbox_containment(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """두 박스 중 작은 박스가 큰 박스 안에 얼마나 포함되는지(IoMin, 0~1)를 반환한다."""
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    iw = max(0, x1 - x0)
    ih = max(0, y1 - y0)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / max(min(area_a, area_b), 1.0)


def _adaptive_pool_chw(feat: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """Pure-NumPy adaptive average pool `(C, H, W) -> (C, gh, gw)`."""
    c, h, w = feat.shape
    out = np.empty((c, gh, gw), dtype=np.float32)
    for iy in range(gh):
        y0 = (iy * h) // gh
        y1 = max(y0 + 1, ((iy + 1) * h) // gh)
        for ix in range(gw):
            x0 = (ix * w) // gw
            x1 = max(x0 + 1, ((ix + 1) * w) // gw)
            out[:, iy, ix] = feat[:, y0:y1, x0:x1].mean(axis=(1, 2))
    return out


def _fill_row_spans(mask: np.ndarray) -> np.ndarray:
    """각 행의 최좌측~최우측 전경 사이 내부 구멍만 채운다 (빨대 좌우 배경은 False 유지, 투명컵 내부는 복원)."""
    filled = mask.copy()
    h = mask.shape[0]
    for y in range(h):
        cols = np.nonzero(mask[y])[0]
        if cols.size >= 2:
            filled[y, int(cols[0]) : int(cols[-1]) + 1] = True
    return filled


def _masked_adaptive_pool_chw(
    feat: np.ndarray, mask: np.ndarray, gh: int, gw: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """전경 마스크(`mask`) 내부 픽셀만 풀링해 빨대 좌우 복잡한 배경 오염을 차단한다.

    Returns `(grid_centered, fg_ch_mean, valid_cells)` where empty cells are exact `0.0`.
    """
    c, h, w = feat.shape
    mask_filled = _fill_row_spans(mask)
    fg_pixels = feat[:, mask_filled]
    if fg_pixels.size == 0:
        grid = _adaptive_pool_chw(feat, gh, gw)
        ch_m = grid.mean(axis=(1, 2))
        return (grid - ch_m[:, None, None]).astype(np.float32), ch_m.astype(np.float32), np.ones((gh, gw), dtype=bool)
    ch_m = fg_pixels.mean(axis=1).astype(np.float32)
    grid_c = np.zeros((c, gh, gw), dtype=np.float32)
    valid = np.zeros((gh, gw), dtype=bool)
    for iy in range(gh):
        y0 = (iy * h) // gh
        y1 = max(y0 + 1, ((iy + 1) * h) // gh)
        for ix in range(gw):
            x0 = (ix * w) // gw
            x1 = max(x0 + 1, ((ix + 1) * w) // gw)
            m_cell = mask_filled[y0:y1, x0:x1]
            if m_cell.any():
                cell_mean = feat[:, y0:y1, x0:x1][:, m_cell].mean(axis=1)
                grid_c[:, iy, ix] = cell_mean - ch_m
                valid[iy, ix] = True
    return grid_c, ch_m, valid


def _vertical_silhouette_profile(
    obj_mask: np.ndarray, v0: int, v1: int, u0: int, u1: int, n_bins: int = 8
) -> np.ndarray:
    """Signed 12-d vertical width & shape silhouette profile over object bbox."""
    h = max(1, v1 - v0 + 1)
    w = max(1, u1 - u0 + 1)
    patch = obj_mask[v0 : v1 + 1, u0 : u1 + 1]
    spans = np.zeros(n_bins, dtype=np.float32)
    for bi in range(n_bins):
        y0 = (bi * h) // n_bins
        y1 = max(y0 + 1, ((bi + 1) * h) // n_bins)
        sl = patch[y0:y1]
        cols = np.nonzero(sl.any(axis=0))[0]
        if cols.size > 0:
            spans[bi] = float(cols[-1] - cols[0] + 1) / float(w)
    fill_ratio = float(patch.sum()) / float(h * w)
    aspect_hw = min(float(h) / float(w), 2.4)
    top_span = float(spans[:2].mean())
    mid_span = float(spans[3:6].mean())
    bot_span = float(spans[6:].mean())
    return np.concatenate(
        [
            spans - 0.5,
            np.array(
                [
                    (aspect_hw - 1.2) * 0.6,
                    (fill_ratio - 0.65) * 1.4,
                    (top_span - mid_span) * 1.2,
                    (top_span - bot_span) * 0.8,
                ],
                dtype=np.float32,
            ),
        ],
        axis=0,
    )


def refine_key_no_encroachment_np(
    raw_key: np.ndarray,
    sample_queries: np.ndarray,
    existing_anchors: Sequence[np.ndarray],
    existing_self_sims: Sequence[float],
    existing_val_queries: Sequence[np.ndarray],
    margin: float = 0.02,
    max_iters: int = 25,
    step_size: float = 0.35,
    loo_queries: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """기존 슬롯의 자가 유사도 영역을 침범하지 않도록 새 슬롯 키를 순수 NumPy로 정제한다."""
    q = _l2_normalize_np(np.asarray(sample_queries, dtype=np.float32), axis=-1)
    anchor_mu = _l2_normalize_np(q.mean(axis=0))
    key = _l2_normalize_np(np.asarray(raw_key, dtype=np.float32))
    # 멀티 프로토타입(1-NN) 매칭과 일관되게 Leave-One-Out 최근접 예시 유사도로 self_sim 산출
    q_loo = q if loo_queries is None else _l2_normalize_np(np.asarray(loo_queries, dtype=np.float32), axis=-1)
    if len(q_loo) >= 2:
        sim_mat = q_loo @ q_loo.T
        np.fill_diagonal(sim_mat, -2.0)
        self_sim = float(np.percentile(sim_mat.max(axis=1), 15))
    else:
        self_sim = 0.95

    if existing_anchors:
        for _ in range(max_iters):
            pushed = False
            for old_mu, old_sim, old_vq in zip(existing_anchors, existing_self_sims, existing_val_queries):
                # 기존 슬롯 검증 쿼리들에 대해 새 키가 기존 앵커 점수를 침범하는지 점검
                if old_vq is not None and len(old_vq) > 0:
                    new_on_old = float(np.max(old_vq @ key))
                    limit = float(old_sim) - margin
                    if new_on_old > limit:
                        key = _l2_normalize_np(key - step_size * (new_on_old - limit + margin) * old_mu)
                        pushed = True
                sim_mu = float(np.dot(key, old_mu))
                if sim_mu > float(old_sim) - margin:
                    key = _l2_normalize_np(key - step_size * sim_mu * old_mu)
                    pushed = True
            # 자신의 쿼리에 대한 정렬도 보존
            key = _l2_normalize_np(0.85 * key + 0.15 * anchor_mu)
            if not pushed:
                break
    return key, anchor_mu, self_sim


# ---------------------------------------------------------------------------
# 순수 NumPy + OpenCV RetinaStage0 (ONNX 미사용 환경에서도 torch 없이 동일 동작)
# ---------------------------------------------------------------------------


def _gaussian_kernel_2d(sigma: float, size: int) -> np.ndarray:
    r = (size - 1) / 2.0
    ax = np.linspace(-r, r, size, dtype=np.float64)
    g1 = np.exp(-0.5 * (ax / sigma) ** 2)
    g2 = np.outer(g1, g1)
    g2 /= g2.sum()
    return g2.astype(np.float32)


def _dog_kernel(s_c: float, s_s: float, size: int) -> np.ndarray:
    k = _gaussian_kernel_2d(s_c, size) - _gaussian_kernel_2d(s_s, size)
    return (k - k.mean()).astype(np.float32)


def _gabor_pair(theta: float, lam: float, sigma: float, gamma: float, size: int) -> Tuple[np.ndarray, np.ndarray]:
    r = (size - 1) / 2.0
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    xr = x * math.cos(theta) + y * math.sin(theta)
    yr = -x * math.sin(theta) + y * math.cos(theta)
    env = np.exp(-(xr * xr + (gamma * yr) ** 2) / (2.0 * sigma * sigma))
    even = env * np.cos(2.0 * math.pi * xr / lam)
    odd = env * np.sin(2.0 * math.pi * xr / lam)
    even -= even.mean()
    odd -= odd.mean()
    even /= max(float(np.linalg.norm(even)), 1e-8)
    odd /= max(float(np.linalg.norm(odd)), 1e-8)
    return even.astype(np.float32), odd.astype(np.float32)


def _log_kernel(sigma: float, size: int) -> np.ndarray:
    r = (size - 1) / 2.0
    y, x = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float64)
    r2 = x * x + y * y
    k = (r2 - 2.0 * sigma * sigma) / (sigma**4) * np.exp(-r2 / (2.0 * sigma * sigma))
    k -= k.mean()
    return (k / np.abs(k).sum()).astype(np.float32)


class PureNumpyStage0:
    """`dtra.core.baby_visual_cortex.RetinaStage0`와 동일한 고정 망막 필터 (NumPy + OpenCV)."""

    def __init__(self, group_sigmas: Sequence[float] = _DEFAULT_GROUP_SIGMAS) -> None:
        self.k_dog = np.pad(_dog_kernel(1.0, 2.0, 9), 1)
        self.k_gabors = [_gabor_pair(k * math.pi / 4.0, 4.0, 0.56 * 4.0, 0.5, 11) for k in range(4)]
        self.k_log = np.pad(_log_kernel(0.7, 5), 2)
        sob = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32) / 8.0
        self.k_sx = np.pad(sob, 3)
        self.k_sy = np.pad(sob.T, 3)
        self.k_box5 = np.pad(np.full((5, 5), 1.0 / 25.0, dtype=np.float32), 2)
        self.k_box9 = np.full((9, 9), 1.0 / 81.0, dtype=np.float32)
        self.k_color = _gaussian_kernel_2d(1.5, 7)
        self.k_pool = _gaussian_kernel_2d(1.0, 5)
        sizes = [b - a for a, b in _STAGE0_GROUPS.values()]
        self.sigma_ch = np.concatenate(
            [np.full(n, float(sv), dtype=np.float32) for n, sv in zip(sizes, group_sigmas)]
        )[:, None, None]

    @staticmethod
    def _corr2d(img: np.ndarray, kernel: np.ndarray, stride: int = 1) -> np.ndarray:
        p = kernel.shape[-1] // 2
        padded = np.pad(img, p, mode="edge")
        out = cv2.filter2D(padded, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)[p : p + img.shape[0], p : p + img.shape[1]]
        return out[::stride, ::stride] if stride > 1 else out

    def retina_response(self, rgb_u8: np.ndarray) -> np.ndarray:
        """(128, 128, 3) uint8/float -> (20, 64, 64) float32."""
        x = np.clip(rgb_u8.astype(np.float32), 0.0, 255.0)
        y = 0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]
        y64 = 0.25 * (y[0::2, 0::2] + y[0::2, 1::2] + y[1::2, 0::2] + y[1::2, 1::2])

        d_f = self._corr2d(y, self.k_dog, stride=2)
        d_c = self._corr2d(y64, self.k_dog, stride=1)
        dog = np.stack(
            [np.maximum(d_f, 0.0), np.maximum(-d_f, 0.0), np.maximum(d_c, 0.0), np.maximum(-d_c, 0.0)],
            axis=0,
        )

        gab_list: List[np.ndarray] = []
        for ke, ko in self.k_gabors:
            ef = np.sqrt(self._corr2d(y, ke, 2) ** 2 + self._corr2d(y, ko, 2) ** 2 + 1e-6)
            gab_list.append(ef)
        for ke, ko in self.k_gabors:
            ec = np.sqrt(self._corr2d(y64, ke, 1) ** 2 + self._corr2d(y64, ko, 1) ** 2 + 1e-6)
            gab_list.append(ec)
        gabor = np.stack(gab_list, axis=0)

        x64 = 0.25 * (x[0::2, 0::2] + x[0::2, 1::2] + x[1::2, 0::2] + x[1::2, 1::2])
        lx = np.log(x64 + 1.0)
        rg = self._corr2d(lx[..., 0] - lx[..., 1], self.k_color, 1)
        by = self._corr2d(lx[..., 2] - 0.5 * (lx[..., 0] + lx[..., 1]), self.k_color, 1)
        color = np.stack(
            [np.maximum(rg, 0.0), np.maximum(-rg, 0.0), np.maximum(by, 0.0), np.maximum(-by, 0.0)],
            axis=0,
        )

        mx = x64.max(axis=-1)
        mn = x64.min(axis=-1)
        low_sat = 1.0 - (mx - mn) / (mx + 1.0)
        log_abs = np.abs(self._corr2d(y, self.k_log, 2))
        gx = self._corr2d(y, self.k_sx, 2)
        gy = self._corr2d(y, self.k_sy, 2)
        grad = np.sqrt(gx * gx + gy * gy + 1e-6)
        b5 = self._corr2d(y, self.k_box5, 2)
        cn_grad = grad / (b5 + 8.0)
        mu9 = self._corr2d(y, self.k_box9, 2)
        m2_9 = self._corr2d(y * y, self.k_box9, 2)
        var9 = np.maximum(m2_9 - mu9 * mu9, 0.0)
        spec = np.maximum(y64 - mu9 - 1.5 * np.sqrt(var9 + 1e-6), 0.0) * low_sat
        transp = np.stack([log_abs, cn_grad, spec, grad * low_sat], axis=0)

        r = np.concatenate([dog, gabor, color, transp], axis=0)  # (20, 64, 64)
        den = np.empty_like(r)
        for a, b in _STAGE0_GROUPS.values():
            g_mean = np.abs(r[a:b]).mean(axis=0)
            pooled = self._corr2d(g_mean, self.k_pool, 1)
            den[a:b] = pooled[None]
        return (r / (den + self.sigma_ch)).astype(np.float32)

    @staticmethod
    def group_transient(e_fg: np.ndarray, e_bg: np.ndarray) -> np.ndarray:
        diff = np.abs(e_fg - e_bg)
        return np.stack([diff[a:b].mean(axis=0) for a, b in _STAGE0_GROUPS.values()], axis=0)


class Stage0CupClassifier:
    """Stage 0 고정 망막 + 배경 비교 + 1-shot No-Encroachment 컵 종류 판별기."""

    def __init__(
        self,
        cfg: Optional[CupClassifierConfig] = None,
        stage0_onnx_path: Optional[str | Path] = _DEFAULT_STAGE0_ONNX,
        fallback_onnx_path: Optional[str | Path] = None,
        fallback_bank_path: Optional[str | Path] = None,
    ) -> None:
        self.cfg = cfg or CupClassifierConfig()
        self.ort_session = None
        self.np_stage0 = PureNumpyStage0()
        self.backend = "numpy_stage0"

        if stage0_onnx_path is not None and Path(stage0_onnx_path).exists():
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 2
                self.ort_session = ort.InferenceSession(
                    str(stage0_onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self.backend = "onnx_stage0"
            except Exception as exc:
                log.warning("Stage 0 ONNX 세션 로드 실패 (%s) -> numpy_stage0 폴백", exc)
                self.ort_session = None
                self.backend = "numpy_stage0"

        self._zero_trace = np.zeros((1, 20, 64, 64), dtype=np.float32)
        self._zero_alpha = np.zeros((1, 1, 1, 1), dtype=np.float32)

        # 배경 버퍼 (측면/주 카메라 + 선택 상단 카메라 + 픽셀별 평소 흔들림 분산)
        self.bg_side: Optional[np.ndarray] = None
        self.bg_top: Optional[np.ndarray] = None
        self.bg_e_side: Optional[np.ndarray] = None  # (20, 64, 64)
        self.bg_e_top: Optional[np.ndarray] = None  # (20, 64, 64)
        self.bg_t_mean_side: Optional[np.ndarray] = None  # (64, 64)
        self.bg_t_std_side: Optional[np.ndarray] = None  # (64, 64)
        self.bg_t0_floor_side: Optional[np.ndarray] = None  # (64, 64) DoG 구조 에지 잡음 상한
        self.bg_t1_floor_side: Optional[np.ndarray] = None  # (64, 64) Gabor 방향 에지 잡음 상한
        self.bg_t3_floor_side: Optional[np.ndarray] = None  # (64, 64) 투명 에지 채널 픽셀별 잡음 상한
        self.bg_rgb_std_side: Optional[np.ndarray] = None  # (64, 64)
        self.bg_t_mean_top: Optional[np.ndarray] = None
        self.bg_t_std_top: Optional[np.ndarray] = None
        self.bg_t0_floor_top: Optional[np.ndarray] = None
        self.bg_t1_floor_top: Optional[np.ndarray] = None
        self.bg_t3_floor_top: Optional[np.ndarray] = None
        self.bg_rgb_std_top: Optional[np.ndarray] = None
        self.bg_mask_side: Optional[np.ndarray] = None
        self.bg_mask_top: Optional[np.ndarray] = None
        # 다중 배경 메모리(Multi-Mode Background Bank): 조명·그림자·보드 변화가 다른 빈 화면을 최대 8개 동시 기억
        self.bg_modes_side: List[Tuple[np.ndarray, np.ndarray]] = []  # [(bg_rgb128_f32, bg_e64_f32), ...]
        self.max_bg_modes: int = 8

        # 등록된 1-shot 슬롯 메모리
        self.class_names: List[str] = []
        self.class_meta: Dict[str, Dict[str, Any]] = {}
        self.keys: List[np.ndarray] = []
        self.anchors: List[np.ndarray] = []
        self.self_sims: List[float] = []
        self.val_queries: List[np.ndarray] = []
        self.orig_queries: List[np.ndarray] = []  # 좌우반전 제외한 원본 예시 (병합 시 LOO self_sim 정확 계산용)
        self.rect_queries: List[np.ndarray] = []  # Stage 1 적분 영상 사각형(unmasked) 260D Coarse 공명 템플릿
        self.slot_size_stats: Dict[str, Tuple[float, ...]] = {}  # label -> (min_a, max_a, max_w, max_at[, min_w, min_h, max_h])
        self.slot_gloss_stats: Dict[str, Tuple[float, float]] = {}  # label -> (mean_gloss, max_gloss)
        self.max_enrolled_area_side: float = 0.0
        self.min_enrolled_area_side: float = 0.0
        self.max_enrolled_width_side: float = 0.0
        self.max_enrolled_area_top: float = 0.0

        # 에피소드 추적 버퍼 (episode_snap_back 시 exact 0.0000 초기화)
        self.episodic_trace: np.ndarray = np.zeros(0, dtype=np.float32)
        self.prev_selected: Optional[int] = None
        self.last_debug: Dict[str, Any] = {}
        self.last_stage0_e: Optional[np.ndarray] = None
        # 140D VB6+Global 단일 매니폴드 PCA 잔차 + 닫힌해 균형 Ridge 배경 무관 공명 엔진
        self.manifold = ManifoldRidgeEngine(ood_resid_thresh=self.cfg.manifold_ood_resid_thresh)

        # 선택적 ResNet ONNX 보조 라우터 (기본 비활성)
        self._fallback_router: Any = None
        if self.cfg.enable_resnet_fallback and fallback_onnx_path is not None and Path(fallback_onnx_path).exists():
            from vision.dtra_adapter import DTRAVisionRouter

            self._fallback_router = DTRAVisionRouter(
                pretrained_backbone=False,
                onnx_path=fallback_onnx_path,
            )
            if fallback_bank_path is not None and Path(fallback_bank_path).exists():
                self._fallback_router.load_bank(fallback_bank_path)

    # ------------------------------------------------------------------
    # Stage 0 실행 및 전경 추출
    # ------------------------------------------------------------------
    def _prep_rgb128(self, frame_rgb: np.ndarray) -> np.ndarray:
        s = self.cfg.input_size
        if frame_rgb.shape[0] == s and frame_rgb.shape[1] == s:
            return frame_rgb
        return cv2.resize(frame_rgb, (s, s), interpolation=cv2.INTER_AREA)

    def _run_stage0_pair(
        self,
        side_rgb128: np.ndarray,
        top_rgb128: Optional[np.ndarray] = None,
        bg_e_side: Optional[np.ndarray] = None,
        bg_e_top: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """두 화면(또는 단일 화면)을 한 번의 Stage 0 패스로 처리한다."""
        top_in = side_rgb128 if top_rgb128 is None else top_rgb128
        tr_side = self._zero_trace if bg_e_side is None else bg_e_side[None]
        tr_top = self._zero_trace if bg_e_top is None else bg_e_top[None]

        if self.ort_session is not None:
            av = np.transpose(top_in.astype(np.float32), (2, 0, 1))[None]
            eih = np.transpose(side_rgb128.astype(np.float32), (2, 0, 1))[None]
            s1_av, s1_eih, e_top, e_side = self.ort_session.run(
                None,
                {
                    "agentview_f32": av,
                    "eye_in_hand_f32": eih,
                    "trace_av_in": tr_top,
                    "trace_eih_in": tr_side,
                    "alpha_scale": self._zero_alpha,
                },
            )
            self.last_stage0_e = e_side[0]
            return e_side[0], e_top[0], s1_eih[0, 20:24], s1_av[0, 20:24]

        e_s = self.np_stage0.retina_response(side_rgb128)
        e_t = e_s if top_rgb128 is None else self.np_stage0.retina_response(top_in)
        t_s = self.np_stage0.group_transient(e_s, tr_side[0])
        t_t = self.np_stage0.group_transient(e_t, tr_top[0])
        self.last_stage0_e = e_s
        return e_s, e_t, t_s, t_t

    def _normalize_frame_burst(
        self, frames: Union[np.ndarray, Sequence[np.ndarray]]
    ) -> List[np.ndarray]:
        if isinstance(frames, np.ndarray) and frames.ndim == 3:
            return [self._prep_rgb128(frames)]
        return [self._prep_rgb128(np.asarray(f)) for f in frames]

    def reset_background(
        self,
        empty_side_rgb: Union[np.ndarray, Sequence[np.ndarray]],
        empty_top_rgb: Optional[Union[np.ndarray, Sequence[np.ndarray]]] = None,
        self_mask_side: Optional[np.ndarray] = None,
        self_mask_top: Optional[np.ndarray] = None,
    ) -> None:
        """빈 벨트 기준 화면(1장 또는 다중 프레임)과 픽셀별 평소 흔들림 분산을 저장한다."""
        side_list = self._normalize_frame_burst(empty_side_rgb)
        top_list = None if empty_top_rgb is None else self._normalize_frame_burst(empty_top_rgb)

        # 3장 이상 다중 프레임일 때는 픽셀별 중앙값(Median)으로 기억해 순간 깜빡임·진동 이상치 영향 제거
        if len(side_list) >= 3:
            s_mean = np.median(np.stack([f.astype(np.float32) for f in side_list], axis=0), axis=0)
        else:
            s_mean = np.mean([f.astype(np.float32) for f in side_list], axis=0)
        if top_list is None:
            t_mean = None
        elif len(top_list) >= 3:
            t_mean = np.median(np.stack([f.astype(np.float32) for f in top_list], axis=0), axis=0)
        else:
            t_mean = np.mean([f.astype(np.float32) for f in top_list], axis=0)
        self.bg_side = s_mean.astype(np.float32).copy()
        self.bg_top = None if t_mean is None else t_mean.astype(np.float32).copy()

        s_u8 = np.clip(s_mean, 0, 255).astype(np.uint8)
        t_u8 = None if t_mean is None else np.clip(t_mean, 0, 255).astype(np.uint8)
        e_side, e_top, _, _ = self._run_stage0_pair(s_u8, t_u8)
        self.bg_e_side = e_side
        self.bg_e_top = None if t_u8 is None else e_top

        # 다중 빈 프레임이 주어지면 픽셀별 평소 흔들림(노출·센서 잡음) 평균·표준편차를 기록
        self.bg_t_mean_side = None
        self.bg_t_std_side = None
        self.bg_t0_floor_side = None
        self.bg_t1_floor_side = None
        self.bg_t3_floor_side = None
        self.bg_rgb_std_side = None
        self.bg_t_mean_top = None
        self.bg_t_std_top = None
        self.bg_t0_floor_top = None
        self.bg_t1_floor_top = None
        self.bg_t3_floor_top = None
        self.bg_rgb_std_top = None

        if len(side_list) >= 2:
            t_stack: List[np.ndarray] = []
            t0_stack: List[np.ndarray] = []
            t1_stack: List[np.ndarray] = []
            t3_stack: List[np.ndarray] = []
            d_stack: List[np.ndarray] = []
            t_top_stack: List[np.ndarray] = []
            t0_top_stack: List[np.ndarray] = []
            t1_top_stack: List[np.ndarray] = []
            t3_top_stack: List[np.ndarray] = []
            d_top_stack: List[np.ndarray] = []
            for idx, sf in enumerate(side_list):
                tf = None if (top_list is None or idx >= len(top_list)) else top_list[idx]
                _, _, ts, tt = self._run_stage0_pair(sf, tf, self.bg_e_side, self.bg_e_top)
                t_stack.append(ts.mean(axis=0))
                t0_stack.append(ts[0])
                t1_stack.append(ts[1])
                t3_stack.append(ts[3])
                bg_al = _align_bg_illumination(sf, self.bg_side)
                d_s = cv2.resize(shadow_free_diff(sf, bg_al), (64, 64), interpolation=cv2.INTER_AREA)
                d_stack.append(d_s)
                if tf is not None and self.bg_top is not None:
                    t_top_stack.append(tt.mean(axis=0))
                    t0_top_stack.append(tt[0])
                    t1_top_stack.append(tt[1])
                    t3_top_stack.append(tt[3])
                    bg_t_al = _align_bg_illumination(tf, self.bg_top)
                    d_t = cv2.resize(shadow_free_diff(tf, bg_t_al), (64, 64), interpolation=cv2.INTER_AREA)
                    d_top_stack.append(d_t)
            t_arr = np.stack(t_stack, axis=0)
            t0_arr = np.stack(t0_stack, axis=0)
            t1_arr = np.stack(t1_stack, axis=0)
            t3_arr = np.stack(t3_stack, axis=0)
            d_arr = np.stack(d_stack, axis=0)
            self.bg_t_mean_side = t_arr.mean(axis=0).astype(np.float32)
            self.bg_t_std_side = np.maximum(t_arr.std(axis=0), 0.015).astype(np.float32)
            self.bg_t0_floor_side = (
                t0_arr.mean(axis=0) + self.cfg.bg_noise_k * np.maximum(t0_arr.std(axis=0), 0.03)
            ).astype(np.float32)
            self.bg_t1_floor_side = (
                t1_arr.mean(axis=0) + self.cfg.bg_noise_k * np.maximum(t1_arr.std(axis=0), 0.03)
            ).astype(np.float32)
            self.bg_t3_floor_side = (
                t3_arr.mean(axis=0) + self.cfg.bg_noise_k * np.maximum(t3_arr.std(axis=0), 0.03)
            ).astype(np.float32)
            self.bg_rgb_std_side = np.maximum(d_arr.std(axis=0), 1.5).astype(np.float32)
            if len(t_top_stack) >= 2:
                tt_arr = np.stack(t_top_stack, axis=0)
                t0t_arr = np.stack(t0_top_stack, axis=0)
                t1t_arr = np.stack(t1_top_stack, axis=0)
                t3t_arr = np.stack(t3_top_stack, axis=0)
                dt_arr = np.stack(d_top_stack, axis=0)
                self.bg_t_mean_top = tt_arr.mean(axis=0).astype(np.float32)
                self.bg_t_std_top = np.maximum(tt_arr.std(axis=0), 0.015).astype(np.float32)
                self.bg_t0_floor_top = (
                    t0t_arr.mean(axis=0) + self.cfg.bg_noise_k * np.maximum(t0t_arr.std(axis=0), 0.03)
                ).astype(np.float32)
                self.bg_t1_floor_top = (
                    t1t_arr.mean(axis=0) + self.cfg.bg_noise_k * np.maximum(t1t_arr.std(axis=0), 0.03)
                ).astype(np.float32)
                self.bg_t3_floor_top = (
                    t3t_arr.mean(axis=0) + self.cfg.bg_noise_k * np.maximum(t3t_arr.std(axis=0), 0.03)
                ).astype(np.float32)
                self.bg_rgb_std_top = np.maximum(dt_arr.std(axis=0), 1.5).astype(np.float32)

        self.bg_mask_side = None if self_mask_side is None else self._prep_mask64(self_mask_side)
        self.bg_mask_top = None if self_mask_top is None else self._prep_mask64(self_mask_top)
        self.bg_modes_side = [(self.bg_side.copy(), self.bg_e_side.copy())]

    def add_background_mode(self, empty_side_rgb: Union[np.ndarray, Sequence[np.ndarray]]) -> int:
        """기존 배경 기억을 지우지 않고 새 조명·그림자·배경 상태를 다중 배경 뱅크에 추가한다 (최대 `max_bg_modes`개)."""
        if self.bg_side is None or self.bg_e_side is None:
            self.reset_background(empty_side_rgb)
            return len(self.bg_modes_side)
        side_list = self._normalize_frame_burst(empty_side_rgb)
        if len(side_list) >= 3:
            s_med = np.median(np.stack([f.astype(np.float32) for f in side_list], axis=0), axis=0)
        else:
            s_med = np.mean([f.astype(np.float32) for f in side_list], axis=0)
        s_u8 = np.clip(s_med, 0, 255).astype(np.uint8)
        e_new, _, _, _ = self._run_stage0_pair(s_u8, None)
        self.bg_modes_side.append((s_med.astype(np.float32).copy(), e_new.copy()))
        if len(self.bg_modes_side) > self.max_bg_modes:
            # 기본 기준(0번)은 유지하고 가장 오래된 추가 모드를 교체
            self.bg_modes_side = [self.bg_modes_side[0]] + self.bg_modes_side[-(self.max_bg_modes - 1) :]
        return len(self.bg_modes_side)

    def _prep_mask64(self, mask: np.ndarray) -> np.ndarray:
        m = mask.astype(np.uint8)
        if m.shape != (64, 64):
            m = cv2.resize(m, (64, 64), interpolation=cv2.INTER_NEAREST)
        return m.astype(bool)

    def _changed_arm_excl64(
        self,
        mask: Optional[np.ndarray],
        bg_mask64: Optional[np.ndarray],
    ) -> np.ndarray:
        if mask is None:
            return np.zeros((64, 64), dtype=bool)
        m64 = self._prep_mask64(mask)
        changed = m64 if bg_mask64 is None else (m64 ^ bg_mask64)
        if not changed.any():
            return np.zeros((64, 64), dtype=bool)
        k = 2 * max(1, self.cfg.self_mask_dilate_px // 2) + 1
        return cv2.dilate(changed.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)

    def _shift_invariant_transient(
        self,
        e_cur: np.ndarray,
        bg_e: np.ndarray,
        t_center: np.ndarray,
    ) -> np.ndarray:
        """V1 Complex-Cell 3x3 이웃 최소오차 매칭: 배경·보드·카메라가 ±1셀(±4~5px) 흔들려도 오차 0으로 일반화한다."""
        sig = self.np_stage0.sigma_ch  # (20, 1, 1)
        pad_bg = np.pad(bg_e, ((0, 0), (1, 1), (1, 1)), mode="edge")
        t_best = t_center.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sh = pad_bg[:, 1 + dy : 65 + dy, 1 + dx : 65 + dx]
                diff = np.abs(e_cur - sh) / sig
                t_sh = np.stack(
                    [diff[a:b].mean(axis=0) for a, b in _STAGE0_GROUPS.values()],
                    axis=0,
                )
                np.minimum(t_best, t_sh, out=t_best)
        return t_best

    def _compute_fg_map64(
        self,
        rgb128: np.ndarray,
        bg128: np.ndarray,
        t_groups: np.ndarray,
        excl64: np.ndarray,
        e_cur: Optional[np.ndarray] = None,
        bg_e: Optional[np.ndarray] = None,
        bg_t_mean: Optional[np.ndarray] = None,
        bg_t_std: Optional[np.ndarray] = None,
        bg_rgb_std: Optional[np.ndarray] = None,
        bg_t0_floor: Optional[np.ndarray] = None,
        bg_t1_floor: Optional[np.ndarray] = None,
        bg_t3_floor: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stage 0 예측 오차 + V1 3x3 이동 불변 매칭 + 물리적 그림자 억제로 `(t_mag, fg, fg_open)`을 산출한다."""
        bg_aligned = _align_bg_illumination(rgb128, bg128)
        t_eff = self._shift_invariant_transient(e_cur, bg_e, t_groups) if (e_cur is not None and bg_e is not None) else t_groups

        # RGB 색도 차분도 64x64 3x3 이웃 배경 최소 거리로 산출 (얇은 물체는 보존, 배경 경계 1~3mm 밀림만 소멸)
        cur64 = cv2.resize(rgb128, (64, 64), interpolation=cv2.INTER_AREA)
        bg64 = cv2.resize(np.clip(bg_aligned, 0, 255).astype(np.uint8), (64, 64), interpolation=cv2.INTER_AREA)
        d64 = shadow_free_diff(cur64, bg64)
        pad_bg64 = np.pad(bg64, ((1, 1), (1, 1), (0, 0)), mode="edge")
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sh_bg = pad_bg64[1 + dy : 65 + dy, 1 + dx : 65 + dx]
                np.minimum(d64, shadow_free_diff(cur64, sh_bg), out=d64)

        # 다중 배경 뱅크(추가 학습된 빈 화면 조명·그림자·보드 상태) 중 어느 하나라도 일치하면 오차를 최소화
        if e_cur is not None and bg_e is self.bg_e_side and len(self.bg_modes_side) > 1:
            sig = self.np_stage0.sigma_ch
            for m_bg_rgb, m_bg_e in self.bg_modes_side[1:]:
                m_diff = np.abs(e_cur - m_bg_e) / sig
                m_t = np.stack([m_diff[a:b].mean(axis=0) for a, b in _STAGE0_GROUPS.values()], axis=0)
                m_t_sh = self._shift_invariant_transient(e_cur, m_bg_e, m_t)
                np.minimum(t_eff, m_t_sh, out=t_eff)
                m_bg_al = _align_bg_illumination(rgb128, m_bg_rgb)
                m_bg64 = cv2.resize(np.clip(m_bg_al, 0, 255).astype(np.uint8), (64, 64), interpolation=cv2.INTER_AREA)
                np.minimum(d64, shadow_free_diff(cur64, m_bg64), out=d64)

        # 물리적 그림자 판별용 휘도비 + 베버-페히너(Weber-Fechner) log-휘도 기울기 차분:
        # ∇log(α·Y) = ∇log(Y) 이므로 조명·그림자(실내 파란빛 색온도 편이 포함)는 기울기 변화가 극소(<=0.8),
        # 실제 물리 물체(컵·투명컵·스푼·고무줄)는 경계에서 3.0~6.0 이상으로 뚜렷하게 분리된다.
        x_f = cur64.astype(np.float32, copy=False)
        b_f = bg64.astype(np.float32, copy=False)
        lum_cur64 = 0.299 * x_f[..., 0] + 0.587 * x_f[..., 1] + 0.114 * x_f[..., 2]
        lum_bg64 = 0.299 * b_f[..., 0] + 0.587 * b_f[..., 1] + 0.114 * b_f[..., 2]
        lum_ratio = (lum_cur64 + 4.0) / (lum_bg64 + 4.0)
        lc = np.log(lum_cur64 + 12.0)
        lb = np.log(lum_bg64 + 12.0)
        log_gd = np.hypot(
            cv2.Sobel(lc, cv2.CV_32F, 1, 0, ksize=3) - cv2.Sobel(lb, cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(lc, cv2.CV_32F, 0, 1, ksize=3) - cv2.Sobel(lb, cv2.CV_32F, 0, 1, ksize=3),
        )

        if bg_t_mean is not None and bg_t_std is not None:
            t_floor = bg_t_mean + self.cfg.bg_noise_k * np.maximum(bg_t_std, 0.015)
            t0_floor = np.maximum(0.22, bg_t0_floor) if bg_t0_floor is not None else np.maximum(0.22, t_floor)
            t1_floor = np.maximum(0.22, bg_t1_floor) if bg_t1_floor is not None else np.maximum(0.22, t_floor)
            tr_floor = (
                np.maximum(0.16, bg_t3_floor)
                if bg_t3_floor is not None
                else np.maximum(0.16, t_floor)
            )
            rgb_floor = (
                np.maximum(4.0, self.cfg.bg_noise_k * np.maximum(bg_rgb_std, 1.5))
                if bg_rgb_std is not None
                else 4.0
            )
            not_cast_shadow = (
                (d64 > rgb_floor)
                | (t_eff[0] > t0_floor)
                | (t_eff[1] > t1_floor)
                | (t_eff[2] > np.maximum(0.10, t_floor))
                | (t_eff[3] > tr_floor)
            )
            t_mag = np.maximum(t_eff.mean(axis=0) - t_floor, 0.0) * not_cast_shadow.astype(np.float32)
            self._last_shadow_ctx = (lum_ratio, d64, t_eff[2], rgb_floor, log_gd)
        else:
            not_cast_shadow = (
                (d64 > 2.5)
                | (t_eff[0] > 0.22)
                | (t_eff[1] > 0.22)
                | (t_eff[2] > 0.08)
                | (t_eff[3] > 0.14)
            )
            t_mag = t_eff.mean(axis=0) * not_cast_shadow.astype(np.float32)
            self._last_shadow_ctx = (lum_ratio, d64, t_eff[2], 4.5, log_gd)

        if excl64.any():
            t_mag = np.where(excl64, 0.0, t_mag)

        peak = float(t_mag.max())
        self._last_blob_peak = peak
        self._last_blob_rgb_peak = float(np.percentile(d64, 99.5))
        if peak < self.cfg.fg_abs_thresh:
            z = np.zeros((64, 64), dtype=bool)
            return t_mag, z, z.astype(np.uint8)

        nz = t_mag[t_mag >= self.cfg.fg_abs_thresh]
        peak_ref = float(np.percentile(nz, 98)) if nz.size > 0 else peak
        fg = t_mag >= max(self.cfg.fg_abs_thresh, self.cfg.fg_rel_thresh * peak_ref)
        fg_open = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return t_mag, fg, fg_open

    def _finalize_blob64(
        self,
        blob: np.ndarray,
        fg: np.ndarray,
        t_mag: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[float, float], int]]:
        """단일 연결 덩어리에서 빨대 등 얇은 상단 돌출부를 복원하고 bbox·중심·면적을 산출한다."""
        bys, bxs = np.nonzero(blob)
        if bys.size == 0:
            return None
        bu0, bu1 = max(0, int(bxs.min()) - 2), min(63, int(bxs.max()) + 2)
        near = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        full_obj = blob | (fg & near)
        fg_band = fg.copy()
        if bu0 > 0:
            fg_band[:, :bu0] = False
        if bu1 < 63:
            fg_band[:, bu1 + 1 :] = False
        n_fg, lab_fg = cv2.connectedComponents(fg_band.astype(np.uint8), connectivity=8)
        if n_fg > 1:
            touching = np.unique(lab_fg[near & fg_band])
            for cid in touching:
                if cid != 0:
                    full_obj |= lab_fg == cid
        full_area = int(full_obj.sum())
        if full_area > int(0.92 * 64 * 64) and float(np.percentile(t_mag[full_obj], 90)) < 0.14:
            return None

        # 덩어리 단위 물리적 투영 그림자(Cast Shadow) 게이트:
        # (1) 무채색 밝기 저하(색도 변화 없음), 또는
        # (2) 베버-페히너 log-휘도 기울기 불변(∇log(αY)=∇log(Y)) — 실내 파란빛 색온도가 섞인 부드러운 손/팔 그림자도 기각
        sh_ctx = getattr(self, "_last_shadow_ctx", None)
        if sh_ctx is not None:
            lum_r, d64_m, t2_m, rgb_fl, log_gd_m = sh_ctx
            lr_vals = lum_r[full_obj]
            d_vals = d64_m[full_obj]
            t2_vals = t2_m[full_obj]
            gd_vals = log_gd_m[full_obj]
            fl_lim = float(np.median(rgb_fl[full_obj])) if isinstance(rgb_fl, np.ndarray) else float(rgb_fl)
            p95_lr = float(np.percentile(lr_vals, 95))
            p05_lr = float(np.percentile(lr_vals, 5))
            if p95_lr <= 1.05 and p05_lr >= 0.30:
                achrom_shadow = (
                    float(np.percentile(d_vals, 90)) <= max(fl_lim * 1.15, 6.0)
                    and float(t2_vals.mean()) < 0.14
                )
                weber_soft_shadow = float(np.percentile(gd_vals, 95)) < 1.15
                if achrom_shadow or weber_soft_shadow:
                    return None

        filled_area = int(_fill_row_spans(full_obj).sum())
        ys, xs = np.nonzero(full_obj)
        v0, v1 = int(ys.min()), int(ys.max())
        u0, u1 = int(xs.min()), int(xs.max())
        wts = t_mag[ys, xs] + 1e-4
        cx = float(np.sum(wts * (xs + 0.5)) / np.sum(wts)) * 2.0
        cy = float(np.sum(wts * (ys + 0.5)) / np.sum(wts)) * 2.0
        return full_obj, (u0, v0, u1, v1), (round(cx, 2), round(cy, 2)), filled_area

    def _extract_blobs_multi64(
        self,
        rgb128: np.ndarray,
        bg128: np.ndarray,
        t_groups: np.ndarray,
        excl64: np.ndarray,
        max_blobs: int = 5,
        e_cur: Optional[np.ndarray] = None,
        bg_e: Optional[np.ndarray] = None,
        bg_t_mean: Optional[np.ndarray] = None,
        bg_t_std: Optional[np.ndarray] = None,
        bg_rgb_std: Optional[np.ndarray] = None,
        bg_t0_floor: Optional[np.ndarray] = None,
        bg_t1_floor: Optional[np.ndarray] = None,
        bg_t3_floor: Optional[np.ndarray] = None,
    ) -> Tuple[List[Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[float, float], int]], np.ndarray]:
        """64x64 전경 맵에서 유효한 모든 독립 물체 덩어리(면적 내림차순, 최대 `max_blobs`개)를 추출한다."""
        t_mag, fg, fg_open = self._compute_fg_map64(
            rgb128,
            bg128,
            t_groups,
            excl64,
            e_cur=e_cur,
            bg_e=bg_e,
            bg_t_mean=bg_t_mean,
            bg_t_std=bg_t_std,
            bg_rgb_std=bg_rgb_std,
            bg_t0_floor=bg_t0_floor,
            bg_t1_floor=bg_t1_floor,
            bg_t3_floor=bg_t3_floor,
        )
        if not fg_open.any():
            return [], t_mag
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg_open, connectivity=8)
        if n <= 1:
            return [], t_mag
        comp_ids = [
            j for j in range(1, n) if int(stats[j, cv2.CC_STAT_AREA]) >= self.cfg.min_fg_area_s0
        ]
        comp_ids.sort(key=lambda j: int(stats[j, cv2.CC_STAT_AREA]), reverse=True)
        out: List[Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[float, float], int]] = []
        for j in comp_ids[: max(1, int(max_blobs))]:
            res = self._finalize_blob64(lab == j, fg, t_mag)
            if res is not None:
                out.append(res)
        return out, t_mag

    def _extract_blob64(
        self,
        rgb128: np.ndarray,
        bg128: np.ndarray,
        t_groups: np.ndarray,
        excl64: np.ndarray,
        e_cur: Optional[np.ndarray] = None,
        bg_e: Optional[np.ndarray] = None,
        bg_t_mean: Optional[np.ndarray] = None,
        bg_t_std: Optional[np.ndarray] = None,
        bg_rgb_std: Optional[np.ndarray] = None,
        bg_t0_floor: Optional[np.ndarray] = None,
        bg_t1_floor: Optional[np.ndarray] = None,
        bg_t3_floor: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], Tuple[float, float], int]:
        """Stage 0 변화량 + 노출 보정 RGB 차분 + V1 이동 불변 매칭 + 그림자 억제로 64x64 최대 물체 덩어리를 찾는다."""
        blobs, _ = self._extract_blobs_multi64(
            rgb128,
            bg128,
            t_groups,
            excl64,
            max_blobs=1,
            e_cur=e_cur,
            bg_e=bg_e,
            bg_t_mean=bg_t_mean,
            bg_t_std=bg_t_std,
            bg_rgb_std=bg_rgb_std,
            bg_t0_floor=bg_t0_floor,
            bg_t1_floor=bg_t1_floor,
            bg_t3_floor=bg_t3_floor,
        )
        if not blobs:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0
        return blobs[0]

    # ------------------------------------------------------------------
    # 해석적 특징 벡터 추출 (학습 가중치 0개)
    # ------------------------------------------------------------------
    def _build_descriptor_from_blob(
        self,
        s128: np.ndarray,
        e_side: np.ndarray,
        t_side: np.ndarray,
        obj_s: np.ndarray,
        box_s: Tuple[int, int, int, int],
        center_xy: Tuple[float, float],
        area_s: int,
        e_top: Optional[np.ndarray] = None,
        t_top: Optional[np.ndarray] = None,
        obj_t_mask: Optional[np.ndarray] = None,
        box_t: Optional[Tuple[int, int, int, int]] = None,
        area_t: int = 0,
        bg_rgb128: Optional[np.ndarray] = None,
        bg_e64: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """이미 계산된 Stage 0 피처맵(`e_side`, `t_side`) 위에서 단일 물체 308D 특징·광택·기하 지표를 조립한다."""
        ref_bg_rgb = self.bg_side if bg_rgb128 is None else bg_rgb128
        ref_bg_e = self.bg_e_side if bg_e64 is None else bg_e64
        assert ref_bg_rgb is not None and ref_bg_e is not None
        u0, v0, u1, v1 = box_s
        w = max(4, u1 - u0 + 1)
        h = max(4, v1 - v0 + 1)
        u_mid = 0.5 * (u0 + u1)

        # 1) 4x3 전경 마스크 기반 중심화 Stage 0 공간 격자 (240차원) + 전경 채널 프로파일 (20차원)
        cw = float(self.cfg.color_weight)
        e_crop = e_side[:, v0 : v1 + 1, u0 : u1 + 1].copy()
        e_crop[12:16] *= cw
        m_crop = obj_s[v0 : v1 + 1, u0 : u1 + 1]
        grid_c, ch_m, _ = _masked_adaptive_pool_chw(e_crop, m_crop, 4, 3)  # (20, 4, 3), (20,)
        sp = grid_c.reshape(-1)  # 240
        ch_p = ch_m - ch_m.mean()  # 20

        # 2) 수직 실루엣 프로파일 (12차원, 부호 있는 중심화 벡터)
        sil = _vertical_silhouette_profile(obj_s, v0, v1, u0, u1, n_bins=8)  # 12

        # 3) 컵 아랫벽 ROI 기반 불투명도·뚜껑 구조 지표 (12차원, 중립값 기준 중심화)
        wall_h = round(0.45 * min(w, h))
        wv0 = max(v0, int(np.clip(v1 - wall_h, 0, 62)))
        wv1 = int(np.clip(v1 - round(0.05 * min(w, h)), wv0 + 2, 64))
        wu0 = int(np.clip(round(u_mid - 0.28 * w), 0, 62))
        wu1 = int(np.clip(round(u_mid + 0.28 * w), wu0 + 2, 64))

        sw = e_side[:, wv0:wv1, wu0:wu1]
        sb = ref_bg_e[:, wv0:wv1, wu0:wu1]
        tw = t_side[:, wv0:wv1, wu0:wu1]

        struct_idx = [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 19]
        zf = sw[struct_idx].reshape(-1)
        zb = sb[struct_idx].reshape(-1)
        bg_cos_struct = float(np.dot(zf, zb) / (np.linalg.norm(zf) * np.linalg.norm(zb) + 1e-6))

        achrom_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19]
        zfa = sw[achrom_idx].reshape(-1)
        zba = sb[achrom_idx].reshape(-1)
        bg_cos_achrom = float(np.dot(zfa, zba) / (np.linalg.norm(zfa) * np.linalg.norm(zba) + 1e-6))

        wall_internal_edge = float(sw[[0, 1, 4, 5, 6, 7, 16, 17, 19]].mean())
        wall_tdog = float(tw[0].mean())
        wall_tgab = float(tw[1].mean())
        wall_ttr = float(tw[3].mean())
        wall_edge_to_jump = wall_internal_edge / (wall_tdog + 0.25)

        bg_aligned_s = _align_bg_illumination(s128, ref_bg_rgb)
        fg_patch = s128[wv0 * 2 : wv1 * 2, wu0 * 2 : wu1 * 2].astype(np.float32)
        bg_patch = bg_aligned_s[wv0 * 2 : wv1 * 2, wu0 * 2 : wu1 * 2]
        wall_rgb_rel = float(
            np.abs(fg_patch - bg_patch).mean() / (max(float(fg_patch.mean()), float(bg_patch.mean())) + 15.0)
        )

        uv1 = max(v0 + 2, wv0)
        tu = t_side[:, v0:uv1, u0 : u1 + 1]
        top_band_end = max(v0 + 1, v0 + int(0.30 * h))
        top_band_occ = obj_s[v0:top_band_end, u0 : u1 + 1]
        row_widths = top_band_occ.sum(axis=1) / float(w)
        narrow_top_occ = float(row_widths.mean()) if len(row_widths) else 0.0

        op_lid = np.array(
            [
                bg_cos_struct - 0.5,
                bg_cos_achrom - 0.5,
                wall_internal_edge - 0.4,
                (wall_tdog - 0.35) * 0.8,
                (wall_edge_to_jump - 0.8) * 0.6,
                (wall_rgb_rel - 0.35) * 1.2,
                (wall_tgab - 0.35) * 0.8,
                (wall_ttr - 0.35) * 0.8,
                (min(h / float(w), 2.4) - 1.2) * 0.6,
                (min((wv0 - v0) / float(w), 1.6) - 0.5) * 0.8,
                (narrow_top_occ - 0.5) * 1.2,
                (float(tu[0].mean()) - 0.25) * 0.8,
            ],
            dtype=np.float32,
        )  # 12

        # 4) 상단 카메라 보조 지표 (24차원)
        if box_t is not None and e_top is not None and t_top is not None and self.bg_e_top is not None and obj_t_mask is not None:
            tu0, tv0, tu1, tv1 = box_t
            et_crop = e_top[:, tv0 : tv1 + 1, tu0 : tu1 + 1].copy()
            et_crop[12:16] *= cw
            mt_crop = obj_t_mask[tv0 : tv1 + 1, tu0 : tu1 + 1]
            et_m = et_crop[:, mt_crop].mean(axis=1) if mt_crop.any() else et_crop.mean(axis=(1, 2))
            et_p = et_m - et_m.mean()  # 20

            ebt_roi = self.bg_e_top[:, tv0 : tv1 + 1, tu0 : tu1 + 1]
            tt_roi = t_top[:, tv0 : tv1 + 1, tu0 : tu1 + 1]
            ztf = e_top[struct_idx, tv0 : tv1 + 1, tu0 : tu1 + 1].reshape(-1)
            ztb = ebt_roi[struct_idx].reshape(-1)
            top_bg_cos = float(np.dot(ztf, ztb) / (np.linalg.norm(ztf) * np.linalg.norm(ztb) + 1e-6))
            top_cues = np.array(
                [
                    (min(area_t / 400.0, 2.0) - 0.6) * 0.5,
                    (top_bg_cos - 0.5) * 1.0,
                    (float(tt_roi[0].mean()) - 0.3) * 0.6,
                    (float(tt_roi[3].mean()) - 0.3) * 0.6,
                ],
                dtype=np.float32,
            )  # 4
            v_top = _l2_normalize_np(np.concatenate([et_p, top_cues], axis=0))
        else:
            v_top = np.zeros(24, dtype=np.float32)

        v_sp = _l2_normalize_np(sp)
        grid_flip = grid_c[:, :, ::-1].copy()
        grid_flip[[5, 7, 9, 11]] = grid_flip[[7, 5, 11, 9]]
        v_sp_flip = _l2_normalize_np(grid_flip.reshape(-1))
        v_ch = _l2_normalize_np(ch_p)
        ch_p_flip = ch_p.copy()
        ch_p_flip[[5, 7, 9, 11]] = ch_p_flip[[7, 5, 11, 9]]
        v_ch_flip = _l2_normalize_np(ch_p_flip)
        v_sil = _l2_normalize_np(sil)
        v_op = _l2_normalize_np(op_lid)

        raw_vec = np.concatenate(
            [0.95 * v_sp, 0.65 * v_ch, 0.80 * v_sil, 1.15 * v_op, 0.50 * v_top],
            axis=0,
        )
        raw_vec_flip = np.concatenate(
            [0.95 * v_sp_flip, 0.65 * v_ch_flip, 0.80 * v_sil, 1.15 * v_op, 0.50 * v_top],
            axis=0,
        )
        vec = _l2_normalize_np(raw_vec)
        vec_hflip = _l2_normalize_np(raw_vec_flip)

        # Stage 1 적분 영상 스캔과 100% 동일한 사각형(unmasked) 4x3 260D Coarse 템플릿
        r_grid = _adaptive_pool_chw(e_crop, 4, 3)  # (20, 4, 3)
        r_ch_m = r_grid.mean(axis=(1, 2))
        r_grid_c = (r_grid - r_ch_m[:, None, None]).astype(np.float32)
        r_ch_p = (r_ch_m - r_ch_m.mean()).astype(np.float32)
        r_v_sp = _l2_normalize_np(r_grid_c.reshape(-1))
        r_v_ch = _l2_normalize_np(r_ch_p)
        rect_260 = _l2_normalize_np(np.concatenate([0.95 * r_v_sp, 0.65 * r_v_ch], axis=0))

        r_grid_flip = r_grid_c[:, :, ::-1].copy()
        r_grid_flip[[5, 7, 9, 11]] = r_grid_flip[[7, 5, 11, 9]]
        r_ch_flip = r_ch_p.copy()
        r_ch_flip[[5, 7, 9, 11]] = r_ch_flip[[7, 5, 11, 9]]
        rect_260_hflip = _l2_normalize_np(
            np.concatenate(
                [0.95 * _l2_normalize_np(r_grid_flip.reshape(-1)), 0.65 * _l2_normalize_np(r_ch_flip)],
                axis=0,
            )
        )
        gloss_score = _compute_wall_gloss(s128, obj_s, u0, v0, u1, v1)

        return {
            "empty": False,
            "vec": vec,
            "vec_hflip": vec_hflip,
            "rect_260": rect_260,
            "rect_260_hflip": rect_260_hflip,
            "area_side": area_s,
            "width_side": w,
            "height_side": h,
            "area_top": area_t,
            "bg_cos_struct": round(bg_cos_struct, 4),
            "wall_internal_edge": round(wall_internal_edge, 4),
            "aspect_hw": round(h / float(w), 4),
            "gloss_score": gloss_score,
            "center_xy": center_xy,
            "bbox128": (u0 * 2, v0 * 2, min(127, u1 * 2 + 1), min(127, v1 * 2 + 1)),
        }

    def extract_descriptor(
        self,
        frame_side_rgb: np.ndarray,
        frame_top_rgb: Optional[np.ndarray] = None,
        self_mask_side: Optional[np.ndarray] = None,
        self_mask_top: Optional[np.ndarray] = None,
        update_background: bool = False,
    ) -> Dict[str, Any]:
        """단일/이중 카메라 화면에서 Stage 0 공간 격자 + 실루엣 + 투명도·뚜껑 308차원 특징 벡터를 뽑는다.

        배경(`bg_side`)이 설정되지 않은 경우에도 국소 테두리 링(Center-Surround) 자가배경으로
        중앙 물체 특징을 자동 추출하므로 암캠 등 이동 카메라에서도 `reset_background()` 없이 등록·추론할 수 있다.
        """
        s128_raw = self._prep_rgb128(frame_side_rgb)
        if self.bg_side is None or self.bg_e_side is None:
            e_side, _, _, _ = self._run_stage0_pair(s128_raw, None)
            ring_res = self._local_ring_mask_and_bg(s128_raw, e_side, (4, 1, 59, 62))
            if ring_res is not None:
                _, box_full, _, _, _, _, rc_full = ring_res
                bw_f = box_full[2] - box_full[0] + 1
                bh_f = box_full[3] - box_full[1] + 1
                # 넓은 화면(예: 암캠)에서 1클릭 등록 시 배경 전체가 한 덩어리로 붙는(56x62) 현상을 막기 위해
                # 중앙 집중 창으로 1회 정제해 대비가 동등 이상이면 더 타이트한 물체 박스를 채택한다.
                if bw_f >= 54 and bh_f >= 60:
                    ring_tight = self._local_ring_mask_and_bg(s128_raw, e_side, (10, 4, 53, 60))
                    if ring_tight is not None and ring_tight[3] >= max(self.cfg.min_fg_area_s0, 120) and ring_tight[6] >= 0.85 * rc_full:
                        ring_res = ring_tight
            if ring_res is None:
                return {
                    "empty": True,
                    "vec": None,
                    "area_side": 0,
                    "width_side": 0,
                    "height_side": 0,
                    "area_top": 0,
                    "gloss_score": 0.0,
                    "center_xy": (64.0, 64.0),
                    "bbox128": (0, 0, 0, 0),
                }
            obj_s, box_s, center_xy, area_s, loc_bg_rgb, loc_bg_e, _ = ring_res
            t_loc = self.np_stage0.group_transient(e_side, loc_bg_e)
            return self._build_descriptor_from_blob(
                s128=s128_raw,
                e_side=e_side,
                t_side=t_loc,
                obj_s=obj_s,
                box_s=box_s,
                center_xy=center_xy,
                area_s=area_s,
                bg_rgb128=loc_bg_rgb,
                bg_e64=loc_bg_e,
            )

        s128 = _align_input_to_bg(s128_raw, self.bg_side)
        t128_raw = None if (frame_top_rgb is None or self.bg_top is None) else self._prep_rgb128(frame_top_rgb)
        t128 = None if (t128_raw is None or self.bg_top is None) else _align_input_to_bg(t128_raw, self.bg_top)

        e_side, e_top, t_side, t_top = self._run_stage0_pair(s128, t128, self.bg_e_side, self.bg_e_top)
        excl_side = self._changed_arm_excl64(self_mask_side, self.bg_mask_side)
        obj_s, box_s, center_xy, area_s = self._extract_blob64(
            s128,
            self.bg_side,
            t_side,
            excl_side,
            e_cur=e_side,
            bg_e=self.bg_e_side,
            bg_t_mean=self.bg_t_mean_side,
            bg_t_std=self.bg_t_std_side,
            bg_rgb_std=self.bg_rgb_std_side,
            bg_t0_floor=self.bg_t0_floor_side,
            bg_t1_floor=self.bg_t1_floor_side,
            bg_t3_floor=self.bg_t3_floor_side,
        )
        side_quiet = (
            box_s is None
            and getattr(self, "_last_blob_peak", 1.0) < 0.45 * self.cfg.fg_abs_thresh
            and getattr(self, "_last_blob_rgb_peak", 99.0) < 8.0
        )

        area_t = 0
        box_t: Optional[Tuple[int, int, int, int]] = None
        excl_top = np.zeros((64, 64), dtype=bool)
        obj_t_mask = np.zeros((64, 64), dtype=bool)
        top_quiet = False
        if t128 is not None and self.bg_top is not None:
            excl_top = self._changed_arm_excl64(self_mask_top, self.bg_mask_top)
            obj_t_mask, box_t, _, area_t = self._extract_blob64(
                t128,
                self.bg_top,
                t_top,
                excl_top,
                e_cur=e_top,
                bg_e=self.bg_e_top,
                bg_t_mean=self.bg_t_mean_top,
                bg_t_std=self.bg_t_std_top,
                bg_rgb_std=self.bg_rgb_std_top,
                bg_t0_floor=self.bg_t0_floor_top,
                bg_t1_floor=self.bg_t1_floor_top,
                bg_t3_floor=self.bg_t3_floor_top,
            )
            top_quiet = (
                box_t is None
                and getattr(self, "_last_blob_peak", 1.0) < 0.45 * self.cfg.fg_abs_thresh
                and getattr(self, "_last_blob_rgb_peak", 99.0) < 8.0
            )

        if update_background:
            if side_quiet:
                self._update_bg_ema(s128_raw, e_side, obj_s, excl_side, is_top=False)
            if t128_raw is not None and self.bg_top is not None and top_quiet:
                self._update_bg_ema(t128_raw, e_top, obj_t_mask, excl_top, is_top=True)

        if box_s is None:
            return {
                "empty": True,
                "vec": None,
                "area_side": 0,
                "width_side": 0,
                "height_side": 0,
                "area_top": area_t,
                "gloss_score": 0.0,
                "center_xy": center_xy,
                "bbox128": (0, 0, 0, 0),
            }

        return self._build_descriptor_from_blob(
            s128=s128,
            e_side=e_side,
            t_side=t_side,
            obj_s=obj_s,
            box_s=box_s,
            center_xy=center_xy,
            area_s=area_s,
            e_top=e_top,
            t_top=t_top,
            obj_t_mask=obj_t_mask,
            box_t=box_t,
            area_t=area_t,
        )

    def _update_bg_ema(
        self,
        rgb128: np.ndarray,
        e_cur: np.ndarray,
        obj64: np.ndarray,
        excl64: np.ndarray,
        is_top: bool,
    ) -> None:
        """전경·로봇팔 바깥 픽셀만 RGB와 Stage 0 응답을 함께 EMA 갱신한다 (중복 ONNX 추론 없음)."""
        k = 2 * max(1, self.cfg.fg_dilate_px) + 1
        keep64 = cv2.dilate(obj64.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) | excl64
        keep128 = cv2.resize(
            keep64.astype(np.uint8), (self.cfg.input_size, self.cfg.input_size), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        alpha128 = np.where(keep128, 0.0, self.cfg.bg_alpha)[..., None].astype(np.float32)
        alpha64 = np.where(keep64, 0.0, self.cfg.bg_alpha)[None, :, :].astype(np.float32)
        if is_top and self.bg_top is not None and self.bg_e_top is not None:
            self.bg_top = (1.0 - alpha128) * self.bg_top + alpha128 * rgb128.astype(np.float32)
            self.bg_e_top = (1.0 - alpha64) * self.bg_e_top + alpha64 * e_cur
        elif not is_top and self.bg_side is not None and self.bg_e_side is not None:
            self.bg_side = (1.0 - alpha128) * self.bg_side + alpha128 * rgb128.astype(np.float32)
            self.bg_e_side = (1.0 - alpha64) * self.bg_e_side + alpha64 * e_cur

    # ------------------------------------------------------------------
    # 1-Shot 슬롯 등록 및 추론
    # ------------------------------------------------------------------
    def _recompute_size_envelopes(self) -> None:
        """등록된 모든 유효 컵(`is_cup=True`) 슬롯 통계로부터 크기 포락선을 재계산한다."""
        min_a, max_a, max_w, max_at = 0.0, 0.0, 0.0, 0.0
        for nm in self.class_names:
            if not bool(self.class_meta.get(nm, {}).get("is_cup", False)):
                continue
            st = self.slot_size_stats.get(nm)
            if st is None or len(st) < 4:
                continue
            s_min_a, s_max_a, s_max_w, s_max_at = st[0], st[1], st[2], st[3]
            max_a = max(max_a, s_max_a)
            min_a = s_min_a if min_a <= 0.0 else min(min_a, s_min_a)
            max_w = max(max_w, s_max_w)
            max_at = max(max_at, s_max_at)
        if max_a > 0.0:
            self.max_enrolled_area_side = max_a
            self.min_enrolled_area_side = min_a
            self.max_enrolled_width_side = max_w
            self.max_enrolled_area_top = max_at

    def enroll_class(
        self,
        label: str,
        side_frames_rgb: Sequence[np.ndarray],
        top_frames_rgb: Optional[Sequence[np.ndarray]] = None,
        cup_type: str = "paper_cup",
        is_cup: bool = True,
        is_transparent: bool = False,
        has_lid: Optional[bool] = None,
        replace: bool = False,
    ) -> Dict[str, Any]:
        """소량 예시 프레임으로 새 컵/비컵(`is_cup=False`) 슬롯을 역전파 없이 1-shot 등록한다."""
        if len(side_frames_rgb) == 0:
            raise ValueError(f"'{label}' 등록에 최소 1장 이상의 프레임이 필요합니다.")
        if top_frames_rgb is not None and len(top_frames_rgb) != len(side_frames_rgb):
            raise ValueError("top_frames_rgb 개수는 side_frames_rgb 개수와 같아야 합니다.")

        vecs_orig: List[np.ndarray] = []
        vecs: List[np.ndarray] = []
        rects: List[np.ndarray] = []
        areas_s: List[int] = []
        widths_s: List[int] = []
        heights_s: List[int] = []
        areas_t: List[int] = []
        glosses: List[float] = []
        manifold_es: List[np.ndarray] = []
        manifold_boxes64: List[Optional[Tuple[int, int, int, int]]] = []

        for idx, s_rgb in enumerate(side_frames_rgb):
            t_rgb = None if top_frames_rgb is None else top_frames_rgb[idx]
            harvested_descs: List[Dict[str, Any]] = []
            s128_enr = self._prep_rgb128(s_rgb)
            e_enr, _, _, _ = self._run_stage0_pair(s128_enr, None)
            # 비컵(오답) 1클릭 학습 시 현재 화면에서 컵으로 오탐(is_cup=True) 중인 부분 윈도우(예: 나란히 놓인 콜라캔·우유팩)를
            # 정확히 수확해 not_cup 슬롯에 직접 등록하면 다음 프레임부터 1-NN으로 즉시 차단된다.
            if (not is_cup) and (self.bg_side is None or self.bg_e_side is None) and self.keys:
                hits_hn = self._scan_resonance_candidates(e_enr, max_candidates=4)
                for _, box_hn, _ in hits_hn:
                    ring_hn = self._local_ring_mask_and_bg(s128_enr, e_enr, box_hn)
                    if ring_hn is None:
                        continue
                    obj_hn, ref_hn, cxy_hn, area_hn, lbg_hn, lbe_hn, rc_hn = ring_hn
                    t_hn = self.np_stage0.group_transient(e_enr, lbe_hn)
                    d_hn = self._build_descriptor_from_blob(
                        s128=s128_enr,
                        e_side=e_enr,
                        t_side=t_hn,
                        obj_s=obj_hn,
                        box_s=ref_hn,
                        center_xy=cxy_hn,
                        area_s=area_hn,
                        bg_rgb128=lbg_hn,
                        bg_e64=lbe_hn,
                    )
                    if d_hn.get("vec") is not None:
                        p_hn = self._classify_descriptor_bg_free(d_hn, t0=0.0, ring_contrast=rc_hn, update_debug=False)
                        if p_hn.is_cup:
                            harvested_descs.append(d_hn)

            desc = self.extract_descriptor(s_rgb, t_rgb, update_background=False)
            if not desc["empty"] and desc["vec"] is not None:
                harvested_descs.append(desc)
                bx128 = desc.get("bbox128")
                if bx128 and any(bx128):
                    manifold_boxes64.append((bx128[0] // 2, bx128[1] // 2, bx128[2] // 2, bx128[3] // 2))
                else:
                    manifold_boxes64.append(None)
                manifold_es.append(e_enr)
            elif not is_cup:
                manifold_boxes64.append(None)
                manifold_es.append(e_enr)

            for d_cur in harvested_descs:
                v = d_cur["vec"]
                r260 = d_cur.get("rect_260")
                if r260 is None:
                    r260 = _l2_normalize_np(v[:260])
                vecs_orig.append(v)
                vecs.append(v)
                rects.append(r260)
                if self.cfg.enroll_hflip_aug and d_cur.get("vec_hflip") is not None:
                    vf = d_cur["vec_hflip"]
                    if float(np.dot(v, vf)) < 0.995:
                        vecs.append(vf)
                        rf = d_cur.get("rect_260_hflip")
                        rects.append(_l2_normalize_np(vf[:260]) if rf is None else rf)
                areas_s.append(int(d_cur["area_side"]))
                widths_s.append(int(d_cur["width_side"]))
                heights_s.append(int(d_cur["height_side"]))
                areas_t.append(int(d_cur["area_top"]))
                glosses.append(float(d_cur.get("gloss_score", 0.0)))

        if not vecs:
            raise RuntimeError(f"'{label}' 예시들에서 전경 물체를 찾지 못했습니다. 배경 설정을 확인하세요.")

        # 오답(is_cup=False) 입장 심사 (No-Encroachment Admission Guard):
        # 이미 등록된 진짜 컵 프로토타입과 지나치게 가까운(손 오염·실수 클릭 등) 샷은 컵 영역 침범을 막기 위해 자동 차단한다.
        skipped_encroaching = 0
        if (not is_cup) and self.cfg.neg_encroachment_ceiling < 1.0:
            pos_vqs = [
                self.val_queries[i]
                for i, nm in enumerate(self.class_names)
                if self.class_meta.get(nm, {}).get("is_cup", False) and len(self.val_queries[i]) > 0
            ]
            if pos_vqs:
                pos_mat = np.concatenate(pos_vqs, axis=0)
                ceil = float(self.cfg.neg_encroachment_ceiling)
                kept_vecs: List[np.ndarray] = []
                kept_rects: List[np.ndarray] = []
                max_blocked_sim = 0.0
                for v_c, r_c in zip(vecs, rects):
                    s_pos = float((pos_mat @ v_c).max())
                    if s_pos >= ceil:
                        skipped_encroaching += 1
                        if s_pos > max_blocked_sim:
                            max_blocked_sim = s_pos
                    else:
                        kept_vecs.append(v_c)
                        kept_rects.append(r_c)
                if not kept_vecs:
                    raise RuntimeError(
                        f"현재 물체가 등록된 컵과 너무 유사해(유사도 {max_blocked_sim:.2f} >= {ceil:.2f}) "
                        "오답 등록이 차단되었습니다 (컵 영역 침범 보호)."
                    )
                vecs = kept_vecs
                rects = kept_rects
                kept_orig = [v_o for v_o in vecs_orig if float((pos_mat @ v_o).max()) < ceil]
                if kept_orig:
                    vecs_orig = kept_orig

        q_orig = np.stack(vecs_orig, axis=0).astype(np.float32)
        q_arr = np.stack(vecs, axis=0).astype(np.float32)
        r_arr = np.stack(rects, axis=0).astype(np.float32)
        slot_cap = self.cfg.max_exemplars_per_class if is_cup else self.cfg.max_negative_exemplars
        if not is_cup:
            q_arr, r_arr = _condense_negative_coreset(
                None, None, q_arr, r_arr, max_cap=slot_cap, dedup_cos=self.cfg.neg_dedup_cos
            )
            q_orig, _ = _condense_negative_coreset(
                None, None, q_orig, q_orig[:, :260], max_cap=slot_cap, dedup_cos=self.cfg.neg_dedup_cos
            )
        elif len(q_arr) > slot_cap:
            sel = np.linspace(0, len(q_arr) - 1, slot_cap, dtype=int)
            q_arr = q_arr[sel]
            r_arr = r_arr[sel]

        cur_stats: Tuple[float, ...] = (
            float(min(areas_s)),
            float(max(areas_s)),
            float(max(widths_s)),
            float(max(areas_t)) if any(a > 0 for a in areas_t) else 0.0,
            float(min(widths_s)),
            float(min(heights_s)),
            float(max(heights_s)),
        )
        cur_gloss = (float(np.mean(glosses)), float(max(glosses))) if glosses else (0.0, 0.0)

        # 이미 같은 이름의 슬롯이 있으면 replace=True 시 완전 교체, False 시 원본 쿼리 보존 병합
        if label in self.class_names:
            slot_idx = self.class_names.index(label)
            if replace:
                target_vq = q_arr
                target_orig = q_orig
                target_rq = r_arr
                self.slot_size_stats[label] = cur_stats
                self.slot_gloss_stats[label] = cur_gloss
            else:
                def _merge_preserve_new(old_arr: np.ndarray, new_arr: np.ndarray, cap: int) -> np.ndarray:
                    """상한 초과 시 방금 등록한 최신 예시(new_arr)를 100% 보존하고 기존 구간만 균일 압축한다."""
                    if len(old_arr) + len(new_arr) <= cap:
                        return np.concatenate([old_arr, new_arr], axis=0)
                    keep_new = new_arr[-cap:]
                    rem = cap - len(keep_new)
                    if rem <= 0 or len(old_arr) == 0:
                        return keep_new
                    sel_old = np.linspace(0, len(old_arr) - 1, rem, dtype=int)
                    return np.concatenate([old_arr[sel_old], keep_new], axis=0)

                prev_rq = (
                    self.rect_queries[slot_idx]
                    if slot_idx < len(self.rect_queries)
                    else _l2_normalize_np(self.val_queries[slot_idx][:, :260], axis=-1)
                )
                prev_orig = self.orig_queries[slot_idx] if slot_idx < len(self.orig_queries) else self.val_queries[slot_idx]
                if not is_cup:
                    target_vq, target_rq = _condense_negative_coreset(
                        self.val_queries[slot_idx],
                        prev_rq,
                        q_arr,
                        r_arr,
                        max_cap=slot_cap,
                        dedup_cos=self.cfg.neg_dedup_cos,
                    )
                    target_orig, _ = _condense_negative_coreset(
                        prev_orig,
                        _l2_normalize_np(prev_orig[:, :260], axis=-1),
                        q_orig,
                        _l2_normalize_np(q_orig[:, :260], axis=-1),
                        max_cap=slot_cap,
                        dedup_cos=self.cfg.neg_dedup_cos,
                    )
                else:
                    target_vq = _merge_preserve_new(self.val_queries[slot_idx], q_arr, slot_cap)
                    target_rq = _merge_preserve_new(prev_rq, r_arr, slot_cap)
                    target_orig = _merge_preserve_new(prev_orig, q_orig, slot_cap)
                prev_st = self.slot_size_stats.get(label)
                if prev_st is None or len(prev_st) < 7:
                    self.slot_size_stats[label] = cur_stats
                else:
                    self.slot_size_stats[label] = (
                        min(prev_st[0], cur_stats[0]),
                        max(prev_st[1], cur_stats[1]),
                        max(prev_st[2], cur_stats[2]),
                        max(prev_st[3], cur_stats[3]),
                        min(prev_st[4], cur_stats[4]),
                        min(prev_st[5], cur_stats[5]),
                        max(prev_st[6], cur_stats[6]),
                    )
                prev_gl = self.slot_gloss_stats.get(label)
                if prev_gl is None:
                    self.slot_gloss_stats[label] = cur_gloss
                else:
                    self.slot_gloss_stats[label] = (
                        0.5 * (prev_gl[0] + cur_gloss[0]),
                        max(prev_gl[1], cur_gloss[1]),
                    )
            other_anchors = [a for i, a in enumerate(self.anchors) if i != slot_idx]
            other_sims = [s for i, s in enumerate(self.self_sims) if i != slot_idx]
            other_vqs = [v for i, v in enumerate(self.val_queries) if i != slot_idx]
            key, anchor_mu, self_sim = refine_key_no_encroachment_np(
                raw_key=_l2_normalize_np(target_vq.mean(axis=0)),
                sample_queries=target_vq,
                existing_anchors=other_anchors,
                existing_self_sims=other_sims,
                existing_val_queries=other_vqs,
                loo_queries=target_orig,
            )
            self.keys[slot_idx] = key
            self.anchors[slot_idx] = anchor_mu
            self.self_sims[slot_idx] = self_sim
            self.val_queries[slot_idx] = target_vq
            if slot_idx < len(self.orig_queries):
                self.orig_queries[slot_idx] = target_orig
            else:
                self.orig_queries.append(target_orig)
            if slot_idx < len(self.rect_queries):
                self.rect_queries[slot_idx] = target_rq
            else:
                self.rect_queries.append(target_rq)
            stored_count = len(target_vq)
        else:
            raw_key = _l2_normalize_np(q_arr.mean(axis=0))
            key, anchor_mu, self_sim = refine_key_no_encroachment_np(
                raw_key=raw_key,
                sample_queries=q_arr,
                existing_anchors=self.anchors,
                existing_self_sims=self.self_sims,
                existing_val_queries=self.val_queries,
                loo_queries=q_orig,
            )
            self.class_names.append(label)
            self.keys.append(key)
            self.anchors.append(anchor_mu)
            self.self_sims.append(self_sim)
            self.val_queries.append(q_arr)
            self.orig_queries.append(q_orig)
            self.rect_queries.append(r_arr)
            self.slot_size_stats[label] = cur_stats
            self.slot_gloss_stats[label] = cur_gloss
            stored_count = len(q_arr)

        self.class_meta[label] = {
            "cup_type": cup_type if is_cup else "OTHER_TRASH",
            "is_cup": bool(is_cup),
            "is_transparent": bool(is_transparent) if is_cup else False,
            "has_lid": has_lid if is_cup else None,
        }
        if is_cup:
            self._recompute_size_envelopes()

        if manifold_es:
            self.manifold.enroll_slot(
                label=label,
                e_maps=manifold_es,
                boxes64=manifold_boxes64,
                is_cup=bool(is_cup),
                cup_type=cup_type if is_cup else "OTHER_TRASH",
                has_lid=has_lid if is_cup else None,
                replace=bool(replace),
            )

        self.episodic_trace = np.zeros(len(self.class_names), dtype=np.float32)
        return {
            "label": label,
            "num_samples": stored_count,
            "self_sim": round(self_sim, 4),
            "is_cup": bool(is_cup),
            "max_area_side": max(areas_s),
            "max_width_side": max(widths_s),
            "skipped_encroaching": int(skipped_encroaching),
        }

    @staticmethod
    def _extract_head_grid_vec(mat240: np.ndarray) -> np.ndarray:
        """4x3 Stage 0 공간 격자(`[:240]`)에서 하단 몸통(로고 회전 노이즈, 2~3행)을 배제하고
        상단 뚜껑·빨대 구역(0행 x1.0 + 1행 x0.25)만 추출하는 중심와(Foveated Head) 특징."""
        arr = np.asarray(mat240, dtype=np.float32)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        g = arr[:, :240].reshape(arr.shape[0], 20, 4, 3)
        head = np.concatenate(
            [
                g[:, :, 0, :].reshape(arr.shape[0], -1),
                0.25 * g[:, :, 1, :].reshape(arr.shape[0], -1),
            ],
            axis=1,
        )
        out = _l2_normalize_np(head, axis=-1)
        return out[0] if single else out

    def _disambiguate_lid_by_head(
        self,
        top1_idx: int,
        desc: Dict[str, Any],
        cup_indices: Sequence[int],
    ) -> Tuple[int, Optional[Dict[str, float]]]:
        """이미 컵으로 판정된 후보에 대해 같은 `cup_type`의 뚜껑O/X 쌍이 존재하면,
        몸통 인쇄 로고 회전의 영향을 배제하고 상단 뚜껑·빨대 구역(row 0~1) 중심와 매칭으로 `has_lid`를 최종 확정한다."""
        meta = self.class_meta[self.class_names[top1_idx]]
        if not bool(meta.get("is_cup", False)) or meta.get("has_lid") is None:
            return top1_idx, None
        ctype = str(meta.get("cup_type", ""))
        cur_lid = bool(meta["has_lid"])
        pair_ids = [
            i
            for i in cup_indices
            if i != top1_idx
            and str(self.class_meta[self.class_names[i]].get("cup_type", "")) == ctype
            and self.class_meta[self.class_names[i]].get("has_lid") is not None
            and bool(self.class_meta[self.class_names[i]]["has_lid"]) != cur_lid
        ]
        if not pair_ids:
            return top1_idx, None

        q_vec = desc.get("vec")
        q_rect = desc.get("rect_260")
        if q_vec is None:
            return top1_idx, None
        qh_mask = self._extract_head_grid_vec(q_vec[:240])
        qh_rect = self._extract_head_grid_vec(q_rect[:240]) if q_rect is not None else qh_mask

        cand_ids = [top1_idx] + pair_ids
        head_scores: Dict[int, float] = {}
        for idx in cand_ids:
            vh_m = self._extract_head_grid_vec(self.val_queries[idx][:, :240])
            sm = vh_m @ qh_mask
            s_m = float(0.75 * np.partition(sm, -2)[-2:].max() + 0.25 * np.partition(sm, -2)[-2:].min()) if sm.size >= 2 else float(sm.max())

            rq = (
                self.rect_queries[idx]
                if (idx < len(self.rect_queries) and len(self.rect_queries[idx]) > 0)
                else self.val_queries[idx][:, :260]
            )
            vh_r = self._extract_head_grid_vec(rq[:, :240])
            sr = vh_r @ qh_rect
            s_r = float(0.75 * np.partition(sr, -2)[-2:].max() + 0.25 * np.partition(sr, -2)[-2:].min()) if sr.size >= 2 else float(sr.max())
            head_scores[idx] = 0.65 * s_r + 0.35 * s_m

        best_idx = max(cand_ids, key=lambda i: head_scores[i])
        dbg_scores = {self.class_names[i]: round(head_scores[i], 4) for i in cand_ids}
        if best_idx != top1_idx and head_scores[best_idx] >= head_scores[top1_idx] + 0.015:
            return best_idx, dbg_scores
        return top1_idx, dbg_scores

    def _classify_descriptor(
        self,
        desc: Dict[str, Any],
        t0: float,
        frame_side_rgb: Optional[np.ndarray] = None,
        update_debug: bool = True,
    ) -> CupClassification:
        """단일 물체 특징 딕셔너리에 대해 물리 포락선·광택·이중 서브스페이스 ART 경계도 OOD 판별을 수행한다."""
        if update_debug:
            self.last_debug = {k: v for k, v in desc.items() if k != "vec"}

        is_tiny_noise = (
            self.min_enrolled_area_side > 0.0
            and desc["area_side"] < self.cfg.empty_area_ratio * self.min_enrolled_area_side
        )
        if desc["empty"] or desc["vec"] is None or is_tiny_noise:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return CupClassification(
                status="EMPTY",
                cup_type="EMPTY",
                is_cup=False,
                is_transparent=False,
                has_lid=None,
                confidence=1.0,
                u_geom=1.0,
                margin=1.0,
                center_xy=(64.0, 64.0) if is_tiny_noise else desc["center_xy"],
                bbox=(0, 0, 0, 0) if is_tiny_noise else desc["bbox128"],
                latency_ms=latency_ms,
                backend=self.backend,
                used_fallback=False,
            )

        # 1) 전역 크기 포락선 OOD 게이트: 팝콘통 등 비규격 대형/초소형 물체를 즉시 차단
        size_ood = False
        if self.max_enrolled_area_side > 0.0:
            if desc["area_side"] > self.cfg.area_envelope_scale * self.max_enrolled_area_side:
                size_ood = True
            if desc["width_side"] > self.cfg.width_envelope_scale * self.max_enrolled_width_side:
                size_ood = True
        if self.min_enrolled_area_side > 0.0 and desc["area_side"] < 0.30 * self.min_enrolled_area_side:
            size_ood = True
        if self.max_enrolled_area_top > 0.0 and desc["area_top"] > 0:
            if desc["area_top"] > self.cfg.area_envelope_scale * self.max_enrolled_area_top:
                size_ood = True

        q = desc["vec"]
        # Top-2 예시 안정화(단일 오염 예시로 인한 과민 완화 차단) + 키 유사도 결합
        ex_max_list: List[float] = []
        ex_stab_list: List[float] = []
        for vq in self.val_queries:
            sims = vq @ q
            s_max = float(sims.max())
            ex_max_list.append(s_max)
            if sims.size >= 2:
                top2 = np.partition(sims, -2)[-2:]
                ex_stab_list.append(float(0.75 * top2.max() + 0.25 * top2.min()))
            else:
                ex_stab_list.append(s_max)
        exemplar_scores = np.array(ex_max_list, dtype=np.float32)
        exemplar_stab = np.array(ex_stab_list, dtype=np.float32)
        key_scores = np.stack(self.keys, axis=0) @ q
        scores = (0.85 * exemplar_stab + 0.15 * key_scores).astype(np.float32)

        def _eff_u_thresh(idx: int) -> float:
            class_self_u = max(0.0, 1.0 - float(self.self_sims[idx]))
            return min(
                self.cfg.u_geom_threshold,
                max(
                    self.cfg.u_geom_min_threshold,
                    class_self_u * self.cfg.self_sim_ood_scale + self.cfg.self_sim_ood_margin,
                ),
            )

        cup_indices = [i for i, nm in enumerate(self.class_names) if bool(self.class_meta[nm]["is_cup"])]
        neg_indices = [i for i, nm in enumerate(self.class_names) if not bool(self.class_meta[nm]["is_cup"])]

        # 2) 네거티브 슬롯(is_cup=False) 우선 판정
        # 다양한 이물질이 한 슬롯(not_cup_live 등)에 섞이면 평균 key 점수가 희석되므로
        # 통합 점수(scores)와 순수 1-NN 예시 점수(exemplar_scores)를 함께 비교해 1클릭 오답 차단을 보장한다.
        if neg_indices:
            best_neg_idx = max(neg_indices, key=lambda i: float(exemplar_scores[i]))
            best_neg_score = float(scores[best_neg_idx])
            best_neg_ex = float(exemplar_scores[best_neg_idx])
            if not cup_indices:
                neg_u = float(max(0.0, 1.0 - best_neg_ex))
                if update_debug:
                    self.last_debug["top1_label"] = self.class_names[best_neg_idx]
                    self.last_debug["matched_negative"] = self.class_names[best_neg_idx]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return CupClassification(
                    status="OTHER_TRASH",
                    cup_type="OTHER_TRASH",
                    is_cup=False,
                    is_transparent=False,
                    has_lid=None,
                    confidence=round(best_neg_ex, 4),
                    u_geom=round(neg_u, 4),
                    margin=1.0,
                    center_xy=desc["center_xy"],
                    bbox=desc["bbox128"],
                    latency_ms=latency_ms,
                    backend=self.backend,
                    used_fallback=False,
                )
            best_cup_raw_idx = max(cup_indices, key=lambda i: float(scores[i]))
            best_cup_raw_score = float(scores[best_cup_raw_idx])
            best_cup_raw_ex = float(exemplar_scores[best_cup_raw_idx])
            best_cup_raw_u = float(max(0.0, 1.0 - best_cup_raw_ex))
            neg_beats_score = best_neg_score > best_cup_raw_score
            neg_beats_ex = best_neg_ex >= best_cup_raw_ex + self.cfg.negative_slot_margin
            if neg_beats_score or neg_beats_ex:
                clear_neg_win = (
                    size_ood
                    or neg_beats_ex
                    or best_neg_score >= best_cup_raw_score + self.cfg.negative_slot_margin
                    or best_cup_raw_u >= _eff_u_thresh(best_cup_raw_idx)
                )
                if clear_neg_win:
                    neg_u = float(max(0.0, 1.0 - best_neg_ex))
                    neg_margin = max(0.0, max(best_neg_score - best_cup_raw_score, best_neg_ex - best_cup_raw_ex))
                    if update_debug:
                        self.last_debug["top1_label"] = self.class_names[best_neg_idx]
                        self.last_debug["matched_negative"] = self.class_names[best_neg_idx]
                        self.last_debug["u_geom"] = round(neg_u, 4)
                        self.last_debug["margin"] = round(neg_margin, 4)
                    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    return CupClassification(
                        status="OTHER_TRASH",
                        cup_type="OTHER_TRASH",
                        is_cup=False,
                        is_transparent=False,
                        has_lid=None,
                        confidence=round(best_neg_ex, 4),
                        u_geom=round(neg_u, 4),
                        margin=round(neg_margin, 4),
                        center_xy=desc["center_xy"],
                        bbox=desc["bbox128"],
                        latency_ms=latency_ms,
                        backend=self.backend,
                        used_fallback=False,
                    )

        # 3) 유효 컵 후보 간 순위 산정 + 안전한 범위 내 CMC
        cup_order = sorted(cup_indices, key=lambda i: float(scores[i]), reverse=True)
        cup_scores = {i: float(scores[i]) for i in cup_order}
        if len(cup_order) >= 2 and (cup_scores[cup_order[0]] - cup_scores[cup_order[1]]) < 0.08:
            m = min(3, len(cup_order))
            top_ids = cup_order[:m]
            cand_anchors = np.stack([self.anchors[i] for i in top_ids], axis=0)
            mu_common = cand_anchors.mean(axis=0)
            diffs = [self.anchors[i] - mu_common for i in top_ids]
            if min(float(np.linalg.norm(d)) for d in diffs) > 0.08:
                q_cmc = _l2_normalize_np(q - mu_common)
                cmc_scores = {
                    c_idx: cup_scores[c_idx] + 0.05 * float(np.dot(q_cmc, _l2_normalize_np(d)))
                    for c_idx, d in zip(top_ids, diffs)
                }
                top_ids_sorted = sorted(top_ids, key=lambda i: cmc_scores[i], reverse=True)
                cup_order = top_ids_sorted + cup_order[m:]
                cup_scores.update(cmc_scores)

        top1_idx = cup_order[0]
        top1_score = float(cup_scores[top1_idx])
        top2_score = float(cup_scores[cup_order[1]]) if len(cup_order) >= 2 else -1.0
        margin = max(0.0, top1_score - top2_score) if len(cup_order) >= 2 else 1.0
        u_geom = float(max(0.0, 1.0 - float(exemplar_scores[top1_idx])))

        selected_label = self.class_names[top1_idx]
        meta = self.class_meta[selected_label]

        # 4a) 슬롯별 절대 좌표 크기 포락선 검사 (작은 캔·컵이 큰 영화관 종이컵 슬롯 통과 차단)
        slot_st = self.slot_size_stats.get(selected_label)
        if slot_st is not None and len(slot_st) >= 4:
            s_min_a, s_max_a, s_max_w = slot_st[0], slot_st[1], slot_st[2]
            if s_min_a > 0.0 and desc["area_side"] < self.cfg.slot_min_area_ratio * s_min_a:
                size_ood = True
            if s_max_a > 0.0 and desc["area_side"] > self.cfg.area_envelope_scale * s_max_a:
                size_ood = True
            if s_max_w > 0.0 and desc["width_side"] > self.cfg.width_envelope_scale * s_max_w:
                size_ood = True
            if len(slot_st) >= 7:
                s_min_w, s_min_h, s_max_h = slot_st[4], slot_st[5], slot_st[6]
                if s_min_w > 0.0 and desc["width_side"] < self.cfg.slot_min_width_ratio * s_min_w:
                    size_ood = True
                if s_min_h > 0.0 and desc["height_side"] < self.cfg.slot_min_height_ratio * s_min_h:
                    size_ood = True
                if s_max_h > 0.0 and desc["height_side"] > self.cfg.slot_max_height_ratio * s_max_h:
                    size_ood = True

        # 4b) 이중 서브스페이스 ART 경계도(Vigilance): 실루엣+불투명도·뚜껑(260:284) 별도 검증
        q_shape = _l2_normalize_np(q[260:284])
        vq_shape = _l2_normalize_np(self.val_queries[top1_idx][:, 260:284], axis=-1)
        u_shape = float(max(0.0, 1.0 - float((vq_shape @ q_shape).max())))
        shape_ood = u_shape >= self.cfg.shape_u_threshold

        # 4c) V4 표면 광택(Specular Gloss) 게이트: 무광 종이컵 슬롯에 유광 금속 캔·텀블러 차단
        # 단일 오염 프레임의 max_gl 이상치에 흔들리지 않도록 mean_gl 기반 견고 상한을 함께 적용한다.
        gloss_ood = False
        gloss_val = float(desc.get("gloss_score", 0.0))
        if not bool(meta.get("is_transparent", False)) and selected_label in self.slot_gloss_stats:
            mean_gl, max_gl = self.slot_gloss_stats[selected_label]
            robust_gl = min(max_gl, mean_gl * 2.5 + 0.03)
            gl_limit = max(robust_gl + self.cfg.gloss_ood_delta, robust_gl * self.cfg.gloss_ood_scale)
            if gloss_val > gl_limit:
                gloss_ood = True

        eff_u_thresh = _eff_u_thresh(top1_idx)
        if update_debug:
            self.last_debug["top1_label"] = selected_label
            self.last_debug["u_geom"] = round(u_geom, 4)
            self.last_debug["u_shape"] = round(u_shape, 4)
            self.last_debug["margin"] = round(margin, 4)
            self.last_debug["eff_u_thresh"] = round(eff_u_thresh, 4)
            self.last_debug["size_ood"] = bool(size_ood)
            self.last_debug["shape_ood"] = bool(shape_ood)
            self.last_debug["gloss_ood"] = bool(gloss_ood)

        if size_ood or shape_ood or gloss_ood or u_geom >= eff_u_thresh:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return CupClassification(
                status="OTHER_TRASH",
                cup_type="OTHER_TRASH",
                is_cup=False,
                is_transparent=False,
                has_lid=None,
                confidence=round(float(exemplar_scores[top1_idx]), 4),
                u_geom=round(max(u_geom, 0.5 if (size_ood or gloss_ood) else u_geom), 4),
                margin=round(margin, 4),
                center_xy=desc["center_xy"],
                bbox=desc["bbox128"],
                latency_ms=latency_ms,
                backend=self.backend,
                used_fallback=False,
            )

        # 중심와 상단 뚜껑·빨대 구역(row 0~1) 재판정: 컵 몸통 로고 회전에 흔들리지 않고 뚜껑 O/X 확정
        lid_idx, head_dbg = self._disambiguate_lid_by_head(top1_idx, desc, cup_indices)
        if lid_idx != top1_idx:
            u_geom_new = float(max(0.0, 1.0 - float(exemplar_scores[lid_idx])))
            if u_geom_new < eff_u_thresh:
                top1_idx = lid_idx
                selected_label = self.class_names[top1_idx]
                meta = self.class_meta[selected_label]
                u_geom = u_geom_new
                if update_debug:
                    self.last_debug["top1_label"] = selected_label
                    self.last_debug["lid_fovea_flipped"] = True
        if update_debug and head_dbg is not None:
            self.last_debug["lid_head_scores"] = head_dbg

        used_fallback = False
        if (
            frame_side_rgb is not None
            and self.cfg.enable_resnet_fallback
            and self._fallback_router is not None
            and margin < self.cfg.fallback_margin_threshold
        ):
            fb_bgr = cv2.cvtColor(frame_side_rgb, cv2.COLOR_RGB2BGR)
            fb_pred = self._fallback_router.predict(fb_bgr)
            used_fallback = True
            if not fb_pred.is_cup:
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return CupClassification(
                    status="OTHER_TRASH",
                    cup_type="OTHER_TRASH",
                    is_cup=False,
                    is_transparent=False,
                    has_lid=None,
                    confidence=fb_pred.confidence,
                    u_geom=fb_pred.u_geom,
                    margin=fb_pred.margin,
                    center_xy=desc["center_xy"],
                    bbox=desc["bbox128"],
                    latency_ms=latency_ms,
                    backend=f"{self.backend}+resnet_fallback",
                    used_fallback=True,
                )

        if len(self.episodic_trace) == len(self.class_names):
            self.episodic_trace[top1_idx] = 1.0
        self.prev_selected = top1_idx

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return CupClassification(
            status=selected_label,
            cup_type=str(meta["cup_type"]),
            is_cup=bool(meta["is_cup"]),
            is_transparent=bool(meta["is_transparent"]),
            has_lid=meta["has_lid"],
            confidence=round(float(exemplar_scores[top1_idx]), 4),
            u_geom=round(u_geom, 4),
            margin=round(margin, 4),
            center_xy=desc["center_xy"],
            bbox=desc["bbox128"],
            latency_ms=latency_ms,
            backend=self.backend,
            used_fallback=used_fallback,
        )

    # ------------------------------------------------------------------
    # 배경 무관 Object-Centric Resonance (Stage 0 적분 영상 + 국소 테두리 링)
    # ------------------------------------------------------------------
    def _scan_resonance_candidates(
        self,
        e_side: np.ndarray,
        max_candidates: int = 6,
    ) -> List[Tuple[float, Tuple[int, int, int, int], int]]:
        """배경 차분 없이 Stage 0 20채널 적분 영상으로 등록 컵(260D Coarse)과 직접 공명하는 후보 박스를 찾는다."""
        cup_indices = [i for i, nm in enumerate(self.class_names) if bool(self.class_meta[nm]["is_cup"])]
        if not cup_indices:
            return []

        # 1) 등록된 컵 슬롯의 260D 사각형(unmasked) Coarse 템플릿 행렬 구성 + 3단계 다중 스케일 창(0.85x, 1.0x, 1.15x)
        t_rows: List[np.ndarray] = []
        t_slot_ids: List[int] = []
        win_sizes_raw: List[Tuple[int, int]] = []
        for idx in cup_indices:
            nm = self.class_names[idx]
            if idx < len(self.rect_queries) and len(self.rect_queries[idx]) > 0:
                rq260 = self.rect_queries[idx]
            else:
                rq260 = _l2_normalize_np(self.val_queries[idx][:, :260], axis=-1)
            # 속도 절감을 위해 슬롯당 최대 6개 대표 프로토타입만 Coarse 스캔에 사용
            if len(rq260) > 6:
                sel = np.linspace(0, len(rq260) - 1, 6, dtype=int)
                rq260 = rq260[sel]
            t_rows.append(rq260)
            t_slot_ids.extend([idx] * len(rq260))

            st = self.slot_size_stats.get(nm)
            if st is not None and len(st) >= 7:
                w_nom = int(round(0.5 * (st[4] + st[2])))
                h_nom = int(round(0.5 * (st[5] + st[6])))
            elif st is not None and len(st) >= 3:
                # 구형 4-tuple 뱅크(min_a, max_a, max_w, max_at)에서 면적/폭 기반으로 실제 컵 높이를 정밀 추정
                w_nom = max(8, int(round(0.92 * st[2])))
                h_est = int(round(st[1] / max(0.80 * float(w_nom), 1.0)))
                h_nom = int(np.clip(h_est, int(round(w_nom * 0.90)), int(round(w_nom * 1.45))))
            else:
                w_nom, h_nom = 22, 34
            max_w_lim = int(round(self.cfg.width_envelope_scale * st[2])) if (st is not None and len(st) >= 3 and st[2] > 0) else 58
            max_a_lim = int(round(self.cfg.area_envelope_scale * st[1] * 1.15)) if (st is not None and len(st) >= 2 and st[1] > 0) else 3400
            for sc in (1.0, 0.85, 1.15):
                ws = int(np.clip(round(w_nom * sc), 8, min(58, max_w_lim)))
                hs = int(np.clip(round(h_nom * sc), 10, 60))
                if ws * hs > max_a_lim and sc > 1.0:
                    hs = max(10, min(hs, max_a_lim // max(ws, 1)))
                win_sizes_raw.append((ws, hs, 0.015 if sc == 1.0 else 0.0))

        # 중복되는 (w, h) 창 크기 통합 (±3셀 이내는 하나로 병합해 10ms 내외 실시간 속도 유지)
        win_sizes: List[Tuple[int, int, float]] = []
        for w, h, bonus in win_sizes_raw:
            if not any(abs(w - ww) <= 3 and abs(h - hh) <= 3 for ww, hh, _ in win_sizes):
                win_sizes.append((w, h, bonus))

        t_mat = np.concatenate(t_rows, axis=0).astype(np.float32)  # (M, 260)
        slot_id_arr = np.array(t_slot_ids, dtype=np.int32)

        # 2) Stage 0 20채널 2D 적분 영상 (O(1) 박스 풀링)
        e_w = e_side.astype(np.float32, copy=True)
        e_w[12:16] *= float(self.cfg.color_weight)
        ii = np.zeros((20, 65, 65), dtype=np.float32)
        ii[:, 1:, 1:] = np.cumsum(np.cumsum(e_w, axis=1), axis=2)

        raw_hits: List[Tuple[float, Tuple[int, int, int, int], int]] = []
        thresh = float(self.cfg.bg_free_coarse_thresh)

        for w, h, sc_bonus in win_sizes:
            ys = np.arange(0, 64 - h + 1, 2, dtype=np.int32)
            xs = np.arange(0, 64 - w + 1, 2, dtype=np.int32)
            if ys.size == 0 or xs.size == 0:
                continue
            ny, nx = int(ys.size), int(xs.size)
            grid = np.empty((20, 4, 3, ny, nx), dtype=np.float32)
            for iy in range(4):
                dy0 = (iy * h) // 4
                dy1 = max(dy0 + 1, ((iy + 1) * h) // 4)
                y0 = ys + dy0
                y1 = ys + dy1
                for ix in range(3):
                    dx0 = (ix * w) // 3
                    dx1 = max(dx0 + 1, ((ix + 1) * w) // 3)
                    x0 = xs + dx0
                    x1 = xs + dx1
                    area = float((dy1 - dy0) * (dx1 - dx0))
                    grid[:, iy, ix] = (
                        ii[:, y1[:, None], x1[None, :]]
                        - ii[:, y0[:, None], x1[None, :]]
                        - ii[:, y1[:, None], x0[None, :]]
                        + ii[:, y0[:, None], x0[None, :]]
                    ) / area

            ch_m = grid.mean(axis=(1, 2))  # (20, ny, nx)
            grid_c = (grid - ch_m[:, None, None, :, :]).reshape(240, -1)
            ch_p = (ch_m - ch_m.mean(axis=0, keepdims=True)).reshape(20, -1)
            v_sp = grid_c / np.maximum(np.linalg.norm(grid_c, axis=0, keepdims=True), 1e-8)
            v_ch = ch_p / np.maximum(np.linalg.norm(ch_p, axis=0, keepdims=True), 1e-8)
            q260 = np.concatenate([0.95 * v_sp, 0.65 * v_ch], axis=0)
            q260 /= np.maximum(np.linalg.norm(q260, axis=0, keepdims=True), 1e-8)

            sims = t_mat @ q260  # (M, N)
            best_m = np.argmax(sims, axis=0)
            best_s = sims[best_m, np.arange(sims.shape[1])]

            keep_idx = np.nonzero(best_s >= thresh)[0]
            if keep_idx.size == 0:
                continue
            # 상위 24개만 추려 정렬
            if keep_idx.size > 24:
                top_sub = np.argpartition(best_s[keep_idx], -24)[-24:]
                keep_idx = keep_idx[top_sub]
            for flat_i in keep_idx:
                gy = int(flat_i) // nx
                gx = int(flat_i) % nx
                u0 = int(xs[gx])
                v0 = int(ys[gy])
                u1 = min(63, u0 + w - 1)
                v1 = min(63, v0 + h - 1)
                raw_hits.append((float(best_s[flat_i]) + sc_bonus, (u0, v0, u1, v1), int(slot_id_arr[best_m[flat_i]])))

        if not raw_hits:
            return []
        raw_hits.sort(key=lambda item: item[0], reverse=True)
        picked: List[Tuple[float, Tuple[int, int, int, int], int]] = []
        for sim_v, box, s_id in raw_hits:
            if any(_bbox_iou(box, p_box) >= 0.55 for _, p_box, _ in picked):
                continue
            picked.append((sim_v, box, s_id))
            if len(picked) >= max_candidates:
                break
        return picked

    def _local_ring_mask_and_bg(
        self,
        s128: np.ndarray,
        e_side: np.ndarray,
        box_s: Tuple[int, int, int, int],
    ) -> Optional[
        Tuple[
            np.ndarray,
            Tuple[int, int, int, int],
            Tuple[float, float],
            int,
            np.ndarray,
            np.ndarray,
            float,
        ]
    ]:
        """후보 박스 바깥 국소 테두리 링(Center-Surround)을 즉석 배경으로 삼아 배경 기억 없이 객체 마스크와 대비를 추출한다."""
        u0, v0, u1, v1 = box_s
        u0, v0 = max(0, int(u0)), max(0, int(v0))
        u1, v1 = min(63, int(u1)), min(63, int(v1))
        w = u1 - u0 + 1
        h = v1 - v0 + 1
        if w < 5 or h < 5:
            return None

        cur64 = cv2.resize(s128, (64, 64), interpolation=cv2.INTER_AREA)
        pad_x = 4
        pad_y = 3

        # 전체 테두리 링 폴백 통계
        ring_mask = np.zeros((64, 64), dtype=bool)
        ry0, ry1 = max(0, v0 - pad_y), min(63, v1 + pad_y)
        rx0, rx1 = max(0, u0 - pad_x), min(63, u1 + pad_x)
        ring_mask[ry0 : ry1 + 1, rx0 : rx1 + 1] = True
        ring_mask[v0 : v1 + 1, u0 : u1 + 1] = False
        if not ring_mask.any():
            return None

        fallback_rgb = np.median(cur64[ring_mask], axis=0).astype(np.float32)
        fallback_e = np.median(e_side[:, ring_mask], axis=1).astype(np.float32)

        cur_box = cur64[v0 : v1 + 1, u0 : u1 + 1]
        e_box = e_side[:, v0 : v1 + 1, u0 : u1 + 1]
        l0, l1 = max(0, u0 - pad_x), u0
        r0, r1 = u1 + 1, min(64, u1 + 1 + pad_x)

        def _side_diff(bg_rgb_row: np.ndarray, bg_e_row: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            bg_u8 = np.broadcast_to(np.clip(bg_rgb_row, 0, 255).astype(np.uint8), cur_box.shape)
            dr = shadow_free_diff(cur_box, bg_u8)
            ds = (np.abs(e_box - bg_e_row) / self.np_stage0.sigma_ch).mean(axis=0)
            return dr, ds

        # 양측 최근접 배경 억제(Bilateral Surround Inhibition):
        # 좌(회색 책상)·우(파란 장비)가 서로 다른 이질 배경일 때 단일 중앙값으로 뭉개면 양쪽 배경이 마스크에 침입하므로,
        # 각 픽셀을 좌측 링과 우측 링 각각에 비교해 더 가까운 쪽(min)을 즉석 배경으로 삼아 이질 배경 침입을 원천 차단한다.
        candidates_d: List[Tuple[np.ndarray, np.ndarray]] = []
        bg_rgb_list: List[np.ndarray] = []
        bg_e_list: List[np.ndarray] = []
        if l1 > l0:
            lr = np.median(cur64[v0 : v1 + 1, l0:l1], axis=1, keepdims=True).astype(np.float32)
            le = np.median(e_side[:, v0 : v1 + 1, l0:l1], axis=2, keepdims=True).astype(np.float32)
            candidates_d.append(_side_diff(lr, le))
            bg_rgb_list.append(lr)
            bg_e_list.append(le)
        if r1 > r0:
            rr = np.median(cur64[v0 : v1 + 1, r0:r1], axis=1, keepdims=True).astype(np.float32)
            re = np.median(e_side[:, v0 : v1 + 1, r0:r1], axis=2, keepdims=True).astype(np.float32)
            candidates_d.append(_side_diff(rr, re))
            bg_rgb_list.append(rr)
            bg_e_list.append(re)

        loc_bg_rgb64 = cur64.astype(np.float32).copy()
        loc_bg_e64 = e_side.astype(np.float32).copy()
        if len(candidates_d) == 2:
            (dr0, ds0), (dr1, ds1) = candidates_d
            sc0 = 0.55 * ds0 + 0.45 * (dr0 / 20.0)
            sc1 = 0.55 * ds1 + 0.45 * (dr1 / 20.0)
            use1 = sc1 < sc0
            score_map = np.where(use1, sc1, sc0).astype(np.float32)
            d_rgb = np.where(use1, dr1, dr0).astype(np.float32)
            d_s0 = np.where(use1, ds1, ds0).astype(np.float32)
            loc_bg_rgb64[v0 : v1 + 1, u0 : u1 + 1] = np.where(use1[..., None], bg_rgb_list[1], bg_rgb_list[0])
            loc_bg_e64[:, v0 : v1 + 1, u0 : u1 + 1] = np.where(use1[None, ...], bg_e_list[1], bg_e_list[0])
        elif len(candidates_d) == 1:
            d_rgb, d_s0 = candidates_d[0]
            score_map = (0.55 * d_s0 + 0.45 * (d_rgb / 20.0)).astype(np.float32)
            loc_bg_rgb64[v0 : v1 + 1, u0 : u1 + 1] = bg_rgb_list[0]
            loc_bg_e64[:, v0 : v1 + 1, u0 : u1 + 1] = bg_e_list[0]
        else:
            d_rgb, d_s0 = _side_diff(fallback_rgb[None, None, :], fallback_e[:, None, None])
            score_map = (0.55 * d_s0 + 0.45 * (d_rgb / 20.0)).astype(np.float32)
            loc_bg_rgb64[v0 : v1 + 1, u0 : u1 + 1] = fallback_rgb
            loc_bg_e64[:, v0 : v1 + 1, u0 : u1 + 1] = fallback_e[:, None, None]

        box_p75 = float(np.percentile(score_map, 75))
        # 하단 몸통 중앙부 vs 좌/우 링 대비: 팝콘통 등 대형 물체 내부 부분 크롭 차단
        w_m0, w_m1 = max(0, w // 5), max(w // 5 + 1, w - w // 5)
        wall_slice = score_map[h // 2 :, w_m0:w_m1]
        wall_c = float(np.percentile(wall_slice, 60)) if wall_slice.size > 0 else box_p75
        ring_contrast = min(box_p75, 1.35 * wall_c)

        peak = float(np.percentile(score_map, 95))
        if peak < 0.12:
            return None
        # 상한(2.0)을 두어 고대비 빨간 컵 몸통 때문에 흰 뚜껑이 잘리는 현상과 과도한 배경 침입을 동시 방지
        thr = min(2.0, max(0.12, 0.22 * peak))
        m_box = (score_map >= thr) & ((d_s0 >= 0.16) | (d_rgb >= 6.0))
        m_open = cv2.morphologyEx(m_box.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        if not m_open.any():
            m_open = m_box.astype(np.uint8)
        n_cc, lab_cc, stats_cc, _ = cv2.connectedComponentsWithStats(m_open, connectivity=8)
        if n_cc <= 1:
            return None
        best_j = max(range(1, n_cc), key=lambda j: int(stats_cc[j, cv2.CC_STAT_AREA]))
        if int(stats_cc[best_j, cv2.CC_STAT_AREA]) < self.cfg.min_fg_area_s0:
            return None
        blob_box = lab_cc == best_j
        # 흰 배경 위 흰 로고·뚜껑 때문에 수직 분리된 동일 컵 조각(주 몸통과 수평 정렬된 경우만) 통합
        _, bx = np.nonzero(blob_box)
        bx0, bx1 = max(0, int(bx.min()) - 4), min(w - 1, int(bx.max()) + 4)
        for j in range(1, n_cc):
            if j == best_j or int(stats_cc[j, cv2.CC_STAT_AREA]) < 12:
                continue
            jx = int(stats_cc[j, cv2.CC_STAT_LEFT]) + int(stats_cc[j, cv2.CC_STAT_WIDTH]) // 2
            if bx0 <= jx <= bx1:
                blob_box |= lab_cc == j
        # 몸통 내부 구멍 수평 채움(흰 배경 위 컵 내부 흰 캐릭터 구멍 방지) 후 상단 얇은 빨대·돌출부 복원
        near_box = cv2.dilate(blob_box.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        full_box = _fill_row_spans(blob_box) | (m_box & near_box)
        obj_s = np.zeros((64, 64), dtype=bool)
        obj_s[v0 : v1 + 1, u0 : u1 + 1] = full_box

        filled_area = int(obj_s.sum())
        ys, xs = np.nonzero(obj_s)
        if ys.size == 0:
            return None
        rv0, rv1 = int(ys.min()), int(ys.max())
        ru0, ru1 = int(xs.min()), int(xs.max())
        wts = score_map[ys - v0, xs - u0] + 1e-4
        cx = float(np.sum(wts * (xs + 0.5)) / np.sum(wts)) * 2.0
        cy = float(np.sum(wts * (ys + 0.5)) / np.sum(wts)) * 2.0
        loc_bg_rgb128 = cv2.resize(
            loc_bg_rgb64, (self.cfg.input_size, self.cfg.input_size), interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)
        return obj_s, (ru0, rv0, ru1, rv1), (round(cx, 2), round(cy, 2)), filled_area, loc_bg_rgb128, loc_bg_e64, ring_contrast

    def _classify_descriptor_bg_free(
        self,
        desc: Dict[str, Any],
        t0: float,
        ring_contrast: float,
        update_debug: bool = True,
    ) -> CupClassification:
        """배경 독립 272D 서브스페이스(0:272 = 공간격자+색/채널+실루엣) + 물리 포락선·광택·네거티브 경쟁으로 컵을 검증한다."""
        empty_res = lambda: CupClassification(
            status="EMPTY",
            cup_type="EMPTY",
            is_cup=False,
            is_transparent=False,
            has_lid=None,
            confidence=1.0,
            u_geom=1.0,
            margin=1.0,
            center_xy=(64.0, 64.0),
            bbox=(0, 0, 0, 0),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            backend=f"{self.backend}+bg_free",
            used_fallback=False,
        )

        if desc["empty"] or desc["vec"] is None or ring_contrast < self.cfg.bg_free_ring_contrast_min:
            return empty_res()

        cup_indices = [i for i, nm in enumerate(self.class_names) if bool(self.class_meta[nm]["is_cup"])]
        neg_indices = [i for i, nm in enumerate(self.class_names) if not bool(self.class_meta[nm]["is_cup"])]
        if not cup_indices:
            return empty_res()

        q272 = _l2_normalize_np(desc["vec"][:272])
        q_rect = desc.get("rect_260")
        if q_rect is None:
            q_rect = _l2_normalize_np(desc["vec"][:260])
        ex_max: List[float] = []
        ex_stab: List[float] = []
        key_s: List[float] = []
        for idx, vq in enumerate(self.val_queries):
            vq272 = _l2_normalize_np(vq[:, :272], axis=-1)
            sims_m = vq272 @ q272
            rq260 = (
                self.rect_queries[idx]
                if idx < len(self.rect_queries) and len(self.rect_queries[idx]) > 0
                else _l2_normalize_np(vq[:, :260], axis=-1)
            )
            sims_r = rq260 @ q_rect
            s_max_m = float(sims_m.max())
            s_max_r = float(sims_r.max())
            # 마스크 풀링(272D)과 사각형 풀링(rect_260) 중 더 안정적인 공명 점수 결합
            s_max = max(s_max_m, 0.96 * s_max_r)
            ex_max.append(s_max)
            if sims_m.size >= 2:
                top2_m = np.partition(sims_m, -2)[-2:]
                stab_m = float(0.75 * top2_m.max() + 0.25 * top2_m.min())
            else:
                stab_m = s_max_m
            if sims_r.size >= 2:
                top2_r = np.partition(sims_r, -2)[-2:]
                stab_r = float(0.75 * top2_r.max() + 0.25 * top2_r.min())
            else:
                stab_r = s_max_r
            ex_stab.append(max(stab_m, 0.96 * stab_r))
            k272 = _l2_normalize_np(self.keys[idx][:272])
            key_s.append(float(np.dot(k272, q272)))
        scores = 0.85 * np.array(ex_stab, dtype=np.float32) + 0.15 * np.array(key_s, dtype=np.float32)

        cup_order = sorted(cup_indices, key=lambda i: float(scores[i]), reverse=True)
        cup_scores = {i: float(scores[i]) for i in cup_order}
        best_cup_raw_idx = cup_order[0]
        best_cup_raw_score = float(scores[best_cup_raw_idx])
        best_cup_raw_ex = float(ex_max[best_cup_raw_idx])

        # 네거티브 슬롯 우선 기각 (보로노이 경계 침범 방지를 위해 순수 1-NN 경쟁에 +0.01 진짜 컵 보호 마진 적용)
        if neg_indices:
            best_neg_idx = max(neg_indices, key=lambda i: float(ex_max[i]))
            neg_nm = self.class_names[best_neg_idx]
            req_margin = self.cfg.negative_slot_margin
            if (
                float(ex_max[best_neg_idx]) >= best_cup_raw_ex + 0.01
                or float(scores[best_neg_idx]) >= best_cup_raw_score + req_margin
            ):
                neg_ex_val = float(ex_max[best_neg_idx])
                if update_debug:
                    self.last_debug = {k: v for k, v in desc.items() if k != "vec"}
                    self.last_debug["top1_label"] = neg_nm
                    self.last_debug["matched_negative"] = neg_nm
                    self.last_debug["neg_ex_sim"] = round(neg_ex_val, 4)
                if neg_ex_val >= 0.72 and ring_contrast >= 0.30:
                    return CupClassification(
                        status="OTHER_TRASH",
                        cup_type="OTHER_TRASH",
                        is_cup=False,
                        is_transparent=False,
                        has_lid=None,
                        confidence=round(neg_ex_val, 4),
                        u_geom=round(max(0.0, 1.0 - neg_ex_val), 4),
                        margin=round(max(0.0, neg_ex_val - best_cup_raw_ex), 4),
                        center_xy=desc["center_xy"],
                        bbox=desc["bbox128"],
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                        backend=f"{self.backend}+bg_free",
                        used_fallback=False,
                    )
                return empty_res()

        # CMC (Common-Mode Cancellation): 빨간 몸통을 공유하는 뚜껑O vs 뚜껑X 컵이 근소차(<=0.10)일 때
        # 공통 몸통 성분을 소거하고 상단 뚜껑·빨대 차이 축을 증폭해 깜빡임(헷갈림)을 해소한다.
        if len(cup_order) >= 2 and (cup_scores[cup_order[0]] - cup_scores[cup_order[1]]) < 0.10:
            # 1등과 실제로 0.10 이내로 근접한(진짜 헷갈리는) 후보들끼리만 공통 성분을 소거한다
            # (점수가 한참 낮은 3등 투명컵 등이 평균을 오염시키지 않도록 방지)
            top_ids = [i for i in cup_order[:3] if (cup_scores[cup_order[0]] - cup_scores[i]) < 0.10]
            # 1) 272D(마스크+실루엣) CMC + 2) rect_260(사각형 전체 — 상단 뚜껑·빨대 보존) CMC 동시 반영
            anc272 = [_l2_normalize_np(self.anchors[i][:272]) for i in top_ids]
            mu272 = np.mean(anc272, axis=0)
            diffs272 = [a - mu272 for a in anc272]

            anc_r = [
                _l2_normalize_np(
                    self.rect_queries[i].mean(axis=0)
                    if (i < len(self.rect_queries) and len(self.rect_queries[i]) > 0)
                    else self.anchors[i][:260]
                )
                for i in top_ids
            ]
            mu_r = np.mean(anc_r, axis=0)
            diffs_r = [a - mu_r for a in anc_r]

            cmc_scores = dict(cup_scores)
            if min(float(np.linalg.norm(d)) for d in diffs272) > 0.05:
                q_c272 = _l2_normalize_np(q272 - mu272)
                for c_idx, d in zip(top_ids, diffs272):
                    cmc_scores[c_idx] += 0.06 * float(np.dot(q_c272, _l2_normalize_np(d)))
            if min(float(np.linalg.norm(d)) for d in diffs_r) > 0.05:
                q_cr = _l2_normalize_np(q_rect - mu_r)
                for c_idx, d in zip(top_ids, diffs_r):
                    cmc_scores[c_idx] += 0.08 * float(np.dot(q_cr, _l2_normalize_np(d)))
            top_ids_sorted = sorted(top_ids, key=lambda i: cmc_scores[i], reverse=True)
            cup_order = top_ids_sorted + [i for i in cup_order if i not in top_ids]
            cup_scores.update(cmc_scores)

        top1_idx = cup_order[0]
        top1_score = float(cup_scores[top1_idx])
        top2_score = float(cup_scores[cup_order[1]]) if len(cup_order) >= 2 else -1.0
        margin = max(0.0, top1_score - top2_score) if len(cup_order) >= 2 else 1.0
        u_geom = float(max(0.0, 1.0 - float(ex_max[top1_idx])))

        selected_label = self.class_names[top1_idx]
        meta = self.class_meta[selected_label]

        # 슬롯별 크기 포락선 검사
        size_ood = False
        slot_st = self.slot_size_stats.get(selected_label)
        if slot_st is not None and len(slot_st) >= 4:
            s_min_a, s_max_a, s_max_w = slot_st[0], slot_st[1], slot_st[2]
            if s_min_a > 0.0 and desc["area_side"] < self.cfg.slot_min_area_ratio * s_min_a:
                size_ood = True
            if s_max_a > 0.0 and desc["area_side"] > self.cfg.area_envelope_scale * s_max_a:
                size_ood = True
            if s_max_w > 0.0 and desc["width_side"] > self.cfg.width_envelope_scale * s_max_w:
                size_ood = True
            if len(slot_st) >= 7:
                s_min_w, s_min_h, s_max_h = slot_st[4], slot_st[5], slot_st[6]
                if s_min_w > 0.0 and desc["width_side"] < self.cfg.slot_min_width_ratio * s_min_w:
                    size_ood = True
                if s_min_h > 0.0 and desc["height_side"] < self.cfg.slot_min_height_ratio * s_min_h:
                    size_ood = True
                if s_max_h > 0.0 and desc["height_side"] > self.cfg.slot_max_height_ratio * s_max_h:
                    size_ood = True

        # 실루엣(260:272) ART 경계도 (국소 테두리 링 마스크 변동 여유 반영)
        q_sil = _l2_normalize_np(desc["vec"][260:272])
        vq_sil = _l2_normalize_np(self.val_queries[top1_idx][:, 260:272], axis=-1)
        u_sil = float(max(0.0, 1.0 - float((vq_sil @ q_sil).max())))
        shape_ood = u_sil >= self.cfg.bg_free_sil_threshold

        # 진짜 (20, 4, 3) 52D 색대립 + V4 부위 결속(상단 입구/하단 몸통) OOD 게이트:
        # 전체 색뿐 아니라 상단(손+캔 합체 차단)과 몸통(주황컵·파란플라이어·우유팩 차단) 색대립 일관성을 각각 검증한다.
        color_ood = False
        u_color = 0.0
        u_color_top = 0.0
        u_color_body = 0.0
        if not bool(meta.get("is_transparent", False)):
            b_full, b_top, b_body, bf_n, bt_n, bb_n = _extract_color_opponent_parts(self.val_queries[top1_idx])
            q_full, q_top, q_body, qf_n, qt_n, qb_n = _extract_color_opponent_parts(desc["vec"])
            if float(bf_n.mean()) >= 0.04:
                if float(qf_n[0]) < 0.02:
                    u_color = 1.0
                    color_ood = True
                else:
                    u_color = float(max(0.0, 1.0 - float((b_full @ q_full[0]).max())))
                    if u_color >= self.cfg.bg_free_color_threshold:
                        color_ood = True
            if float(bb_n.mean()) >= 0.03:
                if float(qb_n[0]) < 0.015:
                    u_color_body = 1.0
                    color_ood = True
                else:
                    u_color_body = float(max(0.0, 1.0 - float((b_body @ q_body[0]).max())))
                    if u_color_body >= self.cfg.bg_free_body_color_threshold:
                        color_ood = True
            if float(bt_n.mean()) >= 0.03:
                if float(qt_n[0]) < 0.015:
                    u_color_top = 1.0
                    color_ood = True
                else:
                    u_color_top = float(max(0.0, 1.0 - float((b_top @ q_top[0]).max())))
                    if u_color_top >= self.cfg.bg_free_top_color_threshold:
                        color_ood = True

        # V4 금속 광택 게이트 (단일 이상치에 강한 mean_gl 기반 상한으로 금속 캔·텀블러 차단)
        gloss_ood = False
        gloss_val = float(desc.get("gloss_score", 0.0))
        if not bool(meta.get("is_transparent", False)) and selected_label in self.slot_gloss_stats:
            mean_gl, max_gl = self.slot_gloss_stats[selected_label]
            robust_gl = min(max_gl, mean_gl * 2.5 + 0.03)
            gl_limit = max(robust_gl + self.cfg.gloss_ood_delta, robust_gl * self.cfg.gloss_ood_scale)
            if gloss_val > gl_limit:
                gloss_ood = True

        class_self_u = max(0.0, 1.0 - float(self.self_sims[top1_idx]))
        # 배경 완전 교체 시 경계 DoG/Gabor 응답의 미세 변동(+0.06)을 흡수하되,
        # 실루엣(u_sil)·크기 포락선·V4 광택·링 대비·네거티브 경쟁으로 OOD를 엄격히 차단
        eff_u_thresh = min(
            self.cfg.bg_free_u_threshold,
            max(
                0.20,
                class_self_u * self.cfg.self_sim_ood_scale + self.cfg.self_sim_ood_margin + 0.04,
            ),
        )

        if update_debug:
            self.last_debug = {k: v for k, v in desc.items() if k != "vec"}
            self.last_debug.update(
                {
                    "mode": "bg_free_resonance",
                    "top1_label": selected_label,
                    "u_geom": round(u_geom, 4),
                    "u_sil": round(u_sil, 4),
                    "u_color": round(u_color, 4),
                    "u_color_top": round(u_color_top, 4),
                    "u_color_body": round(u_color_body, 4),
                    "ring_contrast": round(ring_contrast, 4),
                    "eff_u_thresh": round(eff_u_thresh, 4),
                    "size_ood": bool(size_ood),
                    "shape_ood": bool(shape_ood),
                    "color_ood": bool(color_ood),
                    "gloss_ood": bool(gloss_ood),
                }
            )

        if size_ood or shape_ood or color_ood or gloss_ood or u_geom >= eff_u_thresh:
            return empty_res()

        # 중심와 상단 뚜껑·빨대 구역(row 0~1) 재판정: 몸통 로고 회전을 무시하고 뚜껑 O/X를 안정 확정
        lid_idx, head_dbg = self._disambiguate_lid_by_head(top1_idx, desc, cup_indices)
        if lid_idx != top1_idx:
            u_geom_new = float(max(0.0, 1.0 - float(ex_max[lid_idx])))
            if u_geom_new < eff_u_thresh:
                top1_idx = lid_idx
                selected_label = self.class_names[top1_idx]
                meta = self.class_meta[selected_label]
                u_geom = u_geom_new
                if update_debug:
                    self.last_debug["top1_label"] = selected_label
                    self.last_debug["lid_fovea_flipped"] = True
        if update_debug and head_dbg is not None:
            self.last_debug["lid_head_scores"] = head_dbg

        if len(self.episodic_trace) == len(self.class_names):
            self.episodic_trace[top1_idx] = 1.0
        self.prev_selected = top1_idx

        return CupClassification(
            status=selected_label,
            cup_type=str(meta["cup_type"]),
            is_cup=True,
            is_transparent=bool(meta["is_transparent"]),
            has_lid=meta["has_lid"],
            confidence=round(float(ex_max[top1_idx]), 4),
            u_geom=round(u_geom, 4),
            margin=round(margin, 4),
            center_xy=desc["center_xy"],
            bbox=desc["bbox128"],
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            backend=f"{self.backend}+bg_free",
            used_fallback=False,
        )

    def _predict_bg_free_from_stage0(
        self,
        s128: np.ndarray,
        e_side: np.ndarray,
        t0: float,
        max_objects: int = 5,
        ior_iou_thresh: float = 0.35,
    ) -> List[CupClassification]:
        """이미 계산된 Stage 0 피처맵 위에서 배경 차분 없이 공명하는 모든 등록 컵을 찾는다."""
        if self.cfg.enable_manifold_bg_free and self.manifold.is_ready:
            hits_m, dbg_m = self.manifold.predict(
                e_side, max_objects=max_objects, ior_iou_thresh=ior_iou_thresh
            )
            self.last_debug = dbg_m
            if not hits_m:
                return []
            lat = round((time.perf_counter() - t0) * 1000.0, 3)
            out_m: List[CupClassification] = []
            for hm in hits_m:
                meta = self.class_meta.get(
                    hm.label, {"cup_type": "paper_cup", "is_transparent": False, "has_lid": None}
                )
                out_m.append(
                    CupClassification(
                        status=hm.label,
                        cup_type=str(meta.get("cup_type", "paper_cup")),
                        is_cup=True,
                        is_transparent=bool(meta.get("is_transparent", False)),
                        has_lid=meta.get("has_lid"),
                        confidence=hm.confidence,
                        u_geom=hm.resid,
                        margin=hm.margin,
                        center_xy=hm.center_xy,
                        bbox=hm.bbox128,
                        latency_ms=lat,
                        backend=f"{self.backend}+manifold",
                        used_fallback=False,
                    )
                )
            if out_m and out_m[0].status in self.class_names:
                top1_idx = self.class_names.index(out_m[0].status)
                if len(self.episodic_trace) == len(self.class_names):
                    self.episodic_trace[top1_idx] = 1.0
                self.prev_selected = top1_idx
            return out_m

        hits = self._scan_resonance_candidates(e_side, max_candidates=max(4, max_objects + 1))
        verified: List[CupClassification] = []
        neg_rejections: List[CupClassification] = []
        matched_trash: Optional[CupClassification] = None
        for idx_h, (_, box_s, _) in enumerate(hits):
            ring_res = self._local_ring_mask_and_bg(s128, e_side, box_s)
            if ring_res is None:
                continue
            obj_s, ref_box, cxy, area_s, loc_bg_rgb, loc_bg_e, ring_contrast = ring_res
            t_loc = self.np_stage0.group_transient(e_side, loc_bg_e)
            desc = self._build_descriptor_from_blob(
                s128=s128,
                e_side=e_side,
                t_side=t_loc,
                obj_s=obj_s,
                box_s=ref_box,
                center_xy=cxy,
                area_s=area_s,
                bg_rgb128=loc_bg_rgb,
                bg_e64=loc_bg_e,
            )
            pred = self._classify_descriptor_bg_free(desc, t0=t0, ring_contrast=ring_contrast, update_debug=(idx_h == 0))
            if pred.is_cup:
                verified.append(pred)
            elif pred.status == "OTHER_TRASH":
                neg_rejections.append(pred)
                if matched_trash is None or pred.confidence > matched_trash.confidence:
                    matched_trash = pred

        # 네거티브 IOR 억제: 같은 물체 위에서 중심 후보(hit#0)가 이미 오답 슬롯(not_cup_*)과 더 강하게 일치해 기각됐는데,
        # 옆으로 몇 px 어긋난 부분 창(hit#1..4)이 빈틈으로 컵 오탐을 내지 못하도록 겹치는 컵 후보를 억제한다.
        if verified and neg_rejections:
            filtered_verified: List[CupClassification] = []
            for cand in verified:
                suppressed_by_neg = any(
                    (
                        _bbox_iou(cand.bbox, nr.bbox) >= 0.30
                        or _bbox_containment(cand.bbox, nr.bbox) >= 0.55
                    )
                    and float(nr.confidence) >= float(cand.confidence) - 0.02
                    for nr in neg_rejections
                )
                if not suppressed_by_neg:
                    filtered_verified.append(cand)
            verified = filtered_verified

        if not verified:
            # 배경 무관 공명(Option A)에는 배경 예측(EMPTY) 개념을 두지 않고,
            # 등록 컵이 공명하지 않은 모든 비타깃(빈 배경·이물질)은 일관되게 OTHER_TRASH(is_cup=False)로 통일한다.
            if matched_trash is not None:
                return [matched_trash]
            return []
        # 신뢰도 순 정렬 후 NMS 적용. 단, 서로 겹치는 동일 컵 쌍에서 몸통만 자른 부분 박스(has_lid=False)가
        # 위쪽 뚜껑·빨대까지 포함한 전체 박스(has_lid=True)를 근소한 차이(<=0.12)로 삼키지 않도록 쌍별 타이브레이크한다.
        verified.sort(key=lambda c: (1 if c.is_cup else 0, float(c.confidence)), reverse=True)
        kept: List[CupClassification] = []
        for cand in verified:
            overlapped_idx: Optional[int] = None
            for ki, k in enumerate(kept):
                if (
                    _bbox_iou(cand.bbox, k.bbox) >= ior_iou_thresh
                    or _bbox_containment(cand.bbox, k.bbox) >= 0.65
                ):
                    overlapped_idx = ki
                    break
            if overlapped_idx is not None:
                k = kept[overlapped_idx]
                if (
                    cand.has_lid is True
                    and k.has_lid is False
                    and cand.bbox[1] < k.bbox[1] - 4
                    and float(cand.confidence) >= float(k.confidence) - 0.12
                ):
                    kept[overlapped_idx] = cand
                continue
            kept.append(cand)
            if len(kept) >= max_objects:
                break
        return kept

    def predict_bg_free(
        self,
        frame_side_rgb: np.ndarray,
        max_objects: int = 5,
        ior_iou_thresh: float = 0.35,
    ) -> List[CupClassification]:
        """배경 등록(`reset_background`) 없이 순수 Object-Centric 공명만으로 등록 컵을 탐지한다 (Option A)."""
        t0 = time.perf_counter()
        if not self.keys:
            raise RuntimeError("등록된 슬롯이 없습니다. enroll_class() 또는 load_bank()를 먼저 호출하세요.")
        s128 = self._prep_rgb128(frame_side_rgb)
        e_side, _, _, _ = self._run_stage0_pair(s128, None)
        kept = self._predict_bg_free_from_stage0(
            s128, e_side, t0=t0, max_objects=max_objects, ior_iou_thresh=ior_iou_thresh
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if not kept:
            return [
                CupClassification(
                    status="OTHER_TRASH",
                    cup_type="OTHER_TRASH",
                    is_cup=False,
                    is_transparent=False,
                    has_lid=None,
                    confidence=1.0,
                    u_geom=1.0,
                    margin=1.0,
                    center_xy=(64.0, 64.0),
                    bbox=(0, 0, 0, 0),
                    latency_ms=total_ms,
                    backend=f"{self.backend}+bg_free",
                    used_fallback=False,
                )
            ]
        for k in kept:
            k.latency_ms = total_ms
        return kept

    def predict(
        self,
        frame_side_rgb: np.ndarray,
        frame_top_rgb: Optional[np.ndarray] = None,
        self_mask_side: Optional[np.ndarray] = None,
        self_mask_top: Optional[np.ndarray] = None,
        update_background: bool = False,
    ) -> CupClassification:
        """컵 종류(`paper_cup` vs `clear_pet`), 뚜껑 유무, 비컵/OOD(`OTHER_TRASH`), 빈 벨트(`EMPTY`)를 판별한다."""
        t0 = time.perf_counter()
        if not self.keys:
            raise RuntimeError("등록된 슬롯이 없습니다. enroll_class() 또는 load_bank()를 먼저 호출하세요.")

        if self.bg_side is None or self.bg_e_side is None:
            return self.predict_bg_free(frame_side_rgb, max_objects=1)[0]

        desc = self.extract_descriptor(
            frame_side_rgb=frame_side_rgb,
            frame_top_rgb=frame_top_rgb,
            self_mask_side=self_mask_side,
            self_mask_top=self_mask_top,
            update_background=update_background,
        )
        pred = self._classify_descriptor(desc, t0=t0, frame_side_rgb=frame_side_rgb, update_debug=True)
        # Option B 하이브리드 구제:
        # 배경 차분이 (a) 아무것도 못 찾았거나(EMPTY), (b) 프레임 외곽 테두리까지 변해
        # 배경 자체의 교체·이동(bg_border_drifted)이 감지되었을 때만 배경 무관 공명으로 컵을 구제한다.
        # (정상 배경 위 팝콘통 등 대형 이물질·정밀 308D OOD 기각은 그대로 OTHER_TRASH 유지)
        if not pred.is_cup and self.cfg.enable_bg_free_resonance:
            s128_raw = self._prep_rgb128(frame_side_rgb)
            bx0, by0, bx1, by1 = pred.bbox
            box_area128 = max(0, bx1 - bx0) * max(0, by1 - by0)
            border_diff = float(
                np.abs(s128_raw[:6, :, :].astype(np.float32) - self.bg_side[:6, :, :]).mean()
            )
            bg_drift_suspected = border_diff >= 12.0 and (
                pred.status == "EMPTY"
                or box_area128 >= int(0.45 * 128 * 128)
            )
            if bg_drift_suspected:
                e_side, _, _, _ = self._run_stage0_pair(s128_raw, None)
                bg_free_hits = self._predict_bg_free_from_stage0(s128_raw, e_side, t0=t0, max_objects=1)
                if bg_free_hits:
                    return bg_free_hits[0]
        if not self.cfg.detect_other_trash and not pred.is_cup and pred.status != "EMPTY":
            return CupClassification(
                status="EMPTY",
                cup_type="EMPTY",
                is_cup=False,
                is_transparent=False,
                has_lid=None,
                confidence=1.0,
                u_geom=1.0,
                margin=1.0,
                center_xy=(64.0, 64.0),
                bbox=(0, 0, 0, 0),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                backend=self.backend,
                used_fallback=False,
            )
        return pred

    def _v2_sub_blobs(
        self,
        obj_s: np.ndarray,
        box_s: Tuple[int, int, int, int],
        e_side: np.ndarray,
        t_mag: np.ndarray,
    ) -> List[Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[float, float], int]]:
        """V2 경계 소유권(세로 Gabor + 색대립 경계 + 상단 T-접합 밸리) + 편향 경쟁 컵-폭 창으로 겹친 덩어리를 분해한다."""
        u0, v0, u1, v1 = box_s
        w = u1 - u0 + 1
        h = v1 - v0 + 1
        if w < 12 or self.max_enrolled_width_side <= 0.0:
            return []

        # 1) V2 내부 경계 에너지 프로파일 (u0..u1): 세로 Gabor + 수평 색대립 급변 + 상단 윤곽 높이 점프(T-접합)
        sub_mask = obj_s[v0 : v1 + 1, u0 : u1 + 1]
        v_gab = (e_side[4, v0 : v1 + 1, u0 : u1 + 1] + e_side[8, v0 : v1 + 1, u0 : u1 + 1]) * sub_mask
        col_gab = v_gab.mean(axis=0)
        col_c = e_side[12:16, v0 : v1 + 1, u0 : u1 + 1]
        col_cdiff = np.zeros(w, dtype=np.float32)
        if w >= 3:
            dc = np.abs(np.diff(col_c, axis=2)).mean(axis=(0, 1))
            col_cdiff[1:] = dc
        # 각 열의 상단 y좌표 변화(T-접합: 키 큰 컵과 키 작은 컵/쓰레기 경계)
        top_y = np.full(w, float(h), dtype=np.float32)
        for ix in range(w):
            ys = np.nonzero(sub_mask[:, ix])[0]
            if ys.size > 0:
                top_y[ix] = float(ys[0])
        col_tjump = np.zeros(w, dtype=np.float32)
        if w >= 3:
            col_tjump[1:] = np.abs(np.diff(top_y)) / max(float(h), 1.0)

        energy = (
            col_gab / (float(col_gab.max()) + 1e-5)
            + 1.2 * col_cdiff / (float(col_cdiff.max()) + 1e-5)
            + 0.8 * col_tjump / (float(col_tjump.max()) + 1e-5)
        )
        margin_x = max(3, int(round(0.20 * w)))
        split_xs: List[int] = []
        if w > 2 * margin_x + 2:
            inner = energy[margin_x : w - margin_x]
            best_rel = int(np.argmax(inner))
            split_xs.append(u0 + margin_x + best_rel)

        # 2) 후보 수평 구간 생성: V2 분할 좌/우 반쪽 + 편향 경쟁(등록 컵 폭 기준 좌/우 정렬 창)
        intervals: List[Tuple[int, int]] = []
        for sx in split_xs:
            intervals.append((u0, sx))
            intervals.append((sx, u1))
        cup_w = int(np.clip(round(0.95 * self.max_enrolled_width_side), 8, max(8, w - 3)))
        intervals.append((u0, min(u1, u0 + cup_w - 1)))
        intervals.append((max(u0, u1 - cup_w + 1), u1))

        sub_blobs: List[Tuple[np.ndarray, Tuple[int, int, int, int], Tuple[float, float], int]] = []
        seen: set[Tuple[int, int]] = set()
        for su0, su1 in intervals:
            if su1 - su0 < 5 or (su0, su1) in seen:
                continue
            seen.add((su0, su1))
            m = np.zeros((64, 64), dtype=bool)
            m[v0 : v1 + 1, su0 : su1 + 1] = obj_s[v0 : v1 + 1, su0 : su1 + 1]
            if int(m.sum()) < self.cfg.min_fg_area_s0:
                continue
            ys, xs = np.nonzero(m)
            sv0, sv1 = int(ys.min()), int(ys.max())
            su_a, su_b = int(xs.min()), int(xs.max())
            filled_area = int(_fill_row_spans(m).sum())
            wts = t_mag[ys, xs] + 1e-4
            cx = float(np.sum(wts * (xs + 0.5)) / np.sum(wts)) * 2.0
            cy = float(np.sum(wts * (ys + 0.5)) / np.sum(wts)) * 2.0
            sub_blobs.append((m, (su_a, sv0, su_b, sv1), (round(cx, 2), round(cy, 2)), filled_area))
        return sub_blobs

    def predict_multi(
        self,
        frame_side_rgb: np.ndarray,
        self_mask_side: Optional[np.ndarray] = None,
        update_background: bool = False,
        max_objects: int = 5,
        ior_iou_thresh: float = 0.35,
    ) -> List[CupClassification]:
        """V2 경계 분할 + 편향 경쟁 + IOR(NMS) 기반 다중 객체 동시 탐지 (단일 Stage 0 패스 재사용).

        반환 리스트는 픽업 우선순위(등록 컵 우선, 신뢰도·전방 위치 순)로 정렬되며, 빈 벨트면 `[EMPTY]` 1개를 반환한다.
        """
        t0 = time.perf_counter()
        if not self.keys:
            raise RuntimeError("등록된 슬롯이 없습니다. enroll_class() 또는 load_bank()를 먼저 호출하세요.")
        if self.bg_side is None or self.bg_e_side is None:
            return self.predict_bg_free(
                frame_side_rgb, max_objects=max_objects, ior_iou_thresh=ior_iou_thresh
            )

        s128_raw = self._prep_rgb128(frame_side_rgb)
        s128 = _align_input_to_bg(s128_raw, self.bg_side)
        e_side, _, t_side, _ = self._run_stage0_pair(s128, None, self.bg_e_side, None)
        excl_side = self._changed_arm_excl64(self_mask_side, self.bg_mask_side)
        blobs, t_mag = self._extract_blobs_multi64(
            s128,
            self.bg_side,
            t_side,
            excl_side,
            max_blobs=max_objects,
            e_cur=e_side,
            bg_e=self.bg_e_side,
            bg_t_mean=self.bg_t_mean_side,
            bg_t_std=self.bg_t_std_side,
            bg_rgb_std=self.bg_rgb_std_side,
            bg_t0_floor=self.bg_t0_floor_side,
            bg_t1_floor=self.bg_t1_floor_side,
            bg_t3_floor=self.bg_t3_floor_side,
        )
        side_quiet = (
            len(blobs) == 0
            and getattr(self, "_last_blob_peak", 1.0) < 0.45 * self.cfg.fg_abs_thresh
            and getattr(self, "_last_blob_rgb_peak", 99.0) < 8.0
        )
        if update_background and side_quiet:
            self._update_bg_ema(s128_raw, e_side, np.zeros((64, 64), dtype=bool), excl_side, is_top=False)

        candidates: List[CupClassification] = []
        for idx_b, (obj_s, box_s, center_xy, area_s) in enumerate(blobs):
            desc = self._build_descriptor_from_blob(
                s128=s128,
                e_side=e_side,
                t_side=t_side,
                obj_s=obj_s,
                box_s=box_s,
                center_xy=center_xy,
                area_s=area_s,
            )
            pred = self._classify_descriptor(desc, t0=t0, frame_side_rgb=frame_side_rgb, update_debug=(idx_b == 0))
            if pred.status == "EMPTY":
                continue

            # 겹침 의심 덩어리(등록 컵보다 넓거나 큼 + 비컵 판정): V2 경계 분할 + 편향 경쟁 수행
            w_b = box_s[2] - box_s[0] + 1
            maybe_merged = (
                not pred.is_cup
                and self.max_enrolled_width_side > 0.0
                and (
                    w_b > 1.12 * self.max_enrolled_width_side
                    or area_s > 1.20 * self.max_enrolled_area_side
                )
            )
            if maybe_merged:
                sub_preds: List[CupClassification] = []
                for sm, sbox, scxy, sarea in self._v2_sub_blobs(obj_s, box_s, e_side, t_mag):
                    sdesc = self._build_descriptor_from_blob(
                        s128=s128,
                        e_side=e_side,
                        t_side=t_side,
                        obj_s=sm,
                        box_s=sbox,
                        center_xy=scxy,
                        area_s=sarea,
                    )
                    sp = self._classify_descriptor(sdesc, t0=t0, frame_side_rgb=None, update_debug=False)
                    if sp.status != "EMPTY":
                        sub_preds.append(sp)
                if any(sp.is_cup for sp in sub_preds):
                    # 공명한 컵이 있으면 부모 병합 박스 대신 분할 후보들을 IOR 경쟁에 투입
                    candidates.extend(sub_preds)
                    continue
            candidates.append(pred)

        # Option B 하이브리드 구제: 배경 차분이 비어 있거나 외곽 배경 자체가 바뀐 드리프트 상태일 때만 배경 무관 공명 실행
        if self.cfg.enable_bg_free_resonance and not any(c.is_cup for c in candidates):
            border_diff = float(
                np.abs(s128_raw[:6, :, :].astype(np.float32) - self.bg_side[:6, :, :]).mean()
            )
            bg_drift_multi = border_diff >= 12.0 and (
                len(candidates) == 0
                or any(
                    (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]) >= int(0.45 * 128 * 128)
                    for c in candidates
                )
            )
            if bg_drift_multi:
                e_raw = e_side if s128 is s128_raw else self._run_stage0_pair(s128_raw, None)[0]
                bg_free_hits = self._predict_bg_free_from_stage0(
                    s128_raw, e_raw, t0=t0, max_objects=max_objects, ior_iou_thresh=ior_iou_thresh
                )
                if bg_free_hits:
                    candidates.extend(bg_free_hits)

        if not self.cfg.detect_other_trash:
            candidates = [c for c in candidates if c.is_cup]

        if not candidates:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return [
                CupClassification(
                    status="EMPTY",
                    cup_type="EMPTY",
                    is_cup=False,
                    is_transparent=False,
                    has_lid=None,
                    confidence=1.0,
                    u_geom=1.0,
                    margin=1.0,
                    center_xy=(64.0, 64.0),
                    bbox=(0, 0, 0, 0),
                    latency_ms=latency_ms,
                    backend=self.backend,
                    used_fallback=False,
                )
            ]

        # IOR (Inhibition of Return / NMS): 공명한 등록 컵 우선 -> 면적/신뢰 순으로 선택,
        # IoU 중복(>=0.35) 또는 큰 박스 내부에 65% 이상 포함된 조각 박스(IoMin>=0.65)는 억제
        candidates.sort(
            key=lambda c: (
                1 if c.is_cup else 0,
                (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]) if not c.is_cup else 0,
                c.confidence,
            ),
            reverse=True,
        )
        kept: List[CupClassification] = []
        for cand in candidates:
            if any(
                _bbox_iou(cand.bbox, k.bbox) >= ior_iou_thresh
                or _bbox_containment(cand.bbox, k.bbox) >= 0.65
                for k in kept
            ):
                continue
            kept.append(cand)
            if len(kept) >= max_objects:
                break
        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        for k in kept:
            k.latency_ms = total_ms
        return kept

    def episode_snap_back(self) -> float:
        """에피소드 종료 시 임시 추적 상태를 exact 0.0000으로 초기화한다."""
        self.episodic_trace.fill(0.0)
        self.prev_selected = None
        if len(self.episodic_trace) == 0:
            return 0.0
        return float(np.max(np.abs(self.episodic_trace)))

    def save_bank(self, path: str | Path) -> Path:
        """등록된 Stage 0 컵 슬롯 뱅크를 새 `.npz` 파일로 저장한다 (`allow_pickle=False` 호환)."""
        if not self.keys:
            raise ValueError("저장할 슬롯이 없습니다. 먼저 enroll_class()로 1개 이상 등록하세요.")
        out = Path(path)
        if out.name == "dtra_bank.npz":
            raise ValueError("보존 규칙 위반 방지: 기존 'dtra_bank.npz'에는 덮어쓸 수 없습니다. 새 파일명을 사용하세요.")
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps(
            {
                "feature_version": _FEATURE_VERSION,
                "feature_dim": _FEATURE_DIM,
                "class_names": self.class_names,
                "class_meta": self.class_meta,
                "slot_size_stats": {k: list(v) for k, v in self.slot_size_stats.items()},
                "slot_gloss_stats": {k: list(v) for k, v in self.slot_gloss_stats.items()},
                "max_enrolled_area_side": self.max_enrolled_area_side,
                "min_enrolled_area_side": self.min_enrolled_area_side,
                "max_enrolled_width_side": self.max_enrolled_width_side,
                "max_enrolled_area_top": self.max_enrolled_area_top,
                "config": asdict(self.cfg),
            },
            ensure_ascii=False,
        )
        val_lengths = np.array([int(vq.shape[0]) for vq in self.val_queries], dtype=np.int32)
        val_concat = np.concatenate(self.val_queries, axis=0).astype(np.float32)
        orig_list = self.orig_queries if len(self.orig_queries) == len(self.val_queries) else self.val_queries
        orig_lengths = np.array([int(oq.shape[0]) for oq in orig_list], dtype=np.int32)
        orig_concat = np.concatenate(orig_list, axis=0).astype(np.float32)
        rect_list = (
            self.rect_queries
            if len(self.rect_queries) == len(self.val_queries)
            else [_l2_normalize_np(vq[:, :260], axis=-1) for vq in self.val_queries]
        )
        rect_lengths = np.array([int(rq.shape[0]) for rq in rect_list], dtype=np.int32)
        rect_concat = np.concatenate(rect_list, axis=0).astype(np.float32)
        tmp_out = out.with_name(f"{out.stem}.{os.getpid()}.tmp.npz")
        np.savez(
            tmp_out,
            meta_json=np.array(meta_json),
            keys=np.stack(self.keys, axis=0).astype(np.float32),
            anchors=np.stack(self.anchors, axis=0).astype(np.float32),
            self_sims=np.array(self.self_sims, dtype=np.float32),
            val_lengths=val_lengths,
            val_concat=val_concat,
            orig_lengths=orig_lengths,
            orig_concat=orig_concat,
            rect_lengths=rect_lengths,
            rect_concat=rect_concat,
            **self.manifold.to_npz_dict(),
        )
        os.replace(tmp_out, out)
        return out

    def load_bank(self, path: str | Path) -> None:
        """저장된 `.npz` 슬롯 뱅크를 복원한다 (`allow_pickle=False`)."""
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"].item()))
        keys_arr = data["keys"]
        file_ver = int(meta.get("feature_version", 0))
        if file_ver != _FEATURE_VERSION or keys_arr.ndim != 2 or int(keys_arr.shape[1]) != _FEATURE_DIM:
            raise ValueError(
                f"호환되지 않는 구형 뱅크 파일입니다 (기대 v{_FEATURE_VERSION}/{_FEATURE_DIM}D, 파일 v{file_ver}/{keys_arr.shape}). "
                "vision/enroll_cups.py로 컵을 새로 등록해 주세요."
            )
        self.class_names = list(meta["class_names"])
        self.class_meta = dict(meta["class_meta"])
        raw_stats = meta.get("slot_size_stats", {})
        self.slot_size_stats = {k: tuple(float(x) for x in v) for k, v in raw_stats.items()}
        raw_gloss = meta.get("slot_gloss_stats", {})
        self.slot_gloss_stats = {k: (float(v[0]), float(v[1])) for k, v in raw_gloss.items() if len(v) >= 2}
        self.max_enrolled_area_side = float(meta.get("max_enrolled_area_side", 0.0))
        self.min_enrolled_area_side = float(meta.get("min_enrolled_area_side", 0.0))
        self.max_enrolled_width_side = float(meta.get("max_enrolled_width_side", 0.0))
        self.max_enrolled_area_top = float(meta.get("max_enrolled_area_top", 0.0))

        self.keys = [row.copy() for row in keys_arr]
        self.anchors = [row.copy() for row in data["anchors"]]
        self.self_sims = [float(v) for v in data["self_sims"]]
        lengths = [int(n) for n in data["val_lengths"]]
        val_concat = data["val_concat"]
        self.val_queries = []
        cursor = 0
        for length in lengths:
            self.val_queries.append(val_concat[cursor : cursor + length].copy())
            cursor += length
        if "orig_lengths" in data and "orig_concat" in data:
            o_lengths = [int(n) for n in data["orig_lengths"]]
            o_concat = data["orig_concat"]
            self.orig_queries = []
            oc = 0
            for length in o_lengths:
                self.orig_queries.append(o_concat[oc : oc + length].copy())
                oc += length
        else:
            self.orig_queries = [vq.copy() for vq in self.val_queries]
        if "rect_lengths" in data and "rect_concat" in data:
            r_lengths = [int(n) for n in data["rect_lengths"]]
            r_concat = data["rect_concat"]
            self.rect_queries = []
            rc = 0
            for length in r_lengths:
                self.rect_queries.append(r_concat[rc : rc + length].copy())
                rc += length
        else:
            self.rect_queries = [_l2_normalize_np(vq[:, :260], axis=-1) for vq in self.val_queries]
        self.episodic_trace = np.zeros(len(self.class_names), dtype=np.float32)
        self.prev_selected = None
        self.manifold = ManifoldRidgeEngine(ood_resid_thresh=self.cfg.manifold_ood_resid_thresh)
        self.manifold.load_npz_dict(data)


def render_retina_quad(e_side: np.ndarray, tile_size: int = 180) -> np.ndarray:
    """Stage 0 20채널(64×64) 인공 망막 응답을 2×2 실시간 모니터링 BGR 이미지로 렌더링한다.

    - 좌상: 1. DoG ON/OFF (ch 0..3, 4ch) — 망막 명암 대비
    - 우상: 2. V1 Gabor Edge (ch 4..11, 8ch) — 4방향×2스케일 윤곽선
    - 좌하: 3. Color R-G / B-Y (ch 12..15, 4ch) — 생물학적 색대립(빨강·초록·파랑·노랑)
    - 우하: 4. Gloss / Trans (ch 16..19, 4ch) — 투명·정반사·광택 에지
    """
    arr = np.asarray(e_side, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] < 20:
        raise ValueError(f"Expected (20, H, W) Stage 0 map, got {arr.shape}")
    ts = max(64, int(tile_size))

    def _norm_u8(m: np.ndarray, floor: float = 1e-4) -> np.ndarray:
        hi = max(float(np.percentile(m, 99)), floor)
        return np.clip(m / hi * 255.0, 0.0, 255.0).astype(np.uint8)

    def _make_cm_tile(m: np.ndarray, cmap: int, title: str) -> np.ndarray:
        cm = cv2.applyColorMap(_norm_u8(m), cmap)
        tile = cv2.resize(cm, (ts, ts), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(tile, (0, 0), (ts, 22), (18, 22, 28), -1)
        cv2.putText(tile, title, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 248), 1, cv2.LINE_AA)
        return tile

    # 1) DoG 4ch (명암 대비)
    t_dog = _make_cm_tile(arr[0:4].mean(axis=0), cv2.COLORMAP_INFERNO, "1. DoG ON/OFF (4ch)")
    # 2) V1 Gabor 8ch (윤곽선)
    t_gab = _make_cm_tile(arr[4:12].max(axis=0), cv2.COLORMAP_VIRIDIS, "2. V1 Gabor Edge (8ch)")

    # 3) Color Opponent 4ch (R-G+, G-R+, B-Y+, Y-B+ -> 직관적 RGB 색상 매핑)
    rg_p, gr_p, by_p, yb_p = arr[12], arr[13], arr[14], arr[15]
    c_scale = max(float(np.percentile(arr[12:16], 99)), 0.15)
    r_ch = np.clip((rg_p + 0.85 * yb_p) / c_scale, 0.0, 1.0)
    g_ch = np.clip((gr_p + 0.85 * yb_p) / c_scale, 0.0, 1.0)
    b_ch = np.clip(by_p / c_scale, 0.0, 1.0)
    col_bgr = (np.stack([b_ch, g_ch, r_ch], axis=-1) * 255.0).astype(np.uint8)
    t_col = cv2.resize(col_bgr, (ts, ts), interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(t_col, (0, 0), (ts, 22), (18, 22, 28), -1)
    cv2.putText(t_col, "3. Color R-G/B-Y (4ch)", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 248), 1, cv2.LINE_AA)

    # 4) Gloss / Transparent 4ch (투명·정반사 광택)
    t_trs = _make_cm_tile(arr[16:20].mean(axis=0), cv2.COLORMAP_TURBO, "4. Gloss/Trans (4ch)")

    quad = np.vstack([np.hstack([t_dog, t_gab]), np.hstack([t_col, t_trs])])
    # 타일 구분선
    cv2.line(quad, (ts, 0), (ts, 2 * ts), (45, 52, 64), 2)
    cv2.line(quad, (0, ts), (2 * ts, ts), (45, 52, 64), 2)
    return quad
