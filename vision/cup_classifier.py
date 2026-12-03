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
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from vision.cup_detector import shadow_free_diff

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
    empty_area_ratio: float = 0.05  # 등록된 컵 최소 면적 대비 이 비율 미만 초소형 잡음(점 노이즈·진동)만 EMPTY, 소형 이물질(고무줄·스푼·비닐)은 OTHER_TRASH 보존
    u_geom_threshold: float = 0.30  # 대표 벡터 코사인 거리(1 - sim) OOD 상한 임계값
    u_geom_min_threshold: float = 0.15  # 한 각도 연사 시 과민 OOD 방지용 하한 임계값
    self_sim_ood_scale: float = 2.0  # (1 - self_sim) * scale + margin 으로 클래스별 OOD 임계 산출
    self_sim_ood_margin: float = 0.10
    negative_slot_margin: float = 0.02  # 음성 슬롯(is_cup=False)이 유효 컵 슬롯을 이기려면 필요한 최소 점수 차
    enroll_hflip_aug: bool = True  # 등록 시 배경 정렬을 유지한 채 물체 특징만 좌우 반전 프로토타입 자동 추가
    color_weight: float = 0.75  # Stage 0 색상 채널(12:16) 가중치 (빨간 코카콜라 컵/흰 뚜껑 경계 보존 + 다색 종이컵 호환)
    max_exemplars_per_class: int = 96
    self_mask_dilate_px: int = 2
    bg_alpha: float = 0.05
    fg_dilate_px: int = 3
    enable_resnet_fallback: bool = False
    fallback_margin_threshold: float = 0.025


def _l2_normalize_np(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32, copy=False)


def _align_bg_illumination(rgb128: np.ndarray, bg128: np.ndarray) -> np.ndarray:
    """Estimate per-channel exposure/WB gain from lowest-change background pixels and align `bg128`."""
    x = rgb128.astype(np.float32, copy=False)
    b = bg128.astype(np.float32, copy=False)
    diff = np.abs(x - b).mean(axis=-1)
    # 좁은 ROI에서 컵이 화면 55~70%를 차지할 때 전경 픽셀이 게인 보정에 섞이지 않도록 하위 25% + 상대 밝기 변동 허용치만 사용
    cut = float(np.percentile(diff, 25))
    rel_cap = np.maximum(18.0, 0.22 * b.mean(axis=-1))
    mask = (diff <= max(cut, 2.0)) & (diff < rel_cap)
    if int(mask.sum()) < max(64, int(0.15 * diff.size)):
        return b
    ratios = (x[mask] + 8.0) / (b[mask] + 8.0)
    gain = np.clip(np.median(ratios, axis=0), 0.75, 1.35).astype(np.float32)
    return np.clip(b * gain[None, None, :], 0.0, 255.0)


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

        # 등록된 1-shot 슬롯 메모리
        self.class_names: List[str] = []
        self.class_meta: Dict[str, Dict[str, Any]] = {}
        self.keys: List[np.ndarray] = []
        self.anchors: List[np.ndarray] = []
        self.self_sims: List[float] = []
        self.val_queries: List[np.ndarray] = []
        self.orig_queries: List[np.ndarray] = []  # 좌우반전 제외한 원본 예시 (병합 시 LOO self_sim 정확 계산용)
        self.slot_size_stats: Dict[str, Tuple[float, float, float, float]] = {}  # label -> (min_a, max_a, max_w, max_at)
        self.max_enrolled_area_side: float = 0.0
        self.min_enrolled_area_side: float = 0.0
        self.max_enrolled_width_side: float = 0.0
        self.max_enrolled_area_top: float = 0.0

        # 에피소드 추적 버퍼 (episode_snap_back 시 exact 0.0000 초기화)
        self.episodic_trace: np.ndarray = np.zeros(0, dtype=np.float32)
        self.prev_selected: Optional[int] = None
        self.last_debug: Dict[str, Any] = {}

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
            return e_side[0], e_top[0], s1_eih[0, 20:24], s1_av[0, 20:24]

        e_s = self.np_stage0.retina_response(side_rgb128)
        e_t = e_s if top_rgb128 is None else self.np_stage0.retina_response(top_in)
        t_s = self.np_stage0.group_transient(e_s, tr_side[0])
        t_t = self.np_stage0.group_transient(e_t, tr_top[0])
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

        s_mean = np.mean([f.astype(np.float32) for f in side_list], axis=0)
        t_mean = None if top_list is None else np.mean([f.astype(np.float32) for f in top_list], axis=0)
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

    def _extract_blob64(
        self,
        rgb128: np.ndarray,
        bg128: np.ndarray,
        t_groups: np.ndarray,
        excl64: np.ndarray,
        bg_t_mean: Optional[np.ndarray] = None,
        bg_t_std: Optional[np.ndarray] = None,
        bg_rgb_std: Optional[np.ndarray] = None,
        bg_t0_floor: Optional[np.ndarray] = None,
        bg_t1_floor: Optional[np.ndarray] = None,
        bg_t3_floor: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], Tuple[float, float], int]:
        """Stage 0 변화량 + 노출 보정 RGB 차분 + 픽셀별 잡음 임계로 64x64 최대 물체 덩어리를 찾는다."""
        bg_aligned = _align_bg_illumination(rgb128, bg128)
        d_rgb = shadow_free_diff(rgb128, bg_aligned)
        d64 = cv2.resize(d_rgb, (64, 64), interpolation=cv2.INTER_AREA)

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
            # 검은 빨대처럼 무채색 어두운 직선 물체는 강한 DoG/Gabor 에지(t_groups[0/1])로 그림자 오제거 방지
            not_cast_shadow = (
                (d64 > rgb_floor)
                | (t_groups[0] > t0_floor)
                | (t_groups[1] > t1_floor)
                | (t_groups[2] > np.maximum(0.10, t_floor))
                | (t_groups[3] > tr_floor)
            )
            t_mag = np.maximum(t_groups.mean(axis=0) - t_floor, 0.0) * not_cast_shadow.astype(np.float32)
        else:
            not_cast_shadow = (
                (d64 > 2.5)
                | (t_groups[0] > 0.22)
                | (t_groups[1] > 0.22)
                | (t_groups[2] > 0.08)
                | (t_groups[3] > 0.14)
            )
            t_mag = t_groups.mean(axis=0) * not_cast_shadow.astype(np.float32)

        if excl64.any():
            t_mag = np.where(excl64, 0.0, t_mag)

        peak = float(t_mag.max())
        if peak < self.cfg.fg_abs_thresh:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0

        # 단일 픽셀 급등(강한 DoG 에지)이 투명컵의 연한 몸통/림을 끊지 않도록 98백분위 기준 사용
        nz = t_mag[t_mag >= self.cfg.fg_abs_thresh]
        peak_ref = float(np.percentile(nz, 98)) if nz.size > 0 else peak
        fg = t_mag >= max(self.cfg.fg_abs_thresh, self.cfg.fg_rel_thresh * peak_ref)
        fg_open = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg_open, connectivity=8)
        if n <= 1:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0

        j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        blob = lab == j
        area = int(blob.sum())
        if area < self.cfg.min_fg_area_s0:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0

        # 빨대처럼 얇고 긴 상단 돌출부가 MORPH_OPEN에서 잘리지 않도록,
        # 수평 대역 [bu0, bu1] 안에서 blob과 연결된 원래 fg 컴포넌트를 끝단까지 복원한다.
        bys, bxs = np.nonzero(blob)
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
        # 전역 노출/화이트밸런스 흔들림 방지: ROI 92% 이상을 덮으면서 신호가 약하면 빈 화면으로 처리
        if full_area > int(0.92 * 64 * 64) and float(np.percentile(t_mag[full_obj], 90)) < 0.14:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0

        # 투명컵의 속빈 외곽선에서도 면적이 안정되도록 행 내부 스팬 기준 면적 산출
        filled_area = int(_fill_row_spans(full_obj).sum())
        ys, xs = np.nonzero(full_obj)
        v0, v1 = int(ys.min()), int(ys.max())
        u0, u1 = int(xs.min()), int(xs.max())
        wts = t_mag[ys, xs] + 1e-4
        cx = float(np.sum(wts * (xs + 0.5)) / np.sum(wts)) * 2.0
        cy = float(np.sum(wts * (ys + 0.5)) / np.sum(wts)) * 2.0
        return full_obj, (u0, v0, u1, v1), (round(cx, 2), round(cy, 2)), filled_area

    # ------------------------------------------------------------------
    # 해석적 특징 벡터 추출 (학습 가중치 0개)
    # ------------------------------------------------------------------
    def extract_descriptor(
        self,
        frame_side_rgb: np.ndarray,
        frame_top_rgb: Optional[np.ndarray] = None,
        self_mask_side: Optional[np.ndarray] = None,
        self_mask_top: Optional[np.ndarray] = None,
        update_background: bool = False,
    ) -> Dict[str, Any]:
        """단일/이중 카메라 화면에서 Stage 0 공간 격자 + 실루엣 + 투명도·뚜껑 308차원 특징 벡터를 뽑는다."""
        if self.bg_side is None or self.bg_e_side is None:
            raise RuntimeError("먼저 reset_background(empty_side_rgb, ...)를 호출하세요.")

        s128 = self._prep_rgb128(frame_side_rgb)
        t128 = None if (frame_top_rgb is None or self.bg_top is None) else self._prep_rgb128(frame_top_rgb)

        e_side, e_top, t_side, t_top = self._run_stage0_pair(s128, t128, self.bg_e_side, self.bg_e_top)
        excl_side = self._changed_arm_excl64(self_mask_side, self.bg_mask_side)
        obj_s, box_s, center_xy, area_s = self._extract_blob64(
            s128,
            self.bg_side,
            t_side,
            excl_side,
            bg_t_mean=self.bg_t_mean_side,
            bg_t_std=self.bg_t_std_side,
            bg_rgb_std=self.bg_rgb_std_side,
            bg_t0_floor=self.bg_t0_floor_side,
            bg_t1_floor=self.bg_t1_floor_side,
            bg_t3_floor=self.bg_t3_floor_side,
        )

        area_t = 0
        box_t: Optional[Tuple[int, int, int, int]] = None
        excl_top = np.zeros((64, 64), dtype=bool)
        obj_t_mask = np.zeros((64, 64), dtype=bool)
        if t128 is not None and self.bg_top is not None:
            excl_top = self._changed_arm_excl64(self_mask_top, self.bg_mask_top)
            obj_t_mask, box_t, _, area_t = self._extract_blob64(
                t128,
                self.bg_top,
                t_top,
                excl_top,
                bg_t_mean=self.bg_t_mean_top,
                bg_t_std=self.bg_t_std_top,
                bg_rgb_std=self.bg_rgb_std_top,
                bg_t0_floor=self.bg_t0_floor_top,
                bg_t1_floor=self.bg_t1_floor_top,
                bg_t3_floor=self.bg_t3_floor_top,
            )

        if update_background:
            self._update_bg_ema(s128, e_side, obj_s, excl_side, is_top=False)
            if t128 is not None and self.bg_top is not None:
                self._update_bg_ema(t128, e_top, obj_t_mask, excl_top, is_top=True)

        if box_s is None:
            return {
                "empty": True,
                "vec": None,
                "area_side": 0,
                "width_side": 0,
                "height_side": 0,
                "area_top": area_t,
                "center_xy": center_xy,
                "bbox128": (0, 0, 0, 0),
            }

        u0, v0, u1, v1 = box_s
        w = max(4, u1 - u0 + 1)
        h = max(4, v1 - v0 + 1)
        u_mid = 0.5 * (u0 + u1)

        # 1) 4x3 전경 마스크 기반 중심화 Stage 0 공간 격자 (240차원) + 전경 채널 프로파일 (20차원)
        #    빨대 좌우의 복잡한 배경 픽셀은 mask=False로 제외(0.0)해 배경 이동에 흔들리지 않게 보호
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
        #    넓은 ROI·납작한 물체에서도 wv0가 v0 위로 벗어나 배경을 읽지 않도록 min(w, h) 및 max(v0, ...) 클리핑
        wall_h = round(0.45 * min(w, h))
        wv0 = max(v0, int(np.clip(v1 - wall_h, 0, 62)))
        wv1 = int(np.clip(v1 - round(0.05 * min(w, h)), wv0 + 2, 64))
        wu0 = int(np.clip(round(u_mid - 0.28 * w), 0, 62))
        wu1 = int(np.clip(round(u_mid + 0.28 * w), wu0 + 2, 64))

        sw = e_side[:, wv0:wv1, wu0:wu1]
        sb = self.bg_e_side[:, wv0:wv1, wu0:wu1]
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

        bg_aligned_s = _align_bg_illumination(s128, self.bg_side)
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

        # 4) 상단 카메라 보조 지표 (24차원: 20 중심화 채널 + 4 상단 기하·투명도, 단일 카메라 시 0 벡터)
        if box_t is not None and self.bg_e_top is not None:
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
        # 좌우 반전 시 공간 축 반전 + Gabor 대각 방향 채널(45°↔135°: ch 5↔7, 9↔11) 정확히 스왑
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
            [
                0.95 * v_sp,
                0.65 * v_ch,
                0.80 * v_sil,
                1.15 * v_op,
                0.50 * v_top,
            ],
            axis=0,
        )
        raw_vec_flip = np.concatenate(
            [
                0.95 * v_sp_flip,
                0.65 * v_ch_flip,
                0.80 * v_sil,
                1.15 * v_op,
                0.50 * v_top,
            ],
            axis=0,
        )
        vec = _l2_normalize_np(raw_vec)
        vec_hflip = _l2_normalize_np(raw_vec_flip)

        return {
            "empty": False,
            "vec": vec,
            "vec_hflip": vec_hflip,
            "area_side": area_s,
            "width_side": w,
            "height_side": h,
            "area_top": area_t,
            "bg_cos_struct": round(bg_cos_struct, 4),
            "wall_internal_edge": round(wall_internal_edge, 4),
            "aspect_hw": round(h / float(w), 4),
            "center_xy": center_xy,
            "bbox128": (u0 * 2, v0 * 2, min(127, u1 * 2 + 1), min(127, v1 * 2 + 1)),
        }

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
            if st is None:
                continue
            s_min_a, s_max_a, s_max_w, s_max_at = st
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
        areas_s: List[int] = []
        widths_s: List[int] = []
        areas_t: List[int] = []

        for idx, s_rgb in enumerate(side_frames_rgb):
            t_rgb = None if top_frames_rgb is None else top_frames_rgb[idx]
            desc = self.extract_descriptor(s_rgb, t_rgb, update_background=False)
            if desc["empty"] or desc["vec"] is None:
                continue
            v = desc["vec"]
            vecs_orig.append(v)
            vecs.append(v)
            if self.cfg.enroll_hflip_aug and desc.get("vec_hflip") is not None:
                vf = desc["vec_hflip"]
                if float(np.dot(v, vf)) < 0.995:
                    vecs.append(vf)
            areas_s.append(int(desc["area_side"]))
            widths_s.append(int(desc["width_side"]))
            areas_t.append(int(desc["area_top"]))

        if not vecs:
            raise RuntimeError(f"'{label}' 예시들에서 전경 물체를 찾지 못했습니다. 배경 설정을 확인하세요.")

        q_orig = np.stack(vecs_orig, axis=0).astype(np.float32)
        q_arr = np.stack(vecs, axis=0).astype(np.float32)
        if len(q_arr) > self.cfg.max_exemplars_per_class:
            sel = np.linspace(0, len(q_arr) - 1, self.cfg.max_exemplars_per_class, dtype=int)
            q_arr = q_arr[sel]

        cur_stats = (
            float(min(areas_s)),
            float(max(areas_s)),
            float(max(widths_s)),
            float(max(areas_t)) if any(a > 0 for a in areas_t) else 0.0,
        )

        # 이미 같은 이름의 슬롯이 있으면 replace=True 시 완전 교체, False 시 원본 쿼리 보존 병합
        if label in self.class_names:
            slot_idx = self.class_names.index(label)
            if replace:
                target_vq = q_arr
                target_orig = q_orig
                self.slot_size_stats[label] = cur_stats
            else:
                target_vq = np.concatenate([self.val_queries[slot_idx], q_arr], axis=0)
                if len(target_vq) > self.cfg.max_exemplars_per_class:
                    sel = np.linspace(0, len(target_vq) - 1, self.cfg.max_exemplars_per_class, dtype=int)
                    target_vq = target_vq[sel]
                prev_orig = self.orig_queries[slot_idx] if slot_idx < len(self.orig_queries) else self.val_queries[slot_idx]
                target_orig = np.concatenate([prev_orig, q_orig], axis=0)
                if len(target_orig) > self.cfg.max_exemplars_per_class:
                    sel_o = np.linspace(0, len(target_orig) - 1, self.cfg.max_exemplars_per_class, dtype=int)
                    target_orig = target_orig[sel_o]
                prev_st = self.slot_size_stats.get(label)
                if prev_st is None:
                    self.slot_size_stats[label] = cur_stats
                else:
                    self.slot_size_stats[label] = (
                        min(prev_st[0], cur_stats[0]),
                        max(prev_st[1], cur_stats[1]),
                        max(prev_st[2], cur_stats[2]),
                        max(prev_st[3], cur_stats[3]),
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
            self.slot_size_stats[label] = cur_stats
            stored_count = len(q_arr)

        self.class_meta[label] = {
            "cup_type": cup_type if is_cup else "OTHER_TRASH",
            "is_cup": bool(is_cup),
            "is_transparent": bool(is_transparent) if is_cup else False,
            "has_lid": has_lid if is_cup else None,
        }
        if is_cup:
            self._recompute_size_envelopes()

        self.episodic_trace = np.zeros(len(self.class_names), dtype=np.float32)
        return {
            "label": label,
            "num_samples": stored_count,
            "self_sim": round(self_sim, 4),
            "is_cup": bool(is_cup),
            "max_area_side": max(areas_s),
            "max_width_side": max(widths_s),
        }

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

        desc = self.extract_descriptor(
            frame_side_rgb=frame_side_rgb,
            frame_top_rgb=frame_top_rgb,
            self_mask_side=self_mask_side,
            self_mask_top=self_mask_top,
            update_background=update_background,
        )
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

        # 1) 크기 포락선 OOD 게이트: 팝콘통 등 비규격 대형/초소형 물체를 즉시 차단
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
        exemplar_scores = np.array([float((vq @ q).max()) for vq in self.val_queries], dtype=np.float32)
        key_scores = np.stack(self.keys, axis=0) @ q
        scores = (0.85 * exemplar_scores + 0.15 * key_scores).astype(np.float32)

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

        # 2) 네거티브 슬롯(is_cup=False) 우선 판정 — CMC 개입 전에 원점수로 마진 보호 적용
        if neg_indices:
            best_neg_idx = max(neg_indices, key=lambda i: float(scores[i]))
            best_neg_score = float(scores[best_neg_idx])
            if not cup_indices:
                neg_u = float(max(0.0, 1.0 - float(exemplar_scores[best_neg_idx])))
                self.last_debug["top1_label"] = self.class_names[best_neg_idx]
                self.last_debug["matched_negative"] = self.class_names[best_neg_idx]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                return CupClassification(
                    status="OTHER_TRASH",
                    cup_type="OTHER_TRASH",
                    is_cup=False,
                    is_transparent=False,
                    has_lid=None,
                    confidence=round(float(exemplar_scores[best_neg_idx]), 4),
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
            best_cup_raw_u = float(max(0.0, 1.0 - float(exemplar_scores[best_cup_raw_idx])))
            if best_neg_score > best_cup_raw_score:
                clear_neg_win = (
                    size_ood
                    or best_neg_score >= best_cup_raw_score + self.cfg.negative_slot_margin
                    or best_cup_raw_u >= _eff_u_thresh(best_cup_raw_idx)
                )
                if clear_neg_win:
                    neg_u = float(max(0.0, 1.0 - float(exemplar_scores[best_neg_idx])))
                    neg_margin = max(0.0, best_neg_score - best_cup_raw_score)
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
                        confidence=round(float(exemplar_scores[best_neg_idx]), 4),
                        u_geom=round(neg_u, 4),
                        margin=round(neg_margin, 4),
                        center_xy=desc["center_xy"],
                        bbox=desc["bbox128"],
                        latency_ms=latency_ms,
                        backend=self.backend,
                        used_fallback=False,
                    )

        # 3) 유효 컵 후보 간 순위 산정 + 안전한 범위 내 CMC (네거티브 판정 이후, 상위 후보 내부만 재정렬)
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
        self.last_debug["top1_label"] = selected_label
        self.last_debug["u_geom"] = round(u_geom, 4)
        self.last_debug["margin"] = round(margin, 4)

        # 4) 등록 시 자기 유사도(self_sim) 기반 적응형 OOD 임계값 판정
        eff_u_thresh = _eff_u_thresh(top1_idx)
        self.last_debug["eff_u_thresh"] = round(eff_u_thresh, 4)
        self.last_debug["size_ood"] = bool(size_ood)

        if size_ood or u_geom >= eff_u_thresh:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return CupClassification(
                status="OTHER_TRASH",
                cup_type="OTHER_TRASH",
                is_cup=False,
                is_transparent=False,
                has_lid=None,
                confidence=round(float(exemplar_scores[top1_idx]), 4),
                u_geom=round(max(u_geom, 0.5 if size_ood else u_geom), 4),
                margin=round(margin, 4),
                center_xy=desc["center_xy"],
                bbox=desc["bbox128"],
                latency_ms=latency_ms,
                backend=self.backend,
                used_fallback=False,
            )

        used_fallback = False

        # 5) 선택적 ResNet ONNX 폴백 스위치 (기본 꺼짐, 마진 부족 시에만 작동)
        if self.cfg.enable_resnet_fallback and self._fallback_router is not None and margin < self.cfg.fallback_margin_threshold:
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
        np.savez(
            out,
            meta_json=np.array(meta_json),
            keys=np.stack(self.keys, axis=0).astype(np.float32),
            anchors=np.stack(self.anchors, axis=0).astype(np.float32),
            self_sims=np.array(self.self_sims, dtype=np.float32),
            val_lengths=val_lengths,
            val_concat=val_concat,
            orig_lengths=orig_lengths,
            orig_concat=orig_concat,
        )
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
        self.slot_size_stats = {k: tuple(float(x) for x in v) for k, v in raw_stats.items()}  # type: ignore[misc]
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
        self.episodic_trace = np.zeros(len(self.class_names), dtype=np.float32)
        self.prev_selected = None
