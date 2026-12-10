"""CAM 1 보조 `check_lid` ROI 전용 Where+What 분리 판별기 (`vision/check_lid_head.py`).

본질적 설계 철학 (Zero-Torch, 메인 `cup_manifold.py`와 완전 동일한 2단계 통합 원리):
  기존 고정 박스 통째 분류 방식은 구역을 좁히면 `열림 == 빈 구역` 충돌이 나고, 넓히면 배경에 파묻히며,
  무게 처짐으로 컵이 15~20px만 내려앉아도 판정이 무너지는 구조적 한계가 있었다.
  이를 해결하기 위해 **위치 찾기(Where + OOD)**와 **뚜껑 판별(What)**을 완전히 분리한다:

  1. 1단계 — Where + OOD (단일 컵 매니폴드 O(1) 적분 이미지 스캔):
     - 구역이 넓어도, 컵이 무게 처짐·반동으로 상하좌우 ±20px 이상 흔들려도 O(1) 슬라이딩으로
       "그리퍼에 들린 컵"의 정확한 창 `(u0, v0, bw, bh)`를 먼저 찾는다.
     - 컵 매니폴드 직교 PCA 잔차가 자동 보정 임계값(`ood_resid_thresh`) 이상이면
       즉시 `빈 구역(no_cup)`으로 판정 → `열림`과 `빈 구역`의 라벨 충돌을 원천 소멸시킨다.
  2. 2단계 — What (정렬된 컵 창 기준 `닫힘 vs 열림` 2-클래스 닫힌해 Ridge):
     - 1단계가 찾아낸 정렬 컵 창에서만 특징을 추출하므로 구역 크기·배경·컵 이동에 무관하다.
     - 특징은 좌우 불변 `VB6 mean(120D) + VB6 max(120D) + Global(20D) = 260D`를 사용해
       가로 평균 희석 없이 얇은 투명 뚜껑 테두리·빨대 반사광 신호를 100% 보존한다.
     - LOGO 교차검증으로 오라벨 의심 샘플(`suspected_mislabels`)을 자동 탐지·가중치 감쇠한다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision.cup_classifier import PureNumpyStage0
from vision.cup_manifold import estimate_auto_box64

HEAD_FORMAT = "check_lid_manifold_v3"
CHECK_LID_N_BANDS = 6
CHECK_LID_MAN_DIM = 20 * (CHECK_LID_N_BANDS + 1)          # 140D (VB6 mean + Global) — Where+OOD
CHECK_LID_HEAD_DIM = 20 * (2 * CHECK_LID_N_BANDS + 1)     # 260D (VB6 mean + VB6 max + Global) — What
CHECK_LID_FEAT_DIM = CHECK_LID_HEAD_DIM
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


def _l2(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)).astype(np.float32)


def _shift_map(feat: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """(20, H, W) 피처맵을 경계 복제(edge-pad)로 평행 이동한다."""
    if dy == 0 and dx == 0:
        return feat
    _, h, w = feat.shape
    py, px = abs(dy), abs(dx)
    padded = np.pad(feat, ((0, 0), (py, py), (px, px)), mode="edge")
    return padded[:, py - dy : py - dy + h, px - dx : px - dx + w]


def _hflip_map(feat: np.ndarray) -> np.ndarray:
    """(20, H, W) 피처맵을 좌우 반전하고 ±45° Gabor 채널(5↔7, 9↔11)을 대칭 교환한다."""
    ef = feat[:, :, ::-1].copy()
    ef[[5, 7, 9, 11]] = ef[[7, 5, 11, 9]]
    return ef


def _pool_where_map(e_crop: np.ndarray, n_bands: int = CHECK_LID_N_BANDS) -> np.ndarray:
    """정규화된 (20, H, W) Stage-0 맵에서 140D `VB6 mean + Global` 특징을 추출한다 (Where+OOD용)."""
    h = int(e_crop.shape[1])
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    parts = [e_crop[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :].mean(axis=(1, 2)) for r in range(n_bands)]
    parts.append(e_crop.mean(axis=(1, 2)))
    return _l2(np.concatenate(parts, axis=0).astype(np.float32))


def _pool_head_map(e_crop: np.ndarray, n_bands: int = CHECK_LID_N_BANDS) -> np.ndarray:
    """정렬된 (20, bh, bw) 컵 창에서 260D `VB6 mean + VB6 max + Global` 특징을 추출한다 (What용).

    - `VB6 mean` (120D): 컵 몸통·뚜껑 전체 세로 구조 (좌우 이동 불변)
    - `VB6 max`  (120D): 얇은 투명 뚜껑 테두리·빨대 에지를 가로 평균 희석 없이 100% 보존 (좌우 이동 불변)
    - `Global`    (20D): 전체 채널 에너지 프로파일
    """
    h = int(e_crop.shape[1])
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    means = []
    maxs = []
    for r in range(n_bands):
        band = e_crop[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :]
        means.append(band.mean(axis=(1, 2)))
        # 가로축 max를 취한 뒤 세로 평균: 얇은 빨대·투명 림 반사광이 배경에 희석되지 않으면서 단일 픽셀 노이즈 억제
        maxs.append(band.max(axis=2).mean(axis=1))
    glob = e_crop.mean(axis=(1, 2))
    return _l2(np.concatenate(means + maxs + [glob], axis=0).astype(np.float32))


def _estimate_cup_box_from_diff(
    e_cup: np.ndarray,
    e_empty_med: Optional[np.ndarray],
) -> Tuple[int, int, int, int]:
    """빈 구역 중앙값 대비 변화량(또는 경계 대비)으로 64x64 기준 타이트한 컵 박스 (u0, v0, w, h)를 찾는다."""
    if e_empty_med is not None:
        diff = np.linalg.norm(e_cup - e_empty_med, axis=0).astype(np.float32)  # (64, 64)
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


def _solve_balanced_ridge(
    X: np.ndarray,
    y_idx: np.ndarray,
    num_classes: int,
    reg_lambda: float = 0.18,
    sample_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """클래스 균형 닫힌해 Ridge 회귀: W = (X^T S X + λI)^-1 (X^T S Y)."""
    n, d = X.shape
    sw = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)

    weights = np.zeros(n, dtype=np.float64)
    for c in range(num_classes):
        mask = y_idx == c
        if mask.any():
            denom = float(sw[mask].sum())
            if denom > 1e-12:
                weights[mask] = sw[mask] / (float(num_classes) * denom)

    w_sum = float(weights.sum())
    if w_sum > 1e-12:
        mean_vec = (weights @ X.astype(np.float64) / w_sum).astype(np.float32)
    else:
        mean_vec = X.mean(axis=0).astype(np.float32)
    Xc = (X - mean_vec).astype(np.float64)

    ones = np.ones((n, 1), dtype=np.float64)
    Xa = np.concatenate([Xc, ones], axis=1)
    Y = np.zeros((n, num_classes), dtype=np.float64)
    Y[np.arange(n), y_idx] = 1.0

    Xw = Xa * weights[:, None]
    A = Xw.T @ Xa
    tr_cov = float(np.trace(A[:d, :d]))
    eff_lambda = max(1e-5, float(reg_lambda) * max(tr_cov, 1e-4) / float(max(1, num_classes)))
    diag_idx = np.arange(d)
    A[diag_idx, diag_idx] += eff_lambda
    B = Xw.T @ Y
    try:
        theta = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        theta = np.linalg.pinv(A) @ B
    W = theta[:d, :].astype(np.float32)
    b = theta[d, :].astype(np.float32)
    return mean_vec, W, b


class CheckLidHead:
    """보조 `check_lid` 구역 전용 Where+What 분리 Zero-Torch 판별기 (`check_lid_manifold_v3`)."""

    def __init__(
        self,
        reg_lambda: float = 0.18,
        temperature: float = 0.22,
        max_samples_per_class: int = 40,
        open_safety_margin: float = 0.06,
        k_sub: int = 4,
        scan_stride: int = 2,
        stage0: Optional[PureNumpyStage0] = None,
    ) -> None:
        self.reg_lambda = float(reg_lambda)
        self.temperature = float(temperature)
        self.max_samples_per_class = int(max_samples_per_class)
        self.open_safety_margin = float(open_safety_margin)
        self.k_sub = int(k_sub)
        self.scan_stride = int(scan_stride)
        self.stage0 = stage0 if stage0 is not None else PureNumpyStage0()

        # 세션 내 원본 Stage-0 맵 캐시 (재정렬·재보정용)
        self.raw_maps: Dict[str, List[np.ndarray]] = {}
        # 저장/복원 및 증분 학습용 특징 캐시
        self.raw_man_samples: Dict[str, List[np.ndarray]] = {}   # closed/open -> [(8, 140), ...]
        self.raw_head_samples: Dict[str, List[np.ndarray]] = {}  # closed/open -> [(8, 260), ...]
        self.full_bases: Dict[str, List[np.ndarray]] = {}        # empty/closed/open -> [(140,), ...] (중복 경고·카운트)
        self.empty_map_med: Optional[np.ndarray] = None          # (20, 64, 64) float32
        self.empty_min_resids: List[float] = []

        # 1단계: Where + OOD (단일 컵 매니폴드 PCA 잔차)
        self.win_wh: Tuple[int, int] = (32, 36)
        self.mu_man: Optional[np.ndarray] = None
        self.Uk: Optional[np.ndarray] = None
        self.ood_resid_thresh: float = 0.34
        self.cup_resid_med: float = 0.05

        # 2단계: What (정렬된 컵 창 기준 closed vs open 2-클래스 닫힌해 Ridge)
        self.active_classes: List[str] = []
        self.cup_classes: List[str] = []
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
        if len(self.cup_classes) >= 2 and self.W is not None and has_where:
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

    def _extract_stage0_norm(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[0] != 128 or rgb.shape[1] != 128:
            rgb128 = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
        else:
            rgb128 = rgb
        # cup_manifold.py와 동일한 원시 Stage-0 응답 사용 (저분산 색채널 과증폭 잡음 방지)
        return self.stage0.retina_response(rgb128).astype(np.float32, copy=False)

    def _crop_augmented_pair(
        self,
        e_norm: np.ndarray,
        u0: int,
        v0: int,
        bw: int,
        bh: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """정렬된 (u0, v0, bw, bh) 컵 창에서 8개 증강 뷰의 (Where 140D, What 260D) 쌍을 추출한다."""
        crop = e_norm[:, v0 : v0 + bh, u0 : u0 + bw]
        c_flip = _hflip_map(crop)
        man_vecs: List[np.ndarray] = []
        head_vecs: List[np.ndarray] = []
        for dy, dx in _ALIGN_SHIFTS:
            sc = _shift_map(crop, dy, dx)
            man_vecs.append(_pool_where_map(sc))
            head_vecs.append(_pool_head_map(sc))
        for dy, dx in _ALIGN_HFLIP_SHIFTS:
            sc = _shift_map(c_flip, dy, dx)
            man_vecs.append(_pool_where_map(sc))
            head_vecs.append(_pool_head_map(sc))
        return np.stack(man_vecs, axis=0).astype(np.float32), np.stack(head_vecs, axis=0).astype(np.float32)

    def _scan_where(
        self,
        e_norm: np.ndarray,
        bw: int,
        bh: int,
        mu: np.ndarray,
        Uk: np.ndarray,
    ) -> Tuple[float, Tuple[int, int, int, int], np.ndarray]:
        """O(1) 2D 적분 이미지로 전 화면을 스캔해 컵 매니폴드 직교 잔차가 최소인 창을 찾는다."""
        ii = np.zeros((20, 65, 65), dtype=np.float32)
        ii[:, 1:, 1:] = np.cumsum(np.cumsum(e_norm, axis=1), axis=2)
        ys = np.arange(0, 64 - bh + 1, self.scan_stride, dtype=np.int32)
        xs = np.arange(0, 64 - bw + 1, self.scan_stride, dtype=np.int32)
        if len(ys) == 0:
            ys = np.array([0], dtype=np.int32)
        if len(xs) == 0:
            xs = np.array([0], dtype=np.int32)
        ny, nx = len(ys), len(xs)
        nb = CHECK_LID_N_BANDS
        bands = np.empty((nb, 20, ny, nx), dtype=np.float32)
        for r in range(nb):
            dy0 = (r * bh) // nb
            dy1 = max(dy0 + 1, ((r + 1) * bh) // nb)
            y0, y1 = ys + dy0, ys + dy1
            bands[r] = (
                ii[:, y1[:, None], (xs + bw)[None, :]]
                - ii[:, y0[:, None], (xs + bw)[None, :]]
                - ii[:, y1[:, None], xs[None, :]]
                + ii[:, y0[:, None], xs[None, :]]
            ) / float((dy1 - dy0) * bw)
        b_arr = bands.reshape(nb, 20, ny * nx).transpose(2, 0, 1)
        feats = _l2(
            np.concatenate([b_arr, b_arr.mean(axis=1, keepdims=True)], axis=1).reshape(ny * nx, -1),
            axis=1,
        )
        d = feats - mu
        coeff = d @ Uk
        resid_sq = np.sum((d - coeff @ Uk.T) ** 2, axis=1)
        resids = np.sqrt(np.maximum(resid_sq, 0.0))
        bi = int(np.argmin(resids))
        gy, gx = divmod(bi, nx)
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

        new_maps = [self._extract_stage0_norm(f) for f in frames_rgb]
        new_bases = [_pool_where_map(m) for m in new_maps]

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

        if replace:
            self.raw_maps[cls] = list(new_maps)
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
                for m in new_maps:
                    if self.mu_man is not None and self.Uk is not None:
                        _, (u0, v0, _, _), _ = self._scan_where(m, bw, bh, self.mu_man, self.Uk)
                    else:
                        bu0, bv0, bw_i, bh_i = _estimate_cup_box_from_diff(m, self.empty_map_med)
                        u0 = max(0, min(64 - bw, int(round(bu0 + 0.5 * bw_i - 0.5 * bw))))
                        v0 = max(0, min(64 - bh, int(round((bv0 + bh_i) - bh))))
                    mg, hg = self._crop_augmented_pair(m, u0, v0, bw, bh)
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
            self.full_bases.setdefault(cls, []).extend(new_bases)
            if len(self.raw_maps[cls]) > self.max_samples_per_class:
                self.raw_maps[cls] = self.raw_maps[cls][-self.max_samples_per_class :]

        if len(self.full_bases.get(cls, [])) > self.max_samples_per_class:
            self.full_bases[cls] = self.full_bases[cls][-self.max_samples_per_class :]

        self._refit()

        # 등록 클래스 자체 일관성(self_sim) 계산
        bases = self.full_bases.get(cls, [])
        if bases:
            bmat = np.stack(bases, axis=0)
            cent = _l2(bmat.mean(axis=0))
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

        # 모든 등록 컵 프레임에서 개별 컵 박스 추정
        per_cls_boxes: Dict[str, List[Tuple[int, int, int, int]]] = {}
        all_ws: List[int] = []
        all_hs: List[int] = []
        for c in cup_map_classes:
            bxs = [_estimate_cup_box_from_diff(m, self.empty_map_med) for m in self.raw_maps[c]]
            per_cls_boxes[c] = bxs
            all_ws.extend(b[2] for b in bxs)
            all_hs.extend(b[3] for b in bxs)

        # 폭은 중앙값, 높이는 75백분위수(뚜껑+빨대 높이 포함)로 대표 창 결정
        bw = int(np.clip(round(float(np.median(all_ws))), 18, 56))
        bh = int(np.clip(round(float(np.percentile(all_hs, 75))), 20, 60))
        self.win_wh = (bw, bh)

        # 하단(컵 몸통 끝 v1) 정렬: closed와 open의 컵 몸통을 정확히 같은 하단 띠에 고정하고,
        # 상단 띠에는 closed(뚜껑+빨대) vs open(빈 공간)이 정확히 대조되도록 배치한다.
        for c in cup_map_classes:
            man_list: List[np.ndarray] = []
            head_list: List[np.ndarray] = []
            for m, (bu0, bv0, bw_i, bh_i) in zip(self.raw_maps[c], per_cls_boxes[c]):
                cx = bu0 + 0.5 * bw_i
                v_bot = bv0 + bh_i
                u0 = max(0, min(64 - bw, int(round(cx - 0.5 * bw))))
                v0 = max(0, min(64 - bh, int(round(v_bot - bh))))
                mg, hg = self._crop_augmented_pair(m, u0, v0, bw, bh)
                man_list.append(mg)
                head_list.append(hg)
            self.raw_man_samples[c] = man_list
            self.raw_head_samples[c] = head_list

    def _fit_where_subspace(self, man_groups: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        Xm = np.concatenate(man_groups, axis=0).astype(np.float32)
        mu = Xm.mean(axis=0).astype(np.float32)
        _, s, vt = np.linalg.svd(Xm - mu, full_matrices=False)
        k = min(self.k_sub, len(s))
        Uk = vt[:k].T.astype(np.float32)
        return mu, Uk

    @staticmethod
    def _calibrate_ood_thresh(cup_resids: Sequence[float], emp_resids: Sequence[float]) -> float:
        r_cup_hi = float(np.percentile(cup_resids, 95)) if cup_resids else 0.15
        if emp_resids:
            r_emp_lo = float(np.percentile(emp_resids, 10))
            if r_emp_lo > r_cup_hi + 0.04:
                # 컵 최대 잔차와 빈 구역 최소 잔차 사이 안전 마진 (컵 흔들림 여유 0.45 : 빈 구역 방어 0.55)
                tau = 0.45 * r_cup_hi + 0.55 * r_emp_lo
                return float(np.clip(tau, r_cup_hi + 0.06, 0.58))
        return float(np.clip(max(0.18, r_cup_hi + 0.12), 0.18, 0.45))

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
                self.class_centroids[c] = _l2(np.stack(bases, axis=0).mean(axis=0))

        # 컵 클래스가 아직 없으면(empty만 등록) Where/What 미학습 상태로 종료
        if not self.cup_classes:
            self.mu_man = None
            self.Uk = None
            self.mean_vec = None
            self.W = None
            self.b = None
            self.cv_acc = None
            self.fit_ms = (time.perf_counter() - t0) * 1000.0
            return

        # 1단계: Where + OOD 단일 컵 매니폴드 적합
        all_cup_man = [grp for c in self.cup_classes for grp in self.raw_man_samples[c]]
        self.mu_man, self.Uk = self._fit_where_subspace(all_cup_man)

        # 등록된 컵 vs 빈 구역의 Where 잔차 분포로 OOD 임계값 자동 보정 (하드코딩 제거)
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
                    r_v = float(np.linalg.norm(d - (d @ self.Uk) @ self.Uk.T))
                    cup_resids.append(r_v)
        self.cup_resid_med = float(np.median(cup_resids)) if cup_resids else 0.05

        if len(self.raw_maps.get("empty", [])) > 0:
            self.empty_min_resids = [
                self._scan_where(m, bw, bh, self.mu_man, self.Uk)[0] for m in self.raw_maps["empty"]
            ]
        self.ood_resid_thresh = self._calibrate_ood_thresh(cup_resids, self.empty_min_resids)

        # 2단계: What — closed vs open 2-클래스 닫힌해 균형 Ridge
        if len(self.cup_classes) < 2:
            self.mean_vec = None
            self.W = None
            self.b = None
            self.cv_acc = None
            self.fit_ms = (time.perf_counter() - t0) * 1000.0
            return

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        cup_groups: List[Tuple[int, int, np.ndarray]] = []
        for ci, c in enumerate(self.cup_classes):
            for local_idx, grp in enumerate(self.raw_head_samples[c]):
                xs.append(grp)
                ys.append(np.full(grp.shape[0], ci, dtype=np.int32))
                cup_groups.append((ci, local_idx, grp))

        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        self.cv_acc, outliers = self._compute_logo_cv(cup_groups)
        self.suspected_mislabels = outliers

        # 1-step 강건 가중치 감쇠: 클래스당 4장 이상일 때 LOGO가 반대 클래스로 강하게(>=0.80) 확신하는
        # 실수 오라벨 1장이 전체 Ridge 경계를 망가뜨리지 않도록 가중치를 0.20으로 낮춰 재적합한다.
        cls_counts = {ci: len(self.raw_head_samples[c]) for ci, c in enumerate(self.cup_classes)}
        bad_keys = {
            (o["class_name"], int(o["sample_index"]))
            for o in outliers
            if float(o["pred_prob"]) >= 0.80
        }
        if bad_keys:
            sw_parts = []
            for ci, local_idx, grp in cup_groups:
                c_name = self.cup_classes[ci]
                w_val = 0.20 if (cls_counts[ci] >= 4 and (c_name, local_idx) in bad_keys) else 1.0
                sw_parts.append(np.full(grp.shape[0], w_val, dtype=np.float64))
            sample_w = np.concatenate(sw_parts, axis=0)
        else:
            sample_w = None

        self.mean_vec, self.W, self.b = _solve_balanced_ridge(
            X, y, num_classes=len(self.cup_classes), reg_lambda=self.reg_lambda, sample_weights=sample_w
        )
        self.fit_ms = (time.perf_counter() - t0) * 1000.0

    def _compute_logo_cv(
        self,
        cup_groups: List[Tuple[int, int, np.ndarray]],
    ) -> Tuple[Optional[float], List[dict]]:
        """원본 프레임 단위 LOGO 교차검증 (Stage-1 empty OOD 분리 + Stage-2 closed/open 분류 통합 평가)."""
        num_cup = len(self.cup_classes)
        counts = [0] * num_cup
        for ci, _, _ in cup_groups:
            counts[ci] += 1
        if any(cnt < 2 for cnt in counts):
            return None, []

        total = len(cup_groups)
        folds = [[i] for i in range(total)] if total <= 10 else [list(range(f, total, 5)) for f in range(5)]

        correct = 0
        evaluated = 0
        outliers: List[dict] = []
        for val_indices in folds:
            val_set = set(val_indices)
            tr_x = []
            tr_y = []
            present = set()
            for i, (ci, _, grp) in enumerate(cup_groups):
                if i not in val_set:
                    tr_x.append(grp)
                    tr_y.append(np.full(grp.shape[0], ci, dtype=np.int32))
                    present.add(ci)
            if len(present) < num_cup:
                continue
            mu, W, b = _solve_balanced_ridge(
                np.concatenate(tr_x, axis=0),
                np.concatenate(tr_y, axis=0),
                num_classes=num_cup,
                reg_lambda=self.reg_lambda,
            )
            for vi in val_indices:
                ci, local_idx, grp = cup_groups[vi]
                logits = (grp[0] - mu) @ W + b
                probs = _softmax(logits, temp=self.temperature)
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

        # 빈 구역(empty) 샘플도 Stage-1 OOD 임계값으로 함께 검증
        for e_r in self.empty_min_resids:
            if e_r >= self.ood_resid_thresh:
                correct += 1
            evaluated += 1

        if evaluated == 0:
            return None, []
        return round(float(correct) / float(evaluated), 4), outliers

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

        e_norm = self._extract_stage0_norm(rgb)

        # 컵 클래스 없이 empty만 등록된 초기 상태
        if self.mu_man is None or self.Uk is None or not self.cup_classes:
            q_full = _pool_where_map(e_norm)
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
        best_resid, (u0, v0, _, _), _ = self._scan_where(e_norm, bw, bh, self.mu_man, self.Uk)

        if best_resid >= self.ood_resid_thresh:
            # 구역 내에 등록된 컵이 없음 -> 빈 구역(no_cup)으로 깔끔히 판정 (열림과 충돌 0)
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

        # 컵 클래스 1개만 등록된 상태 (예: closed만, 또는 empty + closed)
        if len(self.cup_classes) == 1 or self.W is None or self.mean_vec is None or self.b is None:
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

        # 2단계: What — 찾아낸 정렬 컵 창 (u0, v0, bw, bh) 위에서 `closed vs open` 2-클래스 닫힌해 Ridge
        cup_crop = e_norm[:, v0 : v0 + bh, u0 : u0 + bw]
        q_head = _pool_head_map(cup_crop)
        logits = (q_head - self.mean_vec) @ self.W + self.b
        p_cup_arr = _softmax(logits, temp=self.temperature)

        # Stage-1 통과 확신도를 반영해 아주 작은 residual empty 확률 부여 (probs 합 = 1.0)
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
        conf = p1
        ambiguous_lid = False
        if top1_cls == "open" and ("closed" in probs) and (p1 - float(probs["closed"]) < self.open_safety_margin):
            chosen_cls = "closed"
            conf = max(float(probs["closed"]), 0.5 * (p1 + float(probs["closed"])))
            ambiguous_lid = True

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
            "format": np.array([HEAD_FORMAT]),
            "reg_lambda": np.array([self.reg_lambda], dtype=np.float32),
            "temperature": np.array([self.temperature], dtype=np.float32),
            "open_safety_margin": np.array([self.open_safety_margin], dtype=np.float32),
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
        data = np.load(p, allow_pickle=True)
        fmt = str(data["format"][0]) if "format" in data.files else ""
        if fmt != HEAD_FORMAT:
            return False
        if "reg_lambda" in data.files:
            self.reg_lambda = float(data["reg_lambda"][0])
        if "temperature" in data.files:
            self.temperature = float(data["temperature"][0])
        if "open_safety_margin" in data.files:
            self.open_safety_margin = float(data["open_safety_margin"][0])
        if "k_sub" in data.files:
            self.k_sub = int(data["k_sub"][0])
        if "scan_stride" in data.files:
            self.scan_stride = int(data["scan_stride"][0])
        if "win_wh" in data.files:
            wh = data["win_wh"]
            self.win_wh = (int(wh[0]), int(wh[1]))
        if "ood_resid_thresh" in data.files:
            saved_ood = float(data["ood_resid_thresh"][0])
        else:
            saved_ood = None

        self.raw_maps = {}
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
                    self.raw_man_samples[c] = [ma[i] for i in range(ma.shape[0])]
                    self.raw_head_samples[c] = [ha[i] for i in range(ha.shape[0])]

        self._refit()
        if saved_ood is not None:
            self.ood_resid_thresh = saved_ood
        return self.is_ready
