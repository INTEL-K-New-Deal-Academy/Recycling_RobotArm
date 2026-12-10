"""DTRA 본질 단순화 배경 무관 공명 엔진 (`vision/cup_manifold.py`).

Zero-Torch 순수 NumPy 구현 (수동 휴리스틱 게이트 0개, 역전파 0회):
  1. 단일 컵 매니폴드 Where + OOD (PCA 부분공간 잔차):
     - Stage-0 망막 특징(20ch, 64x64)을 좌우 불변 세로 6단 + 전역 140차원(`VB6+Global`)으로 압축하고,
       2D 적분 이미지(Integral Image)로 전 화면을 O(1) 스캔하여 SVD 부분공간 직교 잔차
       `resid = ||(z - mu) - ((z - mu) @ Uk) @ Uk.T||`가 가장 작은 컵 위치를 찾는다.
  2. 닫힌해 클래스 균형 Ridge 회귀 (Fine-Grained 상태 분류):
     - 매니폴드를 통과한 컵 후보에 대해 상단 정렬 `VB6+Global` 특징으로 뚜껑 O/X 등 세부 상태를
       닫힌해 선형 헤드로 판별한다. 같은 `cup_type`의 뚜껑 O/X 쌍이 경쟁할 때는 상단 3단(뚜껑·림·빨대)
       전용 닫힌해 Ridge 헤드로 몸통 로고 회전 영향을 배제한다.
  3. 선택적 비컵(오답) 1클릭 차단:
     - 사용자가 `[✕ 컵 아님]`을 등록하면 같은 140D 공간에 오답 예시를 저장해 1-NN 경쟁으로 즉시 차단한다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

MANIFOLD_N_BANDS = 6
MANIFOLD_FEAT_DIM = 20 * (MANIFOLD_N_BANDS + 1)  # 140D (VB6 + Global)
_ENROLL_SHIFTS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (0, -2),
    (0, 2),
    (-3, 0),
    (3, 0),
)


def _l2(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    return (x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)).astype(np.float32)


def _hflip_stage0(e: np.ndarray) -> np.ndarray:
    ef = e[:, :, ::-1].copy()
    ef[[5, 7, 9, 11]] = ef[[7, 5, 11, 9]]  # ±45° Gabor 채널 대칭 교환
    return ef


def _shift_stage0(e: np.ndarray, dy: int, dx: int) -> np.ndarray:
    if dy == 0 and dx == 0:
        return e
    _, h, w = e.shape
    py, px = abs(dy), abs(dx)
    pad = np.pad(e, ((0, 0), (py, py), (px, px)), mode="edge")
    return pad[:, py - dy : py - dy + h, px - dx : px - dx + w]


def pool_vbands(e: np.ndarray, n_bands: int = MANIFOLD_N_BANDS) -> np.ndarray:
    """(20, H, W) Stage-0 맵에서 좌우 불변 세로 N단 + 전역 = 20*(N+1) 차원 L2 정규화 벡터를 추출한다."""
    h = int(e.shape[1])
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    parts = [e[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :].mean(axis=(1, 2)) for r in range(n_bands)]
    parts.append(e.mean(axis=(1, 2)))
    return _l2(np.concatenate(parts, axis=0).astype(np.float32))


def pool_top_bands(e: np.ndarray, n_bands: int = MANIFOLD_N_BANDS, top_k: int = 3) -> np.ndarray:
    """상단 정렬 (20, 64, W) 맵에서 상단 top_k단(뚜껑·림·빨대 구역, 기본 60D)만 추출한다."""
    h = int(e.shape[1])
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    k = min(top_k, n_bands)
    parts = [e[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :].mean(axis=(1, 2)) for r in range(k)]
    return _l2(np.concatenate(parts, axis=0).astype(np.float32))


def solve_balanced_ridge(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    reg: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """클래스 균형 닫힌해 Ridge 회귀: W = (X^T S X + λI)^-1 (X^T S Y)."""
    n, d = X.shape
    mu = X.mean(axis=0).astype(np.float32)
    Xc = (X - mu).astype(np.float64)
    w = np.zeros(n, dtype=np.float64)
    for c in range(k):
        m = y == c
        if m.any():
            w[m] = 1.0 / (float(k) * float(int(m.sum())))
    Xa = np.concatenate([Xc, np.ones((n, 1), dtype=np.float64)], axis=1)
    Y = np.zeros((n, k), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    Xw = Xa * w[:, None]
    A = Xw.T @ Xa
    eff_lam = max(1e-5, float(reg) * max(float(np.trace(A[:d, :d])), 1e-4) / float(max(1, k)))
    A[np.arange(d), np.arange(d)] += eff_lam
    B = Xw.T @ Y
    try:
        theta = np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        theta = np.linalg.pinv(A) @ B
    return mu, theta[:d].astype(np.float32), theta[d].astype(np.float32)


def estimate_auto_box64(e_maps: Sequence[np.ndarray]) -> Tuple[int, int, int, int]:
    """좌·우 배경 경계 대비 중앙값 맵의 2차 모멘트로 64x64 기준 대표 물체 창 (u0, v0, w, h)을 추정한다."""
    sals = []
    for e in e_maps:
        l_med = np.median(e[:, :, :4], axis=2, keepdims=True)
        r_med = np.median(e[:, :, -4:], axis=2, keepdims=True)
        sals.append(np.minimum(np.linalg.norm(e - l_med, axis=0), np.linalg.norm(e - r_med, axis=0)))
    med_sal = np.median(np.stack(sals, axis=0), axis=0)
    w_map = np.maximum(med_sal - float(np.percentile(med_sal, 40)), 0.0)
    tot = float(w_map.sum()) + 1e-8
    xs = np.arange(64, dtype=np.float32)[None, :]
    ys = np.arange(64, dtype=np.float32)[:, None]
    cx = float((w_map * xs).sum() / tot)
    cy = float((w_map * ys).sum() / tot)
    sx = float(np.sqrt(((w_map * (xs - cx) ** 2).sum()) / tot))
    sy = float(np.sqrt(((w_map * (ys - cy) ** 2).sum()) / tot))
    w = int(np.clip(round(2.8 * sx), 20, 52))
    h = int(np.clip(round(3.4 * sy), 24, 62))
    u0 = max(0, min(64 - w, int(round(cx - w / 2.0))))
    v0 = max(0, min(64 - h, int(round(cy - h / 2.0))))
    return u0, v0, w, h


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    aa = max(1, a[2] - a[0]) * max(1, a[3] - a[1])
    ab = max(1, b[2] - b[0]) * max(1, b[3] - b[1])
    return float(inter) / float(aa + ab - inter)


@dataclass
class ManifoldHit:
    label: str
    is_cup: bool
    resid: float
    confidence: float
    margin: float
    bbox128: Tuple[int, int, int, int]
    center_xy: Tuple[float, float]
    neg_rejected: bool = False


class ManifoldRidgeEngine:
    """140D `VB6+Global` 단일 매니폴드 PCA 잔차 + 닫힌해 균형 Ridge 엔진."""

    def __init__(
        self,
        n_bands: int = MANIFOLD_N_BANDS,
        k_sub: int = 4,
        ood_resid_thresh: float = 0.250,
        reg_lambda: float = 0.20,
        scan_stride: int = 2,
        max_neg_feats: int = 256,
    ) -> None:
        self.n_bands = int(n_bands)
        self.k_sub = int(k_sub)
        self.ood_resid_thresh = float(ood_resid_thresh)
        self.reg_lambda = float(reg_lambda)
        self.scan_stride = int(scan_stride)
        self.max_neg_feats = int(max_neg_feats)

        # 슬롯별 원시 Stage-0 특징 누적 저장소 (재등록/교체·부분공간 재계산용)
        self.pos_man: Dict[str, np.ndarray] = {}      # label -> (N_aug, 140)
        self.pos_head: Dict[str, np.ndarray] = {}     # label -> (N_aug, 140)
        self.pos_top: Dict[str, np.ndarray] = {}      # label -> (N_aug, 60)
        self.pos_meta: Dict[str, dict] = {}           # label -> {"cup_type", "has_lid", ...}
        self.pos_boxes: Dict[str, List[Tuple[int, int]]] = {}  # label -> [(w, h), ...]
        self.pos_raw_counts: Dict[str, int] = {}      # label -> 원본 등록 프레임 수 (1-shot 소표본 자유도 보정용)
        self.neg_slots: Dict[str, np.ndarray] = {}    # neg_label -> (M, 140)

        # 적합된 매니폴드·헤드 파라미터
        self.cup_labels: List[str] = []
        self.win_wh: Tuple[int, int] = (36, 52)
        self.mu_man: Optional[np.ndarray] = None
        self.Uk: Optional[np.ndarray] = None
        self.pos_all_mat: Optional[np.ndarray] = None
        self.class_centroids: Optional[np.ndarray] = None
        self.mu_ridge: Optional[np.ndarray] = None
        self.W_ridge: Optional[np.ndarray] = None
        self.b_ridge: Optional[np.ndarray] = None
        # 동일 cup_type 내 뚜껑 O/X 전용 상단 3단(60D) 닫힌해 Ridge 헤드
        self.lid_pair_heads: Dict[str, Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]] = {}
        self.neg_all_mat: Optional[np.ndarray] = None

    @property
    def is_ready(self) -> bool:
        return self.mu_man is not None and self.Uk is not None and len(self.cup_labels) > 0

    def _compute_integral(self, e_side: np.ndarray) -> np.ndarray:
        ii = np.zeros((20, 65, 65), dtype=np.float32)
        ii[:, 1:, 1:] = np.cumsum(np.cumsum(e_side.astype(np.float32, copy=False), axis=1), axis=2)
        return ii

    def _scan_windows(self, e_side: np.ndarray, w: int, h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """O(1) 2D 적분 이미지로 모든 (u0, v0) 창의 140D `VB6+Global` 특징을 한 번에 계산한다."""
        ii = self._compute_integral(e_side)
        ys = np.arange(0, 64 - h + 1, self.scan_stride, dtype=np.int32)
        xs = np.arange(0, 64 - w + 1, self.scan_stride, dtype=np.int32)
        if len(ys) == 0:
            ys = np.array([0], dtype=np.int32)
        if len(xs) == 0:
            xs = np.array([0], dtype=np.int32)
        ny, nx = len(ys), len(xs)
        bands = np.empty((self.n_bands, 20, ny, nx), dtype=np.float32)
        for r in range(self.n_bands):
            dy0 = (r * h) // self.n_bands
            dy1 = max(dy0 + 1, ((r + 1) * h) // self.n_bands)
            y0, y1 = ys + dy0, ys + dy1
            bands[r] = (
                ii[:, y1[:, None], (xs + w)[None, :]]
                - ii[:, y0[:, None], (xs + w)[None, :]]
                - ii[:, y1[:, None], xs[None, :]]
                + ii[:, y0[:, None], xs[None, :]]
            ) / float((dy1 - dy0) * w)
        b_arr = bands.reshape(self.n_bands, 20, ny * nx).transpose(2, 0, 1)
        feats = _l2(
            np.concatenate([b_arr, b_arr.mean(axis=1, keepdims=True)], axis=1).reshape(ny * nx, -1),
            axis=1,
        )
        return feats, xs, ys

    def _pca_residuals(self, Z: np.ndarray) -> np.ndarray:
        assert self.mu_man is not None and self.Uk is not None
        d = Z - self.mu_man
        coeff = d @ self.Uk
        resid_sq = np.sum((d - coeff @ self.Uk.T) ** 2, axis=1)
        return np.sqrt(np.maximum(resid_sq, 0.0)).astype(np.float32)

    def enroll_slot(
        self,
        label: str,
        e_maps: Sequence[np.ndarray],
        boxes64: Optional[Sequence[Optional[Tuple[int, int, int, int]]]] = None,
        *,
        is_cup: bool = True,
        cup_type: str = "paper_cup",
        has_lid: Optional[bool] = None,
        replace: bool = False,
    ) -> None:
        if not e_maps:
            return

        if not is_cup:
            neg_vecs: List[np.ndarray] = []
            for idx, e in enumerate(e_maps):
                # 1) 현재 컵 매니폴드에서 오탐(최소 잔차)하는 창을 직접 수확 (Hard-Negative)
                if self.is_ready:
                    w_c, h_c = self.win_wh
                    feats, xs, ys = self._scan_windows(e, w_c, h_c)
                    resids = self._pca_residuals(feats)
                    bi = int(np.argmin(resids))
                    neg_vecs.append(feats[bi])
                    gy, gx = divmod(bi, len(xs))
                    u0, v0 = int(xs[gx]), int(ys[gy])
                    crop_hn = e[:, v0 : v0 + h_c, u0 : u0 + w_c]
                    neg_vecs.append(pool_vbands(_hflip_stage0(crop_hn), self.n_bands))
                # 2) 검출된 물체 박스 자체의 140D 특징도 함께 저장
                bx = None if (boxes64 is None or idx >= len(boxes64)) else boxes64[idx]
                if bx is not None:
                    u0, v0, u1, v1 = bx
                    w_b = max(8, u1 - u0 + 1)
                    h_b = max(8, v1 - v0 + 1)
                    crop_b = e[:, v0 : min(64, v0 + h_b), u0 : min(64, u0 + w_b)]
                    if crop_b.shape[1] >= 4 and crop_b.shape[2] >= 4:
                        neg_vecs.append(pool_vbands(crop_b, self.n_bands))
                        neg_vecs.append(pool_vbands(_hflip_stage0(crop_b), self.n_bands))
            if not neg_vecs:
                return
            arr = np.stack(neg_vecs, axis=0).astype(np.float32)
            if (not replace) and (label in self.neg_slots):
                arr = np.concatenate([self.neg_slots[label], arr], axis=0)
            # 코사인 중복 억제 + 상한 유지 (최신 1클릭 우선 보존)
            kept: List[np.ndarray] = []
            for v in reversed(arr):
                if not kept or float(max(float(np.dot(v, k)) for k in kept)) < 0.992:
                    kept.append(v)
                    if len(kept) >= self.max_neg_feats:
                        break
            kept.reverse()
            self.neg_slots[label] = np.stack(kept, axis=0).astype(np.float32)
            self._refit()
            return

        # Positive cup slot — 각 프레임별로 배경 경계 대비 2차 모멘트(estimate_auto_box64)를 구해
        # 컵을 좌우/상하로 옮겨 찍어도 매 프레임이 자기 컵 중심으로 정확히 정렬되도록 크롭한다.
        per_boxes = [estimate_auto_box64([e]) for e in e_maps]
        bw = int(np.clip(round(float(np.median([b[2] for b in per_boxes]))), 20, 52))
        bh = int(np.clip(round(float(np.median([b[3] for b in per_boxes]))), 24, 62))
        man_list: List[np.ndarray] = []
        head_list: List[np.ndarray] = []
        top_list: List[np.ndarray] = []
        wh_list: List[Tuple[int, int]] = []

        for e, (bu0, bv0, bw_i, bh_i) in zip(e_maps, per_boxes):
            cx_i = bu0 + 0.5 * bw_i
            cy_i = bv0 + 0.5 * bh_i
            u0 = max(0, min(64 - bw, int(round(cx_i - 0.5 * bw))))
            v0 = max(0, min(64 - bh, int(round(cy_i - 0.5 * bh))))
            wh_list.append((bw, bh))
            crop = e[:, v0 : v0 + bh, u0 : u0 + bw]
            crop_fh = e[:, 0:64, u0 : u0 + bw]
            for cf, cfh in ((crop, crop_fh), (_hflip_stage0(crop), _hflip_stage0(crop_fh))):
                for dy, dx in _ENROLL_SHIFTS:
                    man_list.append(pool_vbands(_shift_stage0(cf, dy, dx), self.n_bands))
                    sfh = _shift_stage0(cfh, dy, dx)
                    head_list.append(pool_vbands(sfh, self.n_bands))
                    top_list.append(pool_top_bands(sfh, self.n_bands, top_k=3))

        m_arr = np.stack(man_list, axis=0).astype(np.float32)
        h_arr = np.stack(head_list, axis=0).astype(np.float32)
        t_arr = np.stack(top_list, axis=0).astype(np.float32)

        raw_cnt = len(e_maps)
        if (not replace) and (label in self.pos_man):
            m_arr = np.concatenate([self.pos_man[label], m_arr], axis=0)
            h_arr = np.concatenate([self.pos_head[label], h_arr], axis=0)
            t_arr = np.concatenate([self.pos_top[label], t_arr], axis=0)
            wh_list = list(self.pos_boxes.get(label, [])) + wh_list
            raw_cnt = int(self.pos_raw_counts.get(label, 0)) + raw_cnt

        # 클래스당 최대 40프레임(=560 증강 뷰) 상한 유지
        max_views = 40 * 14
        if len(m_arr) > max_views:
            m_arr = m_arr[-max_views:]
            h_arr = h_arr[-max_views:]
            t_arr = t_arr[-max_views:]
        if len(wh_list) > 64:
            wh_list = wh_list[-64:]

        self.pos_man[label] = m_arr
        self.pos_head[label] = h_arr
        self.pos_top[label] = t_arr
        self.pos_boxes[label] = wh_list
        self.pos_raw_counts[label] = min(40, raw_cnt)
        self.pos_meta[label] = {"cup_type": str(cup_type), "has_lid": has_lid}
        self._refit()

    def _refit(self) -> None:
        self.cup_labels = list(self.pos_man.keys())
        if self.neg_slots:
            self.neg_all_mat = np.concatenate(list(self.neg_slots.values()), axis=0).astype(np.float32)
        else:
            self.neg_all_mat = None

        if not self.cup_labels:
            self.mu_man = None
            self.Uk = None
            self.pos_all_mat = None
            self.class_centroids = None
            self.mu_ridge = None
            self.W_ridge = None
            self.b_ridge = None
            self.lid_pair_heads = {}
            return

        # 대표 스캔 창 크기 (등록된 모든 긍정 컵 박스의 중앙값)
        all_wh = [wh for lbl in self.cup_labels for wh in self.pos_boxes.get(lbl, [])]
        if all_wh:
            med_w = int(np.clip(round(float(np.median([x[0] for x in all_wh]))), 16, 56))
            med_h = int(np.clip(round(float(np.median([x[1] for x in all_wh]))), 20, 62))
            self.win_wh = (med_w, med_h)

        # Principle 1: 단일 컵 매니폴드 SVD 부분공간 적합
        xm_list = [self.pos_man[lbl] for lbl in self.cup_labels]
        xh_list = [self.pos_head[lbl] for lbl in self.cup_labels]
        y_list = [np.full(len(self.pos_man[lbl]), ci, dtype=np.int32) for ci, lbl in enumerate(self.cup_labels)]

        Xm = np.concatenate(xm_list, axis=0)
        Xh = np.concatenate(xh_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        self.pos_all_mat = Xm
        self.mu_man = Xm.mean(axis=0).astype(np.float32)
        self.class_centroids = np.stack([_l2(self.pos_man[lbl].mean(axis=0)) for lbl in self.cup_labels], axis=0)
        _, s, vt = np.linalg.svd(Xm - self.mu_man, full_matrices=False)
        # 1-shot(단일 프레임 증강)은 유효 랭크가 낮으므로 에너지 92% 또는 k_sub 중 작은 차원 선택
        k = min(self.k_sub, len(s))
        self.Uk = vt[:k].T.astype(np.float32)

        # Principle 2: 전체 긍정 컵 닫힌해 균형 Ridge 헤드
        if len(self.cup_labels) >= 2:
            self.mu_ridge, self.W_ridge, self.b_ridge = solve_balanced_ridge(
                Xh, y, k=len(self.cup_labels), reg=self.reg_lambda
            )
        else:
            self.mu_ridge = None
            self.W_ridge = None
            self.b_ridge = None

        # 동일 cup_type 내 뚜껑 O/X 쌍 전용 상단 3단(60D) 닫힌해 Ridge 헤드 (몸통 로고 회전 불변)
        self.lid_pair_heads = {}
        by_type: Dict[str, List[str]] = {}
        for lbl in self.cup_labels:
            meta = self.pos_meta.get(lbl, {})
            if meta.get("has_lid") is not None:
                by_type.setdefault(str(meta.get("cup_type", "paper_cup")), []).append(lbl)
        for ctype, lbls in by_type.items():
            lids = {bool(self.pos_meta[l]["has_lid"]) for l in lbls}
            if len(lbls) >= 2 and len(lids) == 2:
                xt = np.concatenate([self.pos_top[l] for l in lbls], axis=0)
                yt = np.concatenate([np.full(len(self.pos_top[l]), i, dtype=np.int32) for i, l in enumerate(lbls)], axis=0)
                mu_t, W_t, b_t = solve_balanced_ridge(xt, yt, k=len(lbls), reg=self.reg_lambda)
                self.lid_pair_heads[ctype] = (list(lbls), mu_t, W_t, b_t)

    def predict(
        self,
        e_side: np.ndarray,
        *,
        max_objects: int = 5,
        ior_iou_thresh: float = 0.35,
    ) -> Tuple[List[ManifoldHit], Dict[str, Any]]:
        """단일 Stage-0 맵 위에서 O(1) 매니폴드 스캔 + 닫힌해 Ridge 분류를 수행한다."""
        if not self.is_ready:
            return [], {"mode": "manifold_ridge_unready"}

        w, h = self.win_wh
        feats, xs, ys = self._scan_windows(e_side, w, h)
        resids = self._pca_residuals(feats)
        nx = len(xs)

        order = np.argsort(resids)
        best_resid = float(resids[order[0]])
        total_raw = sum(int(self.pos_raw_counts.get(l, 1)) for l in self.cup_labels)
        # 소표본(1~2장 단일 배경 등록)은 PCA 부분공간이 조명·배경 분산을 아직 학습하지 못하므로 자유도 여유를 반영한다.
        eff_thresh = self.ood_resid_thresh + (0.12 if total_raw <= 2 else 0.0)
        dbg: Dict[str, Any] = {
            "mode": "manifold_vb6_ridge",
            "win_wh": [w, h],
            "best_resid": round(best_resid, 4),
            "ood_thresh": round(eff_thresh, 4),
        }

        kept: List[ManifoldHit] = []
        for idx_flat in order:
            r_val = float(resids[idx_flat])
            if r_val >= eff_thresh:
                break
            gy, gx = divmod(int(idx_flat), nx)
            u0, v0 = int(xs[gx]), int(ys[gy])
            box128 = (u0 * 2, v0 * 2, min(127, (u0 + w - 1) * 2 + 1), min(127, (v0 + h - 1) * 2 + 1))

            if any(_bbox_iou(box128, k.bbox128) >= ior_iou_thresh for k in kept):
                continue

            feat_win = feats[idx_flat]
            # 선택적 오답 슬롯(not_cup_*) 1-NN 경쟁 차단
            if self.neg_all_mat is not None and self.pos_all_mat is not None:
                neg_sim = float((self.neg_all_mat @ feat_win).max())
                pos_sim = float((self.pos_all_mat @ feat_win).max())
                if (neg_sim >= pos_sim + 0.005) or (neg_sim >= 0.94 and neg_sim >= pos_sim):
                    if not kept:
                        dbg["neg_rejected"] = True
                        dbg["neg_sim"] = round(neg_sim, 4)
                        dbg["pos_sim"] = round(pos_sim, 4)
                    continue

            # Fine-grained 분류 (닫힌해 Ridge)
            if len(self.cup_labels) == 1:
                lbl = self.cup_labels[0]
                margin = 1.0
            else:
                strip = e_side[:, 0:64, u0 : u0 + w]
                fh = pool_vbands(strip, self.n_bands)
                assert self.mu_ridge is not None and self.W_ridge is not None and self.b_ridge is not None
                logits = (fh - self.mu_ridge) @ self.W_ridge + self.b_ridge
                l_ord = np.argsort(logits)[::-1]
                cls_idx = int(l_ord[0])
                lbl = self.cup_labels[cls_idx]
                margin = float(max(0.0, float(logits[l_ord[0]] - logits[l_ord[1]])))

                # 1~2장 초소표본에서 몸통 로고와 뚜껑이 우연히 100% 얽힌 경우에만 상단 3단(60D) 전용 헤드로 보강한다.
                # 3장 이상 실기 등록에서는 전체 VB6+Global(140D) 닫힌해 Ridge가 뚜껑·높이 비율까지 함께 써서 더 정확하다.
                ctype = str(self.pos_meta.get(lbl, {}).get("cup_type", ""))
                if ctype in self.lid_pair_heads and total_raw <= 2:
                    p_lbls, mu_t, W_t, b_t = self.lid_pair_heads[ctype]
                    ft = pool_top_bands(strip, self.n_bands, top_k=3)
                    t_logits = (ft - mu_t) @ W_t + b_t
                    t_ord = np.argsort(t_logits)[::-1]
                    lbl = p_lbls[int(t_ord[0])]
                    margin = float(max(0.0, float(t_logits[t_ord[0]] - t_logits[t_ord[1]])))

            cx = round(0.5 * (box128[0] + box128[2]), 2)
            cy = round(0.5 * (box128[1] + box128[3]), 2)
            conf = float(np.clip(1.0 - r_val, 0.0, 1.0))
            kept.append(
                ManifoldHit(
                    label=lbl,
                    is_cup=True,
                    resid=round(r_val, 4),
                    confidence=round(conf, 4),
                    margin=round(margin, 4),
                    bbox128=box128,
                    center_xy=(cx, cy),
                )
            )
            if len(kept) >= max_objects:
                break

        if kept:
            dbg["top1_label"] = kept[0].label
            dbg["top1_resid"] = kept[0].resid
            dbg["top1_conf"] = kept[0].confidence
        return kept, dbg

    def to_npz_dict(self) -> Dict[str, np.ndarray]:
        """`allow_pickle=False` 호환 `.npz` 저장 딕셔너리를 생성한다."""
        meta = {
            "n_bands": self.n_bands,
            "k_sub": self.k_sub,
            "ood_resid_thresh": self.ood_resid_thresh,
            "reg_lambda": self.reg_lambda,
            "scan_stride": self.scan_stride,
            "win_wh": list(self.win_wh),
            "cup_labels": list(self.cup_labels),
            "pos_meta": self.pos_meta,
            "pos_boxes": {k: [list(wh) for wh in v] for k, v in self.pos_boxes.items()},
            "pos_raw_counts": dict(self.pos_raw_counts),
            "neg_labels": list(self.neg_slots.keys()),
        }
        out: Dict[str, np.ndarray] = {"vb_meta_json": np.array(json.dumps(meta, ensure_ascii=False))}
        if self.cup_labels:
            out["vb_pos_lengths"] = np.array([len(self.pos_man[l]) for l in self.cup_labels], dtype=np.int32)
            out["vb_pos_man"] = np.concatenate([self.pos_man[l] for l in self.cup_labels], axis=0).astype(np.float32)
            out["vb_pos_head"] = np.concatenate([self.pos_head[l] for l in self.cup_labels], axis=0).astype(np.float32)
            out["vb_pos_top"] = np.concatenate([self.pos_top[l] for l in self.cup_labels], axis=0).astype(np.float32)
        if self.neg_slots:
            n_lbls = list(self.neg_slots.keys())
            out["vb_neg_lengths"] = np.array([len(self.neg_slots[l]) for l in n_lbls], dtype=np.int32)
            out["vb_neg_concat"] = np.concatenate([self.neg_slots[l] for l in n_lbls], axis=0).astype(np.float32)
        return out

    def load_npz_dict(self, data: Any) -> bool:
        """`.npz` 아카이브에서 매니폴드 엔진을 복원한다 (미포함 구버전 파일이면 False)."""
        if "vb_meta_json" not in data:
            return False
        meta = json.loads(str(data["vb_meta_json"].item()))
        self.n_bands = int(meta.get("n_bands", MANIFOLD_N_BANDS))
        self.k_sub = int(meta.get("k_sub", 4))
        self.ood_resid_thresh = float(meta.get("ood_resid_thresh", 0.250))
        self.reg_lambda = float(meta.get("reg_lambda", 0.20))
        self.scan_stride = int(meta.get("scan_stride", 2))
        wh = meta.get("win_wh", [36, 52])
        self.win_wh = (int(wh[0]), int(wh[1]))
        self.pos_meta = dict(meta.get("pos_meta", {}))
        self.pos_boxes = {k: [(int(a), int(b)) for a, b in v] for k, v in meta.get("pos_boxes", {}).items()}
        self.pos_raw_counts = {k: int(v) for k, v in meta.get("pos_raw_counts", {}).items()}

        self.pos_man = {}
        self.pos_head = {}
        self.pos_top = {}
        cup_labels = list(meta.get("cup_labels", []))
        if cup_labels and "vb_pos_lengths" in data:
            lens = [int(n) for n in data["vb_pos_lengths"]]
            pm = data["vb_pos_man"]
            ph = data["vb_pos_head"]
            pt = data["vb_pos_top"]
            cur = 0
            for lbl, ln in zip(cup_labels, lens):
                self.pos_man[lbl] = pm[cur : cur + ln].copy()
                self.pos_head[lbl] = ph[cur : cur + ln].copy()
                self.pos_top[lbl] = pt[cur : cur + ln].copy()
                cur += ln

        self.neg_slots = {}
        neg_labels = list(meta.get("neg_labels", []))
        if neg_labels and "vb_neg_lengths" in data:
            nlens = [int(n) for n in data["vb_neg_lengths"]]
            nc = data["vb_neg_concat"]
            cur = 0
            for lbl, ln in zip(neg_labels, nlens):
                self.neg_slots[lbl] = nc[cur : cur + ln].copy()
                cur += ln

        self._refit()
        return self.is_ready
