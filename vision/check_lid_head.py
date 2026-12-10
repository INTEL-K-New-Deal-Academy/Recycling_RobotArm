"""CAM 1 보조 `check_lid` ROI 전용 5ms 즉석 헤드 파인튜닝 모듈 (`vision/check_lid_head.py`).

설계 철학 (Zero-Torch, 라즈베리파이 단독 구동 호환, 본질 단순화 VB6+Global 140D):
- Stage-0 생체모방 망막 특징(20ch, 64x64)은 고정(frozen)으로 재사용한다.
- 340D 고정 4x3 격자 대신 좌우 흔들림에 완전 불변이고 세로 해상도가 1.5배 높은
  `VB6+Global` (세로 6단 가로평균 120D + 전역 20D = 140D) 특징만 사용한다.
- 사용자가 `[+ 뚜껑 닫힘]`, `[+ 뚜껑 해제됨]`, `[✕ 빈 구역]`을 1클릭할 때마다
  상하·좌우 이동 증강(±8px, 무게 처짐·걸쇠 반동 내성) 및 좌우 반전 증강을 적용한 뒤
  NumPy 닫힌해(Closed-Form 클래스 균형 Ridge 회귀)로 선형 판별 헤드 W를 ~3ms 만에 즉석 재학습한다.
- 결과:
  1. 차원을 절반 이하(340D → 140D)로 줄여 10~20장 소량 샘플의 배경·그리퍼 과적합을 차단한다.
  2. 좌우 이동 불변(VB6) + 상하 ±8px 증강으로 두 번째 컵 이후 위치·무게 처짐 외란에 강건하다.
  3. 교차검증(LOGO CV)으로 분리도(`cv_acc`)와 오라벨 의심 샘플(`suspected_mislabels`)을 자동 탐지하고,
     강한 오라벨 1장이 전체 경계를 망가뜨리지 않도록 1-step 가중치 감쇠로 방어한다.
  4. 뚜껑이 반쯤 걸려 애매할 때만 안전 측(`닫힘` / 재시도)으로 보수 판정한다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision.cup_classifier import PureNumpyStage0

HEAD_FORMAT = "check_lid_ridge_v2"
CHECK_LID_N_BANDS = 6
CHECK_LID_FEAT_DIM = 20 * (CHECK_LID_N_BANDS + 1)  # 140D (VB6 + Global)
CANONICAL_CLASSES: Tuple[str, ...] = ("empty", "closed", "open")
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

# 64x64 Stage-0 피처맵 기준 이동 증강:
# - 상하 ±4px == 128x128 기준 ±8px (컵 무게 처짐·걸쇠 반동 높이 변화 내성)
# - 좌우 ±3px == 128x128 기준 ±6px (+ VB6 자체 좌우 불변성)
_SHIFT_OFFSETS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (-2, 0),
    (2, 0),
    (-4, 0),
    (4, 0),
    (0, -3),
    (0, 3),
)
_HFLIP_SHIFT_OFFSETS: Tuple[Tuple[int, int], ...] = (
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
    trained_head: bool           # True if Ridge head (>=2 classes) was used
    ambiguous_lid: bool          # True if open/closed tie was conservatively routed to closed
    latency_ms: float


def _shift_map(feat: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """(20, 64, 64) 피처맵을 경계 복제(edge-pad)로 평행 이동한다."""
    if dy == 0 and dx == 0:
        return feat
    c, h, w = feat.shape
    py, px = abs(dy), abs(dx)
    padded = np.pad(feat, ((0, 0), (py, py), (px, px)), mode="edge")
    y0 = py - dy
    x0 = px - dx
    return padded[:, y0 : y0 + h, x0 : x0 + w]


def _hflip_map(feat: np.ndarray) -> np.ndarray:
    """(20, 64, 64) 피처맵을 좌우 반전하고 ±45° Gabor 채널(5↔7, 9↔11)을 대칭 교환한다."""
    ef = feat[:, :, ::-1].copy()
    ef[[5, 7, 9, 11]] = ef[[7, 5, 11, 9]]
    return ef


def _pool_stage0_map(e_norm: np.ndarray, n_bands: int = CHECK_LID_N_BANDS) -> np.ndarray:
    """정규화된 (20, 64, 64) Stage-0 맵에서 140D `VB6+Global` 이동 불변 특징 벡터를 추출한다.

    구성:
      - 6x1 수평 불변 세로 띠 (20 * 6 = 120D): 좌우 흔들림에 완전 불변 + 상단 뚜껑·빨대·림 6단 정밀 포착
      - 전역 20ch 프로파일 (20D): 전체 색상·엣지·반투명 에너지
    """
    _, h, _ = e_norm.shape
    ys = np.linspace(0, h, n_bands + 1, dtype=int)
    parts = [e_norm[:, ys[r] : max(ys[r] + 1, ys[r + 1]), :].mean(axis=(1, 2)) for r in range(n_bands)]
    parts.append(e_norm.mean(axis=(1, 2)))
    vec = np.concatenate(parts, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return vec


def _softmax(logits: np.ndarray, temp: float = 0.20) -> np.ndarray:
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
    """클래스 균형 닫힌해 Ridge 회귀: W = (X^T S X + λI)^-1 (X^T S Y).

    반환: (mean_vec[D], W[D, K], b[K])
    """
    n, d = X.shape
    sw = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)

    # 클래스별 총 가중치가 동일(1/K)하도록 균형 가중치 부여 -> 샘플 수 불균형 편향 제거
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
    Xa = np.concatenate([Xc, ones], axis=1)  # (N, D+1)
    Y = np.zeros((n, num_classes), dtype=np.float64)
    Y[np.arange(n), y_idx] = 1.0

    Xw = Xa * weights[:, None]
    A = Xw.T @ Xa
    # 데이터 중심화 분산(tr_cov)에 비례하는 스케일 불변 규제:
    # 흰 그리퍼 배경이 ROI 상당 부분을 공유해 분산이 작아져도 가중치가 0으로 과도하게 수축되지 않는다.
    tr_cov = float(np.trace(A[:d, :d]))
    eff_lambda = max(1e-5, float(reg_lambda) * max(tr_cov, 1e-4) / float(max(1, num_classes)))
    # 가중치 벡터에만 L2 규제 적용 (절편 bias는 규제 제외)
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
    """보조 `check_lid` 구역 전용 Zero-Torch 140D VB6+Global 닫힌해 Ridge 헤드 분류기."""

    def __init__(
        self,
        reg_lambda: float = 0.18,
        temperature: float = 0.20,
        max_samples_per_class: int = 40,
        open_safety_margin: float = 0.06,
        stage0: Optional[PureNumpyStage0] = None,
    ) -> None:
        self.reg_lambda = float(reg_lambda)
        self.temperature = float(temperature)
        self.max_samples_per_class = int(max_samples_per_class)
        self.open_safety_margin = float(open_safety_margin)
        self.stage0 = stage0 if stage0 is not None else PureNumpyStage0()

        # 채널별 표준 스케일 (DoG, Gabor, Color, Transparent) — 모든 시각 모달리티 균형화
        self._ch_scale = (1.0 / np.maximum(self.stage0.sigma_ch, 1e-4)).astype(np.float32)

        # 클래스별 저장 샘플: 각 원소는 (10, 140) [원본 + 6이동 + 3좌우반전 이동 증강]
        self.raw_samples: Dict[str, List[np.ndarray]] = {}
        self.active_classes: List[str] = []
        self.mean_vec: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.class_centroids: Dict[str, np.ndarray] = {}
        self.cv_acc: Optional[float] = None
        self.suspected_mislabels: List[dict] = []
        self.fit_ms: float = 0.0

    @property
    def is_ready(self) -> bool:
        return any(len(v) > 0 for v in self.raw_samples.values())

    @property
    def is_trained(self) -> bool:
        return self.W is not None and len(self.active_classes) >= 2

    def slot_counts(self) -> Dict[str, int]:
        """UI 표시용 슬롯 카운트 (기존 키 이름 호환)."""
        key_map = {
            "closed": "paper_cup_with_lid",
            "open": "paper_cup_no_lid",
            "empty": "not_cup_live",
        }
        out: Dict[str, int] = {}
        for cls in CANONICAL_CLASSES:
            cnt = len(self.raw_samples.get(cls, []))
            if cnt > 0:
                out[key_map[cls]] = cnt
        return out

    def _extract_stage0_norm(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.shape[0] != 128 or rgb.shape[1] != 128:
            rgb128 = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
        else:
            rgb128 = rgb
        e_map = self.stage0.retina_response(rgb128)  # (20, 64, 64)
        return (e_map * self._ch_scale).astype(np.float32, copy=False)

    def extract_feature(self, rgb: np.ndarray) -> np.ndarray:
        return _pool_stage0_map(self._extract_stage0_norm(rgb))

    def extract_augmented_group(self, rgb: np.ndarray) -> np.ndarray:
        """단일 프레임에서 원본 + 상하·좌우 이동(±8px) + 좌우 반전 10개 140D 특징을 추출한다."""
        e_norm = self._extract_stage0_norm(rgb)
        vecs = [_pool_stage0_map(_shift_map(e_norm, dy, dx)) for dy, dx in _SHIFT_OFFSETS]
        e_flip = _hflip_map(e_norm)
        vecs.extend(_pool_stage0_map(_shift_map(e_flip, dy, dx)) for dy, dx in _HFLIP_SHIFT_OFFSETS)
        return np.stack(vecs, axis=0).astype(np.float32)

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
        """실시간 프레임(단일 또는 1클릭 버스트)을 등록하고 닫힌해 Ridge 헤드를 즉시 재학습한다."""
        cls = self.resolve_class(slot)
        if not frames_rgb:
            raise ValueError("등록할 보조 구역 프레임이 비어 있습니다.")

        new_groups = [self.extract_augmented_group(f) for f in frames_rgb]
        existing = [] if (replace or cls not in self.raw_samples) else list(self.raw_samples[cls])

        # 동일 정지 화면 연타 경고(유사도 >= 0.996): 다양성 부족 안내용 (저장은 유지해 API 호환)
        dup_warn = False
        if existing:
            prev_bases = np.stack([g[0] for g in existing], axis=0)
            for ng in new_groups:
                if float((prev_bases @ ng[0]).max()) >= 0.996:
                    dup_warn = True
                    break

        if replace or cls not in self.raw_samples:
            self.raw_samples[cls] = list(new_groups)
        else:
            self.raw_samples[cls].extend(new_groups)

        # 클래스당 상한 초과 시 최근 샘플 우선 유지 (메모리·속도 상한 보장)
        if len(self.raw_samples[cls]) > self.max_samples_per_class:
            self.raw_samples[cls] = self.raw_samples[cls][-self.max_samples_per_class :]

        self._refit()

        # 등록 클래스 자체 일관성(self_sim) 계산
        base_vecs = np.stack([g[0] for g in self.raw_samples[cls]], axis=0)
        cent = self.class_centroids[cls]
        self_sim = float((base_vecs @ cent).mean()) if len(base_vecs) > 0 else 1.0
        status_name, is_cup, _ = CLASS_TO_STATUS[cls]
        return {
            "label": status_name if cls != "empty" else "not_cup_live",
            "class_name": cls,
            "num_samples": len(self.raw_samples[cls]),
            "added_samples": len(new_groups),
            "self_sim": round(self_sim, 4),
            "is_cup": bool(is_cup),
            "trained_head": self.is_trained,
            "cv_acc": self.cv_acc,
            "fit_ms": round(self.fit_ms, 2),
            "skipped_encroaching": 0,
            "duplicate_warn": dup_warn,
            "suspected_mislabels": list(self.suspected_mislabels),
            "feature_dim": CHECK_LID_FEAT_DIM,
        }

    def _refit(self) -> None:
        t0 = time.perf_counter()
        self.active_classes = [c for c in CANONICAL_CLASSES if len(self.raw_samples.get(c, [])) > 0]
        self.class_centroids = {}
        self.suspected_mislabels = []
        for c in self.active_classes:
            bases = np.stack([g[0] for g in self.raw_samples[c]], axis=0)
            cent = bases.mean(axis=0)
            nrm = float(np.linalg.norm(cent))
            self.class_centroids[c] = (cent / max(nrm, 1e-8)).astype(np.float32)

        if len(self.active_classes) < 2:
            self.mean_vec = None
            self.W = None
            self.b = None
            self.cv_acc = None
            self.fit_ms = (time.perf_counter() - t0) * 1000.0
            return

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        raw_groups: List[Tuple[int, int, np.ndarray]] = []
        for ci, c in enumerate(self.active_classes):
            for local_idx, grp in enumerate(self.raw_samples[c]):
                xs.append(grp)
                ys.append(np.full(grp.shape[0], ci, dtype=np.int32))
                raw_groups.append((ci, local_idx, grp))

        X = np.concatenate(xs, axis=0)
        y = np.concatenate(ys, axis=0)
        self.cv_acc, outliers = self._compute_logo_cv(raw_groups, num_classes=len(self.active_classes))
        self.suspected_mislabels = outliers

        # 1-step 강건 가중치 감쇠: 클래스당 4장 이상일 때 LOGO가 반대 클래스로 강하게(>=0.80) 확신하는
        # 실수 오라벨 1장이 전체 Ridge 경계를 망가뜨리지 않도록 가중치를 0.20으로 낮춰 재학습한다.
        cls_counts = {ci: len(self.raw_samples[c]) for ci, c in enumerate(self.active_classes)}
        bad_keys = {
            (o["class_name"], int(o["sample_index"]))
            for o in outliers
            if float(o["pred_prob"]) >= 0.80
        }
        if bad_keys:
            sw_parts = []
            for ci, local_idx, grp in raw_groups:
                c_name = self.active_classes[ci]
                w_val = 0.20 if (cls_counts[ci] >= 4 and (c_name, local_idx) in bad_keys) else 1.0
                sw_parts.append(np.full(grp.shape[0], w_val, dtype=np.float64))
            sample_w = np.concatenate(sw_parts, axis=0)
        else:
            sample_w = None

        self.mean_vec, self.W, self.b = _solve_balanced_ridge(
            X, y, num_classes=len(self.active_classes), reg_lambda=self.reg_lambda, sample_weights=sample_w
        )
        self.fit_ms = (time.perf_counter() - t0) * 1000.0

    def _compute_logo_cv(
        self,
        raw_groups: List[Tuple[int, int, np.ndarray]],
        num_classes: int,
    ) -> Tuple[Optional[float], List[dict]]:
        """원본 프레임 단위 Leave-One-Group-Out(또는 5-Fold) 교차검증으로 분리도와 오라벨 의심 샘플을 계산한다."""
        counts = [0] * num_classes
        for ci, _, _ in raw_groups:
            counts[ci] += 1
        if any(cnt < 2 for cnt in counts):
            return None, []

        total = len(raw_groups)
        if total <= 24:
            folds = [[i] for i in range(total)]
        else:
            k_folds = 5
            folds = [list(range(f, total, k_folds)) for f in range(k_folds)]

        correct = 0
        evaluated = 0
        outliers: List[dict] = []
        for val_indices in folds:
            val_set = set(val_indices)
            tr_x = []
            tr_y = []
            present = set()
            for i, (ci, _, grp) in enumerate(raw_groups):
                if i not in val_set:
                    tr_x.append(grp)
                    tr_y.append(np.full(grp.shape[0], ci, dtype=np.int32))
                    present.add(ci)
            if len(present) < num_classes:
                continue
            mu, W, b = _solve_balanced_ridge(
                np.concatenate(tr_x, axis=0),
                np.concatenate(tr_y, axis=0),
                num_classes=num_classes,
                reg_lambda=self.reg_lambda,
            )
            for vi in val_indices:
                ci, local_idx, grp = raw_groups[vi]
                logits = (grp[0] - mu) @ W + b
                probs = _softmax(logits, temp=self.temperature)
                pred_ci = int(np.argmax(probs))
                if pred_ci == ci:
                    correct += 1
                elif float(probs[pred_ci]) >= 0.75:
                    outliers.append(
                        {
                            "class_name": self.active_classes[ci],
                            "sample_index": int(local_idx),
                            "predicted": self.active_classes[pred_ci],
                            "pred_prob": round(float(probs[pred_ci]), 3),
                        }
                    )
                evaluated += 1
        if evaluated == 0:
            return None, []
        return round(float(correct) / float(evaluated), 4), outliers

    def predict(self, rgb: np.ndarray) -> CheckLidPrediction:
        """보조 구역 RGB 프레임 1장을 판별한다 (닫힌해 Ridge 헤드 + 안전 측 경계 처리)."""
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

        q = self.extract_feature(rgb)

        # 1개 클래스만 등록된 초기 상태: 중심 코사인 유사도로 즉시 응답
        if not self.is_trained or self.mean_vec is None or self.W is None or self.b is None:
            only_cls = self.active_classes[0]
            sim = float(np.clip(q @ self.class_centroids[only_cls], 0.0, 1.0))
            if sim >= 0.85:
                st_name, is_cup, has_lid = CLASS_TO_STATUS[only_cls]
            else:
                st_name, is_cup, has_lid = ("OTHER_TRASH", False, None)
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

        logits = (q - self.mean_vec) @ self.W + self.b
        probs_arr = _softmax(logits, temp=self.temperature)
        probs = {c: round(float(probs_arr[i]), 4) for i, c in enumerate(self.active_classes)}

        order = np.argsort(probs_arr)[::-1]
        top1_i = int(order[0])
        top2_i = int(order[1]) if len(order) > 1 else top1_i
        top1_cls = self.active_classes[top1_i]
        p1 = float(probs_arr[top1_i])
        p2 = float(probs_arr[top2_i]) if len(order) > 1 else 0.0
        margin = max(0.0, p1 - p2)

        chosen_cls = top1_cls
        conf = p1
        ambiguous_lid = False

        # 안전 측 보정(반쯤 열린 뚜껑·외란):
        # 'open'(해제됨)이 1위라도 'closed'(닫힘)과 마진이 좁으면 붓지 않고 'closed'(재시도)로 보수 판정
        if top1_cls == "open":
            p_closed = float(probs.get("closed", 0.0))
            p_empty = float(probs.get("empty", 0.0))
            if ("closed" in probs) and (p1 - p_closed < self.open_safety_margin) and (p_closed >= p_empty):
                chosen_cls = "closed"
                conf = max(p_closed, 0.5 * (p1 + p_closed))
                ambiguous_lid = True
            elif ("empty" in probs) and (p1 - p_empty < self.open_safety_margin):
                chosen_cls = "empty"
                conf = max(p_empty, 0.5 * (p1 + p_empty))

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
        )

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "format": np.array([HEAD_FORMAT]),
            "reg_lambda": np.array([self.reg_lambda], dtype=np.float32),
            "temperature": np.array([self.temperature], dtype=np.float32),
            "classes": np.array(self.active_classes, dtype=object),
        }
        for c in CANONICAL_CLASSES:
            grps = self.raw_samples.get(c, [])
            if grps:
                payload[f"samples_{c}"] = np.stack(grps, axis=0).astype(np.float32)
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
        self.raw_samples = {}
        for c in CANONICAL_CLASSES:
            key = f"samples_{c}"
            if key in data.files:
                arr = np.asarray(data[key], dtype=np.float32)
                if arr.ndim == 3 and arr.shape[0] > 0 and arr.shape[2] == CHECK_LID_FEAT_DIM:
                    self.raw_samples[c] = [arr[i] for i in range(arr.shape[0])]
        self._refit()
        return self.is_ready
