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
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from vision.cup_detector import shadow_free_diff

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
    area_envelope_scale: float = 1.45  # 등록된 컵 최대 면적 대비 허용 배율 (팝콘통 등 대형 이물질 차단)
    width_envelope_scale: float = 1.32  # 등록된 컵 최대 가로폭 대비 허용 배율
    u_geom_threshold: float = 0.22  # 대표 벡터 최대 코사인 거리(1 - sim) OOD 임계값
    max_exemplars_per_class: int = 96
    self_mask_dilate_px: int = 2
    bg_alpha: float = 0.05
    fg_dilate_px: int = 3
    enable_resnet_fallback: bool = False
    fallback_margin_threshold: float = 0.025


def _l2_normalize_np(x: np.ndarray, axis: int = -1, eps: float = 1e-8) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return (x / np.maximum(norm, eps)).astype(np.float32, copy=False)


def refine_key_no_encroachment_np(
    raw_key: np.ndarray,
    sample_queries: np.ndarray,
    existing_anchors: Sequence[np.ndarray],
    existing_self_sims: Sequence[float],
    existing_val_queries: Sequence[np.ndarray],
    margin: float = 0.02,
    max_iters: int = 25,
    step_size: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """기존 슬롯의 자가 유사도 영역을 침범하지 않도록 새 슬롯 키를 순수 NumPy로 정제한다."""
    q = _l2_normalize_np(np.asarray(sample_queries, dtype=np.float32), axis=-1)
    anchor_mu = _l2_normalize_np(q.mean(axis=0))
    key = _l2_normalize_np(np.asarray(raw_key, dtype=np.float32))
    self_sim = float(np.min(q @ anchor_mu))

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
            except Exception:
                self.ort_session = None
                self.backend = "numpy_stage0"

        self._zero_trace = np.zeros((1, 20, 64, 64), dtype=np.float32)
        self._zero_alpha = np.zeros((1, 1, 1, 1), dtype=np.float32)

        # 배경 버퍼 (측면/주 카메라 + 선택 상단 카메라)
        self.bg_side: Optional[np.ndarray] = None
        self.bg_top: Optional[np.ndarray] = None
        self.bg_e_side: Optional[np.ndarray] = None  # (20, 64, 64)
        self.bg_e_top: Optional[np.ndarray] = None  # (20, 64, 64)
        self.bg_mask_side: Optional[np.ndarray] = None
        self.bg_mask_top: Optional[np.ndarray] = None

        # 등록된 1-shot 슬롯 메모리
        self.class_names: List[str] = []
        self.class_meta: Dict[str, Dict[str, Any]] = {}
        self.keys: List[np.ndarray] = []
        self.anchors: List[np.ndarray] = []
        self.self_sims: List[float] = []
        self.val_queries: List[np.ndarray] = []
        self.max_enrolled_area_side: float = 0.0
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

    def reset_background(
        self,
        empty_side_rgb: np.ndarray,
        empty_top_rgb: Optional[np.ndarray] = None,
        self_mask_side: Optional[np.ndarray] = None,
        self_mask_top: Optional[np.ndarray] = None,
    ) -> None:
        """빈 벨트 기준 화면(RGB)과 선택적 팔 초기 마스크를 저장한다."""
        s128 = self._prep_rgb128(empty_side_rgb)
        t128 = None if empty_top_rgb is None else self._prep_rgb128(empty_top_rgb)
        self.bg_side = s128.astype(np.float32).copy()
        self.bg_top = None if t128 is None else t128.astype(np.float32).copy()
        e_side, e_top, _, _ = self._run_stage0_pair(s128, t128)
        self.bg_e_side = e_side
        self.bg_e_top = None if t128 is None else e_top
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
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]], Tuple[float, float], int]:
        """Stage 0 변화량과 그림자 제거 RGB 차분을 결합해 64x64 최대 물체 덩어리를 찾는다."""
        # 그림자는 색도는 같고 밝기만 낮아지므로 shadow_free_diff(64x64 축소)로 그림자 영역 억제
        d_rgb = shadow_free_diff(rgb128, bg128)
        d64 = cv2.resize(d_rgb, (64, 64), interpolation=cv2.INTER_AREA)
        # 어두운 조명(x0.35)에서도 투명컵이 잡히도록 Stage 0 변화량과 그림자 억제 마스크를 결합
        not_cast_shadow = (d64 > 2.5) | (t_groups[2] > 0.08) | (t_groups[3] > 0.14)
        t_mag = t_groups.mean(axis=0) * not_cast_shadow.astype(np.float32)
        if excl64.any():
            t_mag = np.where(excl64, 0.0, t_mag)

        peak = float(t_mag.max())
        if peak < self.cfg.fg_abs_thresh:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0

        fg = t_mag >= max(self.cfg.fg_abs_thresh, self.cfg.fg_rel_thresh * peak)
        fg_open = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(fg_open, connectivity=8)
        if n <= 1:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0

        j = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        blob = lab == j
        area = int(blob.sum())
        if area < self.cfg.min_fg_area_s0:
            return np.zeros((64, 64), dtype=bool), None, (64.0, 64.0), 0

        # 빨대처럼 얇은 상단 돌출부까지 놓치지 않도록 blob 주변의 원래 fg 픽셀을 함께 묶어 bbox 산출
        near = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        full_obj = blob | (fg & near)
        ys, xs = np.nonzero(full_obj)
        v0, v1 = int(ys.min()), int(ys.max())
        u0, u1 = int(xs.min()), int(xs.max())
        wts = t_mag[ys, xs] + 1e-4
        cx = float(np.sum(wts * (xs + 0.5)) / np.sum(wts)) * 2.0
        cy = float(np.sum(wts * (ys + 0.5)) / np.sum(wts)) * 2.0
        return full_obj, (u0, v0, u1, v1), (round(cx, 2), round(cy, 2)), int(full_obj.sum())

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
        """단일/이중 카메라 화면에서 Stage 0 + 배경 비교 기반 정규화 특징 벡터와 기하 통계를 뽑는다."""
        if self.bg_side is None or self.bg_e_side is None:
            raise RuntimeError("먼저 reset_background(empty_side_rgb, ...)를 호출하세요.")

        s128 = self._prep_rgb128(frame_side_rgb)
        t128 = None if (frame_top_rgb is None or self.bg_top is None) else self._prep_rgb128(frame_top_rgb)

        e_side, e_top, t_side, t_top = self._run_stage0_pair(s128, t128, self.bg_e_side, self.bg_e_top)
        excl_side = self._changed_arm_excl64(self_mask_side, self.bg_mask_side)
        obj_s, box_s, center_xy, area_s = self._extract_blob64(s128, self.bg_side, t_side, excl_side)

        area_t = 0
        box_t: Optional[Tuple[int, int, int, int]] = None
        if t128 is not None and self.bg_top is not None:
            excl_top = self._changed_arm_excl64(self_mask_top, self.bg_mask_top)
            _, box_t, _, area_t = self._extract_blob64(t128, self.bg_top, t_top, excl_top)

        if update_background:
            self._update_bg_ema(s128, obj_s, excl_side, is_top=False)
            if t128 is not None and self.bg_top is not None:
                excl_top = self._changed_arm_excl64(self_mask_top, self.bg_mask_top)
                obj_t_mask = (t_top.mean(0) >= self.cfg.fg_abs_thresh)
                self._update_bg_ema(t128, obj_t_mask, excl_top, is_top=True)

        if box_s is None:
            return {
                "empty": True,
                "vec": None,
                "area_side": 0,
                "width_side": 0,
                "area_top": area_t,
                "center_xy": center_xy,
                "bbox128": (0, 0, 0, 0),
            }

        u0, v0, u1, v1 = box_s
        w = max(4, u1 - u0 + 1)
        h = max(4, v1 - v0 + 1)
        u_mid = 0.5 * (u0 + u1)

        # 1) 컵 아랫벽 ROI: 바닥(v1)과 가로폭(w)에 고정해 뚜껑/빨대 유무와 무관하게 컵 몸통만 샘플링
        wv0 = int(np.clip(v1 - round(0.45 * w), 0, 62))
        wv1 = int(np.clip(v1 - round(0.05 * w), wv0 + 2, 64))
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

        # 그림자/조명 배율 정규화 RGB 불투명도 보조 지표 (128x128 대응 영역)
        fg_patch = s128[wv0 * 2 : wv1 * 2, wu0 * 2 : wu1 * 2].astype(np.float32)
        bg_patch = self.bg_side[wv0 * 2 : wv1 * 2, wu0 * 2 : wu1 * 2]
        wall_rgb_rel = float(
            np.abs(fg_patch - bg_patch).mean() / (max(float(fg_patch.mean()), float(bg_patch.mean())) + 15.0)
        )

        opacity_cues = np.array(
            [
                bg_cos_struct,
                bg_cos_achrom,
                wall_internal_edge,
                wall_tdog * 0.6,
                wall_edge_to_jump * 0.7,
                wall_rgb_rel,
                wall_tgab * 0.6,
                wall_ttr * 0.6,
            ],
            dtype=np.float32,
        )

        # 2) 뚜껑·빨대 상단 구조 지표
        uv1 = max(v0 + 2, wv0)
        tu = t_side[:, v0:uv1, u0 : u1 + 1]
        top_band_end = max(v0 + 1, v0 + int(0.30 * h))
        top_band_occ = obj_s[v0:top_band_end, u0 : u1 + 1]
        row_widths = top_band_occ.sum(axis=1) / float(w)
        narrow_top_occ = float(row_widths.mean()) if len(row_widths) else 0.0

        lid_cues = np.array(
            [
                min(h / float(w), 2.4) * 0.5,
                min((wv0 - v0) / float(w), 1.6) * 0.6,
                narrow_top_occ,
                float(tu[0].mean()) * 0.5,
                float(tu[1].mean()) * 0.5,
                float(tu[3].mean()) * 0.5,
            ],
            dtype=np.float32,
        )

        # 3) Stage 0 그룹 요약 (색상 가중치는 낮춰 흰색/빨강/크라프트 종이컵이 모두 종이컵 슬롯 안에서 안정 결합되도록 설계)
        stage0_summary = np.array(
            [
                float(sw[0:4].mean()) * 0.5,
                float(sw[4:8].mean()) * 0.6,
                float(sw[8:12].mean()) * 0.5,
                float(sw[16:20].mean()) * 0.6,
                float(sw[12].mean() - sw[13].mean()) * 0.12,
                float(sw[14].mean() - sw[15].mean()) * 0.12,
            ],
            dtype=np.float32,
        )

        # 4) 상단 카메라 보조 지표 (단일 카메라 호출 시에도 차원 동일 유지)
        if box_t is not None and self.bg_e_top is not None:
            tu0, tv0, tu1, tv1 = box_t
            et_roi = e_top[:, tv0 : tv1 + 1, tu0 : tu1 + 1]
            ebt_roi = self.bg_e_top[:, tv0 : tv1 + 1, tu0 : tu1 + 1]
            tt_roi = t_top[:, tv0 : tv1 + 1, tu0 : tu1 + 1]
            ztf = et_roi[struct_idx].reshape(-1)
            ztb = ebt_roi[struct_idx].reshape(-1)
            top_bg_cos = float(np.dot(ztf, ztb) / (np.linalg.norm(ztf) * np.linalg.norm(ztb) + 1e-6))
            top_cues = np.array(
                [
                    min(area_t / 400.0, 2.0) * 0.4,
                    top_bg_cos * 0.8,
                    float(tt_roi[0].mean()) * 0.4,
                    float(tt_roi[3].mean()) * 0.4,
                ],
                dtype=np.float32,
            )
        else:
            top_cues = np.zeros(4, dtype=np.float32)

        raw_vec = np.concatenate(
            [
                1.9 * opacity_cues,
                1.5 * lid_cues,
                0.8 * stage0_summary,
                1.0 * top_cues,
            ],
            axis=0,
        )
        vec = _l2_normalize_np(raw_vec)

        return {
            "empty": False,
            "vec": vec,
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

    def _update_bg_ema(self, rgb128: np.ndarray, obj64: np.ndarray, excl64: np.ndarray, is_top: bool) -> None:
        k = 2 * max(1, self.cfg.fg_dilate_px) + 1
        keep64 = cv2.dilate(obj64.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) | excl64
        keep128 = cv2.resize(keep64.astype(np.uint8), (self.cfg.input_size, self.cfg.input_size), interpolation=cv2.INTER_NEAREST).astype(bool)
        alpha = np.where(keep128, 0.0, self.cfg.bg_alpha)[..., None].astype(np.float32)
        if is_top and self.bg_top is not None:
            self.bg_top = (1.0 - alpha) * self.bg_top + alpha * rgb128.astype(np.float32)
            _, e_t, _, _ = self._run_stage0_pair(self.bg_side.astype(np.uint8), self.bg_top.astype(np.uint8))  # type: ignore[union-attr]
            self.bg_e_top = e_t
        elif not is_top and self.bg_side is not None:
            self.bg_side = (1.0 - alpha) * self.bg_side + alpha * rgb128.astype(np.float32)
            e_s, _, _, _ = self._run_stage0_pair(self.bg_side.astype(np.uint8), None)
            self.bg_e_side = e_s

    # ------------------------------------------------------------------
    # 1-Shot 슬롯 등록 및 추론
    # ------------------------------------------------------------------
    def enroll_class(
        self,
        label: str,
        side_frames_rgb: Sequence[np.ndarray],
        top_frames_rgb: Optional[Sequence[np.ndarray]] = None,
        cup_type: str = "paper_cup",
        is_cup: bool = True,
        is_transparent: bool = False,
        has_lid: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """소량 예시 프레임으로 새 컵 슬롯을 역전파 없이 1-shot 등록한다."""
        if len(side_frames_rgb) == 0:
            raise ValueError(f"'{label}' 등록에 최소 1장 이상의 프레임이 필요합니다.")
        if top_frames_rgb is not None and len(top_frames_rgb) != len(side_frames_rgb):
            raise ValueError("top_frames_rgb 개수는 side_frames_rgb 개수와 같아야 합니다.")

        vecs: List[np.ndarray] = []
        areas_s: List[int] = []
        widths_s: List[int] = []
        areas_t: List[int] = []

        for idx, s_rgb in enumerate(side_frames_rgb):
            t_rgb = None if top_frames_rgb is None else top_frames_rgb[idx]
            desc = self.extract_descriptor(s_rgb, t_rgb, update_background=False)
            if desc["empty"] or desc["vec"] is None:
                continue
            vecs.append(desc["vec"])
            areas_s.append(int(desc["area_side"]))
            widths_s.append(int(desc["width_side"]))
            areas_t.append(int(desc["area_top"]))

        if not vecs:
            raise RuntimeError(f"'{label}' 예시들에서 전경 물체를 찾지 못했습니다. 배경 설정을 확인하세요.")

        q_arr = np.stack(vecs, axis=0).astype(np.float32)
        if len(q_arr) > self.cfg.max_exemplars_per_class:
            sel = np.linspace(0, len(q_arr) - 1, self.cfg.max_exemplars_per_class, dtype=int)
            q_arr = q_arr[sel]

        raw_key = _l2_normalize_np(q_arr.mean(axis=0))
        key, anchor_mu, self_sim = refine_key_no_encroachment_np(
            raw_key=raw_key,
            sample_queries=q_arr,
            existing_anchors=self.anchors,
            existing_self_sims=self.self_sims,
            existing_val_queries=self.val_queries,
        )

        # 이미 같은 이름의 슬롯이 있으면 덮어쓰기 대신 대표 벡터 병합 지원
        if label in self.class_names:
            slot_idx = self.class_names.index(label)
            merged = np.concatenate([self.val_queries[slot_idx], q_arr], axis=0)
            if len(merged) > self.cfg.max_exemplars_per_class:
                sel = np.linspace(0, len(merged) - 1, self.cfg.max_exemplars_per_class, dtype=int)
                merged = merged[sel]
            other_anchors = [a for i, a in enumerate(self.anchors) if i != slot_idx]
            other_sims = [s for i, s in enumerate(self.self_sims) if i != slot_idx]
            other_vqs = [v for i, v in enumerate(self.val_queries) if i != slot_idx]
            key, anchor_mu, self_sim = refine_key_no_encroachment_np(
                raw_key=_l2_normalize_np(merged.mean(axis=0)),
                sample_queries=merged,
                existing_anchors=other_anchors,
                existing_self_sims=other_sims,
                existing_val_queries=other_vqs,
            )
            self.keys[slot_idx] = key
            self.anchors[slot_idx] = anchor_mu
            self.self_sims[slot_idx] = self_sim
            self.val_queries[slot_idx] = merged
        else:
            self.class_names.append(label)
            self.keys.append(key)
            self.anchors.append(anchor_mu)
            self.self_sims.append(self_sim)
            self.val_queries.append(q_arr)

        self.class_meta[label] = {
            "cup_type": cup_type,
            "is_cup": bool(is_cup),
            "is_transparent": bool(is_transparent),
            "has_lid": has_lid,
        }
        if is_cup:
            self.max_enrolled_area_side = max(self.max_enrolled_area_side, float(max(areas_s)))
            self.max_enrolled_width_side = max(self.max_enrolled_width_side, float(max(widths_s)))
            if any(a > 0 for a in areas_t):
                self.max_enrolled_area_top = max(self.max_enrolled_area_top, float(max(areas_t)))

        self.episodic_trace = np.zeros(len(self.class_names), dtype=np.float32)
        return {
            "label": label,
            "num_samples": len(q_arr),
            "self_sim": round(self_sim, 4),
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
        """컵 종류(`paper_cup` vs `clear_pet`), 뚜껑 유무, 팝콘통 OOD(`OTHER_TRASH`), 빈 벨트(`EMPTY`)를 판별한다."""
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

        if desc["empty"] or desc["vec"] is None:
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
                center_xy=desc["center_xy"],
                bbox=desc["bbox128"],
                latency_ms=latency_ms,
                backend=self.backend,
                used_fallback=False,
            )

        # 1) 크기 포락선 OOD 게이트: 팝콘통 등 비규격 대형 물체를 즉시 차단
        size_ood = False
        if self.max_enrolled_area_side > 0.0:
            if desc["area_side"] > self.cfg.area_envelope_scale * self.max_enrolled_area_side:
                size_ood = True
            if desc["width_side"] > self.cfg.width_envelope_scale * self.max_enrolled_width_side:
                size_ood = True
        if self.max_enrolled_area_top > 0.0 and desc["area_top"] > 0:
            if desc["area_top"] > self.cfg.area_envelope_scale * self.max_enrolled_area_top:
                size_ood = True

        q = desc["vec"]
        exemplar_scores = np.array([float((vq @ q).max()) for vq in self.val_queries], dtype=np.float32)
        key_scores = np.stack(self.keys, axis=0) @ q
        scores = 0.85 * exemplar_scores + 0.15 * key_scores

        order = np.argsort(-scores)
        top1_idx = int(order[0])
        top1_score = float(scores[top1_idx])
        top2_score = float(scores[int(order[1])]) if len(scores) >= 2 else -1.0
        margin = max(0.0, top1_score - top2_score)
        u_geom = float(max(0.0, 1.0 - float(exemplar_scores[top1_idx])))

        if size_ood or u_geom >= self.cfg.u_geom_threshold:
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

        selected_label = self.class_names[top1_idx]
        meta = self.class_meta[selected_label]
        used_fallback = False

        # 2) 선택적 ResNet ONNX 폴백 스위치 (기본 꺼짐, 마진 부족 시에만 작동)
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
        out = Path(path)
        if out.name == "dtra_bank.npz":
            raise ValueError("보존 규칙 위반 방지: 기존 'dtra_bank.npz'에는 덮어쓸 수 없습니다. 새 파일명을 사용하세요.")
        out.parent.mkdir(parents=True, exist_ok=True)
        meta_json = json.dumps(
            {
                "class_names": self.class_names,
                "class_meta": self.class_meta,
                "max_enrolled_area_side": self.max_enrolled_area_side,
                "max_enrolled_width_side": self.max_enrolled_width_side,
                "max_enrolled_area_top": self.max_enrolled_area_top,
                "config": asdict(self.cfg),
            },
            ensure_ascii=False,
        )
        val_lengths = np.array([int(vq.shape[0]) for vq in self.val_queries], dtype=np.int32)
        val_concat = np.concatenate(self.val_queries, axis=0).astype(np.float32)
        np.savez(
            out,
            meta_json=np.array(meta_json),
            keys=np.stack(self.keys, axis=0).astype(np.float32),
            anchors=np.stack(self.anchors, axis=0).astype(np.float32),
            self_sims=np.array(self.self_sims, dtype=np.float32),
            val_lengths=val_lengths,
            val_concat=val_concat,
        )
        return out

    def load_bank(self, path: str | Path) -> None:
        """저장된 `.npz` 슬롯 뱅크를 복원한다 (`allow_pickle=False`)."""
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta_json"].item()))
        self.class_names = list(meta["class_names"])
        self.class_meta = dict(meta["class_meta"])
        self.max_enrolled_area_side = float(meta.get("max_enrolled_area_side", 0.0))
        self.max_enrolled_width_side = float(meta.get("max_enrolled_width_side", 0.0))
        self.max_enrolled_area_top = float(meta.get("max_enrolled_area_top", 0.0))

        self.keys = [row.copy() for row in data["keys"]]
        self.anchors = [row.copy() for row in data["anchors"]]
        self.self_sims = [float(v) for v in data["self_sims"]]
        lengths = [int(n) for n in data["val_lengths"]]
        val_concat = data["val_concat"]
        self.val_queries = []
        cursor = 0
        for length in lengths:
            self.val_queries.append(val_concat[cursor : cursor + length].copy())
            cursor += length
        self.episodic_trace = np.zeros(len(self.class_names), dtype=np.float32)
        self.prev_selected = None
