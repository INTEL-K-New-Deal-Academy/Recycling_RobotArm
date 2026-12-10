"""컨베이어 벨트 조기·지연 정지 위치 오차 측정 + 온라인 RLS 보정각 학습 (`vision/pickup_offset.py`).

담당: D (승준, @5Color). `arm/`·`main/` 코드는 수정하지 않고 순수 비전 영역(`vision/`)과 HTTP 계약만 확장한다.

동작 원리:
  1. 티칭 정위치에 컵을 올려두고 1클릭(`POST /pickup-ref`)으로 기준 좌표 `ref_center_norm = (cx_ref, cy_ref)`를 저장한다.
  2. 벨트가 일찍/늦게 멈추면 CAM 1이 실시간으로 시각 오차 `offset_norm = (dx, dy) = center_norm - ref_center_norm`을 계산한다.
  3. 온라인 최소자승법(`PickupOffsetRLS`, `robot_state/memory/pickup_rls.json`)이 시각 오차 `(dx, dy)`에서
     집기 관절 `{1, 2, 3, 4}`(베이스·어깨·팔꿈치·손목피치, 그리퍼 6번은 절대 포함하지 않음)의
     권장 보정각 `Δq_j(dx, dy) = w_j0 + w_j1·dx + w_j2·dy` (안전 상한 `±8°`)를 예측한다.
  4. Pi 제어기·콘솔이 파지 결과(`POST /pickup-feedback`)를 돌려주면:
     - 성공(`succeeded=True`): `(offset_norm, delta_deg)`를 RLS에 즉시 학습 → 다음부터 처음 보는 정지 오차에도 선형 보간 1트 성공!
     - 실패(`succeeded=False`): RLS를 오염시키지 않고 다음 재시도 탐색 보정각(`next_delta_deg`)을 제안한다.

CLI 사용 예:
  python -m vision.pickup_offset --watch          # 실행 중인 CAM 1(:8765) 오차·권장 보정각 실시간 표시
  python -m vision.pickup_offset --set-ref        # 현재 감지된 컵 위치를 픽업 기준점으로 저장
  python -m vision.pickup_offset --demo           # 조기 정지 시행착오 → 1트 성공 자가학습 데모
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

PICKUP_JOINTS: Tuple[int, ...] = (1, 2, 3, 4)  # 베이스·어깨·팔꿈치·손목피치 (그리퍼 6번 절대 제외)
REF_DIR = Path("robot_state")
DEFAULT_PICKUP_RLS_PATH = Path("robot_state/memory/pickup_rls.json")


def pickup_ref_path(role: str = "", cam_index: int = 2) -> Path:
    tag = str(role or "").strip()
    if tag:
        return REF_DIR / f"pickup_ref_{tag}.json"
    return REF_DIR / f"pickup_ref_cam{int(cam_index)}.json"


def cm_scale_path(role: str = "", cam_index: int = 2) -> Path:
    tag = str(role or "").strip()
    if tag:
        return REF_DIR / f"cm_scale_{tag}.json"
    return REF_DIR / f"cm_scale_cam{int(cam_index)}.json"


@dataclass
class CmScaleConfig:
    """이슈 #110: 팔캠/CAM 1 픽셀 오차 -> 물리 cm(dx_cm: 벨트 진행 방향, dy_cm: 벨트 가로 방향) 변환 설정."""

    px_per_cm_x: float = 24.0
    px_per_cm_y: float = 24.0
    sign_x: int = 1
    sign_y: int = 1
    swap_xy: bool = False
    max_offset_cm: float = 3.0
    max_age_sec: float = 0.6
    calibrated: bool = False

    def __post_init__(self) -> None:
        self.px_per_cm_x = max(1.0, float(self.px_per_cm_x))
        self.px_per_cm_y = max(1.0, float(self.px_per_cm_y))
        self.sign_x = -1 if int(self.sign_x) < 0 else 1
        self.sign_y = -1 if int(self.sign_y) < 0 else 1
        self.swap_xy = bool(self.swap_xy)
        self.max_offset_cm = max(0.2, float(self.max_offset_cm))
        self.max_age_sec = max(0.1, float(self.max_age_sec))
        self.calibrated = bool(self.calibrated)

    def pixels_to_cm(self, dx_px: float, dy_px: float) -> Tuple[float, float]:
        """픽셀 차이 `(dx_px, dy_px)`를 `(dx_cm, dy_cm)`으로 변환한다."""
        raw_x, raw_y = (float(dy_px), float(dx_px)) if self.swap_xy else (float(dx_px), float(dy_px))
        dx_cm = float(self.sign_x) * raw_x / float(self.px_per_cm_x)
        dy_cm = float(self.sign_y) * raw_y / float(self.px_per_cm_y)
        return (round(dx_cm, 2), round(dy_cm, 2))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "px_per_cm_x": round(float(self.px_per_cm_x), 3),
            "px_per_cm_y": round(float(self.px_per_cm_y), 3),
            "sign_x": int(self.sign_x),
            "sign_y": int(self.sign_y),
            "swap_xy": bool(self.swap_xy),
            "max_offset_cm": round(float(self.max_offset_cm), 2),
            "max_age_sec": round(float(self.max_age_sec), 2),
            "calibrated": bool(self.calibrated),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CmScaleConfig":
        return cls(
            px_per_cm_x=float(d.get("px_per_cm_x", 24.0)),
            px_per_cm_y=float(d.get("px_per_cm_y", d.get("px_per_cm_x", 24.0))),
            sign_x=int(d.get("sign_x", 1)),
            sign_y=int(d.get("sign_y", 1)),
            swap_xy=bool(d.get("swap_xy", False)),
            max_offset_cm=float(d.get("max_offset_cm", 3.0)),
            max_age_sec=float(d.get("max_age_sec", 0.6)),
            calibrated=bool(d.get("calibrated", False)),
        )


def load_cm_scale(
    role: str = "arm_cam",
    cam_index: int = 3,
    *,
    config_path: Optional[Path] = None,
    override_path: Optional[Path] = None,
    use_override: bool = True,
) -> CmScaleConfig:
    """`robot_state/cm_scale_<role>.json` 실측 오버라이드 -> `vision/config.yaml` -> 기본값 순으로 로드한다."""
    if use_override:
        op = cm_scale_path(role, cam_index) if override_path is None else Path(override_path)
        if op.exists():
            try:
                return CmScaleConfig.from_dict(json.loads(op.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, TypeError):
                pass
    cfg_p = Path(__file__).resolve().parent / "config.yaml" if config_path is None else Path(config_path)
    if cfg_p.exists():
        try:
            import yaml  # type: ignore

            raw = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) or {}
            rt = raw.get("vision_runtime") or {}
            sec = rt.get(str(role or "cam1")) or {}
            off_cfg = sec.get("offset_cm")
            if isinstance(off_cfg, Mapping):
                return CmScaleConfig.from_dict(off_cfg)
        except Exception:  # noqa: BLE001 — yaml 미설치·손상 시 기본값으로 안전 복귀
            pass
    default_px = 24.0 if str(role or "").strip() == "arm_cam" else 35.0
    return CmScaleConfig(px_per_cm_x=default_px, px_per_cm_y=default_px)


def save_cm_scale(path: Path, scale: Optional[CmScaleConfig]) -> Optional[CmScaleConfig]:
    if scale is None:
        path.unlink(missing_ok=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(scale.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return scale


def calibrate_scale_from_shift(
    ref_px: Sequence[float],
    cur_px: Sequence[float],
    *,
    known_dx_cm: float = 0.0,
    known_dy_cm: float = 0.0,
    base_scale: Optional[CmScaleConfig] = None,
) -> CmScaleConfig:
    """기준 위치(`ref_px`)에서 컵을 실제 cm(`known_dx_cm` 또는 `known_dy_cm`) 옮긴 픽셀(`cur_px`)로 비율·부호를 자동 계산한다."""
    base = replace(base_scale) if base_scale is not None else CmScaleConfig()
    dx_px = float(cur_px[0]) - float(ref_px[0])
    dy_px = float(cur_px[1]) - float(ref_px[1])
    kdx = float(known_dx_cm)
    kdy = float(known_dy_cm)
    if abs(kdx) < 1e-4 and abs(kdy) < 1e-4:
        raise ValueError("known_dx_cm 또는 known_dy_cm 중 하나는 0이 아닌 실측 거리(cm)여야 합니다.")

    # 단일 축 실측 시 주 이동 픽셀 축을 자동 판별해 swap_xy / sign / px_per_cm 을 동시에 산출
    if abs(kdx) >= 1e-4 and abs(kdy) < 1e-4:
        if abs(dx_px) < 2.0 and abs(dy_px) < 2.0:
            raise ValueError(f"픽셀 변화가 너무 작습니다(dx={dx_px:.1f}px, dy={dy_px:.1f}px). 컵을 1~2cm 이상 옮겨 주세요.")
        swap = abs(dy_px) > 1.5 * abs(dx_px)
        dom = dy_px if swap else dx_px
        px_cm = abs(dom) / abs(kdx)
        sign_x = 1 if (dom * kdx) >= 0.0 else -1
        # 아직 y축을 따로 재지 않았다면 등방 픽셀 가정으로 y 비율도 동기화
        px_cm_y = px_cm if not base.calibrated else base.px_per_cm_y
        return CmScaleConfig(
            px_per_cm_x=px_cm,
            px_per_cm_y=px_cm_y,
            sign_x=sign_x,
            sign_y=base.sign_y,
            swap_xy=swap,
            max_offset_cm=base.max_offset_cm,
            max_age_sec=base.max_age_sec,
            calibrated=True,
        )

    if abs(kdy) >= 1e-4 and abs(kdx) < 1e-4:
        if abs(dx_px) < 2.0 and abs(dy_px) < 2.0:
            raise ValueError(f"픽셀 변화가 너무 작습니다(dx={dx_px:.1f}px, dy={dy_px:.1f}px). 컵을 1~2cm 이상 옮겨 주세요.")
        dom = dx_px if base.swap_xy else dy_px
        if abs(dom) < 2.0:
            dom = dy_px if abs(dy_px) >= abs(dx_px) else dx_px
        px_cm_y = abs(dom) / abs(kdy)
        sign_y = 1 if (dom * kdy) >= 0.0 else -1
        px_cm_x = px_cm_y if not base.calibrated else base.px_per_cm_x
        return CmScaleConfig(
            px_per_cm_x=px_cm_x,
            px_per_cm_y=px_cm_y,
            sign_x=base.sign_x,
            sign_y=sign_y,
            swap_xy=base.swap_xy,
            max_offset_cm=base.max_offset_cm,
            max_age_sec=base.max_age_sec,
            calibrated=True,
        )

    # 두 축 동시 실측
    raw_x, raw_y = (dy_px, dx_px) if base.swap_xy else (dx_px, dy_px)
    if abs(raw_x) < 2.0 or abs(raw_y) < 2.0:
        raise ValueError("두 축 동시 보정 시 x·y 픽셀 변화가 모두 2px 이상이어야 합니다.")
    return CmScaleConfig(
        px_per_cm_x=abs(raw_x) / abs(kdx),
        px_per_cm_y=abs(raw_y) / abs(kdy),
        sign_x=1 if (raw_x * kdx) >= 0.0 else -1,
        sign_y=1 if (raw_y * kdy) >= 0.0 else -1,
        swap_xy=base.swap_xy,
        max_offset_cm=base.max_offset_cm,
        max_age_sec=base.max_age_sec,
        calibrated=True,
    )


@dataclass
class PickupRef:
    """티칭 정위치 픽업 기준점 및 선택적 픽셀/mm 환산 스케일."""

    ref_center_norm: Tuple[float, float]
    max_offset_norm: float = 0.15
    belt_axis: Tuple[float, float] = (1.0, 0.0)
    mm_per_norm_x: Optional[float] = None
    mm_per_norm_y: Optional[float] = None
    ref_center_px: Optional[Tuple[float, float]] = None
    frame_wh: Optional[Tuple[int, int]] = None

    def normalized_axis(self) -> Tuple[float, float]:
        ax, ay = float(self.belt_axis[0]), float(self.belt_axis[1])
        n = math.hypot(ax, ay)
        if n < 1e-6:
            return (1.0, 0.0)
        return (ax / n, ay / n)

    def resolve_ref_px(self, frame_wh: Optional[Tuple[int, int]] = None) -> Tuple[float, float]:
        if self.ref_center_px is not None and len(self.ref_center_px) == 2:
            return (float(self.ref_center_px[0]), float(self.ref_center_px[1]))
        fw, fh = frame_wh if frame_wh is not None else (self.frame_wh if self.frame_wh is not None else (640, 480))
        return (float(self.ref_center_norm[0]) * float(fw), float(self.ref_center_norm[1]) * float(fh))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ref_center_norm": [round(float(self.ref_center_norm[0]), 4), round(float(self.ref_center_norm[1]), 4)],
            "ref_center_px": None
            if self.ref_center_px is None
            else [round(float(self.ref_center_px[0]), 1), round(float(self.ref_center_px[1]), 1)],
            "frame_wh": None if self.frame_wh is None else [int(self.frame_wh[0]), int(self.frame_wh[1])],
            "max_offset_norm": round(float(self.max_offset_norm), 4),
            "belt_axis": [round(float(v), 4) for v in self.normalized_axis()],
            "mm_per_norm_x": None if self.mm_per_norm_x is None else round(float(self.mm_per_norm_x), 2),
            "mm_per_norm_y": None if self.mm_per_norm_y is None else round(float(self.mm_per_norm_y), 2),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PickupRef":
        rc = d["ref_center_norm"]
        if len(rc) != 2:
            raise ValueError("ref_center_norm 은 [x, y] 2개 값이어야 합니다.")
        rx, ry = float(rc[0]), float(rc[1])
        if not (0.0 <= rx <= 1.0 and 0.0 <= ry <= 1.0):
            raise ValueError(f"ref_center_norm 범위 오류(0~1): {(rx, ry)}")
        ba = d.get("belt_axis") or [1.0, 0.0]
        rpx = d.get("ref_center_px")
        ref_px = (float(rpx[0]), float(rpx[1])) if isinstance(rpx, (list, tuple)) and len(rpx) == 2 else None
        fwh = d.get("frame_wh")
        wh = (int(fwh[0]), int(fwh[1])) if isinstance(fwh, (list, tuple)) and len(fwh) == 2 else None
        return cls(
            ref_center_norm=(rx, ry),
            max_offset_norm=max(0.01, float(d.get("max_offset_norm", 0.15))),
            belt_axis=(float(ba[0]), float(ba[1])),
            mm_per_norm_x=None if d.get("mm_per_norm_x") is None else float(d["mm_per_norm_x"]),
            mm_per_norm_y=None if d.get("mm_per_norm_y") is None else float(d["mm_per_norm_y"]),
            ref_center_px=ref_px,
            frame_wh=wh,
        )


def load_pickup_ref(path: Path) -> Optional[PickupRef]:
    if not path.exists():
        return None
    try:
        return PickupRef.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_pickup_ref(path: Path, ref: Optional[PickupRef]) -> Optional[PickupRef]:
    if ref is None:
        path.unlink(missing_ok=True)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(ref.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return ref


@dataclass
class PickupRLSConfig:
    max_corr_deg: float = 8.0  # 집기 관절 최대 허용 보정각 (±8° 안전 클램프)
    forget: float = 0.95  # 망각 계수 λ
    init_intercept_cov: float = 0.10  # 정위치(0,0) 절편은 좁은 사전분산 (조기 정지 학습이 정위치 티칭을 오염시키지 않게)
    init_slope_cov: float = 200.0  # 시각 오차(0.05~0.15) → 관절각(2~6°) 기울기 빠른 수렴(1~2회)용 사전분산
    max_cov_trace: float = 500.0  # 공분산 폭주(Windup) 방지 상한
    primary_explore_joint: int = 1  # 재시도 탐색 주 관절 (기본 1 = 베이스 수평 회전)
    retry_steps_deg: Tuple[float, ...] = (2.5, -2.5, 5.0, -5.0)  # 실패 시 탐색 보정 스텝


class PickupOffsetRLS:
    """시각 오차 `(dx, dy)` → 집기 관절 `{1,2,3,4}` 보정각 `Δq` 온라인 RLS 학습기 (역전파 0, PyTorch 0)."""

    def __init__(self, cfg: Optional[PickupRLSConfig] = None) -> None:
        self.cfg = replace(cfg) if cfg is not None else PickupRLSConfig()
        # W shape: (4 joints, 3 features = [1, dx, dy])
        self.W = np.zeros((len(PICKUP_JOINTS), 3), dtype=np.float64)
        self.P = np.diag([
            float(self.cfg.init_intercept_cov),
            float(self.cfg.init_slope_cov),
            float(self.cfg.init_slope_cov),
        ]).astype(np.float64)
        self.n_updates: int = 0
        self.history: List[Dict[str, Any]] = []

    @staticmethod
    def _phi(offset_norm: Sequence[float]) -> np.ndarray:
        return np.array([1.0, float(offset_norm[0]), float(offset_norm[1])], dtype=np.float64)

    def _clamp(self, val: float) -> float:
        lim = float(self.cfg.max_corr_deg)
        return float(max(-lim, min(lim, float(val))))

    def predict(self, offset_norm: Sequence[float]) -> Dict[int, float]:
        """시각 오차 `(dx, dy)`에 대한 관절 `{1,2,3,4}` 권장 보정각(도)을 반환한다."""
        phi = self._phi(offset_norm)
        raw = self.W @ phi
        return {j: round(self._clamp(raw[idx]), 3) for idx, j in enumerate(PICKUP_JOINTS)}

    def suggest_retry_delta(
        self,
        offset_norm: Sequence[float],
        attempt: int = 0,
        belt_error_norm: Optional[float] = None,
    ) -> Dict[int, float]:
        """재시도 회차(`attempt=0,1,2,3...`)에 맞는 안전한 집기 보정각을 반환한다.

        - `attempt == 0`: 현재 RLS 예측값 그대로 사용.
        - `attempt >= 1`: RLS 예측값에 탐색 스텝을 더해 반환하며, 오차 부호(`belt_error_norm`) 방향으로 먼저 탐색한다.
        """
        base = self.predict(offset_norm)
        att = int(attempt)
        if att <= 0 or not self.cfg.retry_steps_deg:
            return base
        step_idx = (att - 1) % len(self.cfg.retry_steps_deg)
        step = float(self.cfg.retry_steps_deg[step_idx])
        err_sign = float(offset_norm[0]) if belt_error_norm is None else float(belt_error_norm)
        if err_sign < -1e-4:
            step = -step
        pj = int(self.cfg.primary_explore_joint)
        if pj in base:
            base[pj] = round(self._clamp(base[pj] + step), 3)
        return base

    def update(self, offset_norm: Sequence[float], applied_delta_deg: Mapping[Any, float]) -> Dict[int, float]:
        """파지에 성공한 `(offset_norm, applied_delta_deg)` 쌍으로 RLS를 1스텝 닫힌 해로 갱신한다."""
        phi = self._phi(offset_norm)
        y = np.zeros(len(PICKUP_JOINTS), dtype=np.float64)
        for idx, j in enumerate(PICKUP_JOINTS):
            val = applied_delta_deg.get(j, applied_delta_deg.get(str(j), 0.0))
            y[idx] = self._clamp(float(val))

        lam = max(0.5, min(1.0, float(self.cfg.forget)))
        p_phi = self.P @ phi
        denom = lam + float(phi @ p_phi)
        k_gain = p_phi / max(denom, 1e-9)  # (3,)
        err = y - (self.W @ phi)  # (4,)
        self.W = self.W + np.outer(err, k_gain)
        p_new = (self.P - np.outer(k_gain, p_phi)) / lam
        p_new = 0.5 * (p_new + p_new.T)
        tr = float(np.trace(p_new))
        if tr > float(self.cfg.max_cov_trace):
            p_new *= float(self.cfg.max_cov_trace) / tr
        self.P = p_new
        self.n_updates += 1
        self.history.append(
            {
                "offset_norm": [round(float(offset_norm[0]), 4), round(float(offset_norm[1]), 4)],
                "delta_deg": {str(j): round(float(y[idx]), 3) for idx, j in enumerate(PICKUP_JOINTS)},
            }
        )
        if len(self.history) > 100:
            self.history = self.history[-100:]
        return self.predict(offset_norm)

    def reset(self) -> float:
        """학습된 보정 계수를 정확히 0.0으로 스냅백한다."""
        self.W.fill(0.0)
        self.P = np.diag([
            float(self.cfg.init_intercept_cov),
            float(self.cfg.init_slope_cov),
            float(self.cfg.init_slope_cov),
        ]).astype(np.float64)
        self.n_updates = 0
        self.history.clear()
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": 1,
            "joints": list(PICKUP_JOINTS),
            "W": self.W.tolist(),
            "P": self.P.tolist(),
            "n_updates": int(self.n_updates),
            "cfg": asdict(self.cfg),
            "history": list(self.history),
        }

    def save(self, path: Path = DEFAULT_PICKUP_RLS_PATH) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return p

    @classmethod
    def load(cls, path: Path = DEFAULT_PICKUP_RLS_PATH, cfg: Optional[PickupRLSConfig] = None) -> "PickupOffsetRLS":
        rls = cls(cfg=cfg)
        p = Path(path)
        if not p.exists():
            return rls
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            w = np.asarray(d["W"], dtype=np.float64)
            pm = np.asarray(d["P"], dtype=np.float64)
            if w.shape == rls.W.shape and pm.shape == rls.P.shape:
                rls.W = w
                rls.P = pm
                rls.n_updates = int(d.get("n_updates", 0))
                rls.history = list(d.get("history", []))[-100:]
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return rls


def compute_offset_payload(
    cup: Mapping[str, Any],
    ref: Optional[PickupRef],
    rls: Optional[PickupOffsetRLS] = None,
    *,
    cm_scale: Optional[CmScaleConfig] = None,
    frame_wh: Optional[Tuple[int, int]] = None,
    now: Optional[float] = None,
) -> Dict[str, Any]:
    """`GET /cup` 스냅샷 + 기준점(`PickupRef`) + `CmScaleConfig` + `PickupOffsetRLS`로 `GET /offset` 응답을 구성한다.

    이슈 #110 합의 핵심 키(`ok`, `dx_cm`, `dy_cm`, `confidence`, `stable`, `seq`, `time`)와
    기존 PR #114 정규화·RLS 키를 모두 포함한다 (`GET /cup` 12키 계약과 완전 분리).
    """
    scale = cm_scale if cm_scale is not None else CmScaleConfig()
    ts_now = round(time.time() if now is None else float(now), 3)
    center = cup.get("center_norm")
    center_px_raw = cup.get("center_px")
    is_cup = bool(cup.get("is_cup", False))
    stable = bool(cup.get("stable", False))
    conf = round(float(cup.get("confidence", 0.0) or 0.0), 3)
    seq = int(cup.get("seq", 0) or 0)
    age_val = cup.get("age_sec")
    age_sec = None if age_val is None else round(float(age_val), 3)
    fresh = (age_sec is None) or (age_sec <= float(scale.max_age_sec))
    rls_updates = int(rls.n_updates) if rls is not None else 0

    c_px: Optional[Tuple[float, float]] = None
    if isinstance(center_px_raw, (list, tuple)) and len(center_px_raw) == 2:
        c_px = (float(center_px_raw[0]), float(center_px_raw[1]))
    elif isinstance(center, (list, tuple)) and len(center) == 2 and frame_wh is not None:
        c_px = (float(center[0]) * float(frame_wh[0]), float(center[1]) * float(frame_wh[1]))

    base_meta = {
        "confidence": conf,
        "seq": seq,
        "time": ts_now,
        "age_sec": age_sec,
        "max_offset_cm": round(float(scale.max_offset_cm), 2),
        "px_per_cm": [round(float(scale.px_per_cm_x), 2), round(float(scale.px_per_cm_y), 2)],
        "calibrated": bool(scale.calibrated),
    }

    if ref is None:
        return {
            "ok": False,
            "dx_cm": None,
            "dy_cm": None,
            "reason": "픽업 기준점 미설정 — 컵을 정위치에 두고 기준점을 저장해 주세요",
            "dx_px": None,
            "dy_px": None,
            "ref_center_px": None,
            "center_px": None if c_px is None else [round(c_px[0], 1), round(c_px[1], 1)],
            "in_range_cm": False,
            "has_ref": False,
            "ref_center_norm": None,
            "center_norm": list(center) if center is not None else None,
            "offset_norm": None,
            "offset_dist_norm": None,
            "belt_error_norm": None,
            "offset_mm": None,
            "in_range": False,
            "max_offset_norm": 0.15,
            "is_cup": is_cup,
            "stable": stable,
            "suggested_delta_deg": {str(j): 0.0 for j in PICKUP_JOINTS},
            "rls_updates": rls_updates,
            **base_meta,
        }

    rc = ref.ref_center_norm
    ref_px = ref.resolve_ref_px(frame_wh=frame_wh)
    if center is None or len(center) < 2 or c_px is None:
        reason = "오래된 카메라 프레임" if not fresh else "컵 미감지"
        return {
            "ok": False,
            "dx_cm": None,
            "dy_cm": None,
            "reason": reason,
            "dx_px": None,
            "dy_px": None,
            "ref_center_px": [round(ref_px[0], 1), round(ref_px[1], 1)],
            "center_px": None,
            "in_range_cm": False,
            "has_ref": True,
            "ref_center_norm": [round(rc[0], 4), round(rc[1], 4)],
            "center_norm": None,
            "offset_norm": None,
            "offset_dist_norm": None,
            "belt_error_norm": None,
            "offset_mm": None,
            "in_range": False,
            "max_offset_norm": round(float(ref.max_offset_norm), 4),
            "is_cup": is_cup,
            "stable": stable,
            "suggested_delta_deg": {str(j): 0.0 for j in PICKUP_JOINTS},
            "rls_updates": rls_updates,
            **base_meta,
        }

    dx = float(center[0]) - float(rc[0])
    dy = float(center[1]) - float(rc[1])
    dist = math.hypot(dx, dy)
    ax, ay = ref.normalized_axis()
    belt_err = dx * ax + dy * ay
    in_range = dist <= float(ref.max_offset_norm)

    dx_px = round(float(c_px[0]) - float(ref_px[0]), 1)
    dy_px = round(float(c_px[1]) - float(ref_px[1]), 1)
    dx_cm, dy_cm = scale.pixels_to_cm(dx_px, dy_px)
    in_range_cm = (abs(dx_cm) <= float(scale.max_offset_cm)) and (abs(dy_cm) <= float(scale.max_offset_cm))

    if not fresh:
        ok, reason = False, f"오래된 카메라 프레임 ({age_sec:.2f}s > {scale.max_age_sec:.2f}s)"
    elif not is_cup:
        ok, reason = False, "등록된 컵이 감지되지 않음"
    elif not stable:
        ok, reason = False, "컵 위치 확정 대기 중 (stable=False)"
    elif not in_range_cm:
        ok, reason = False, f"허용 범위 초과 (±{scale.max_offset_cm:.1f} cm 밖: dx={dx_cm:+.2f}, dy={dy_cm:+.2f})"
    else:
        ok, reason = True, ""

    off_mm = [round(dx_cm * 10.0, 1), round(dy_cm * 10.0, 1)]
    if ref.mm_per_norm_x is not None and ref.mm_per_norm_y is not None:
        off_mm = [round(dx * ref.mm_per_norm_x, 1), round(dy * ref.mm_per_norm_y, 1)]
    elif ref.mm_per_norm_x is not None:
        off_mm = [round(dx * ref.mm_per_norm_x, 1), round(dy * ref.mm_per_norm_x, 1)]

    pred = rls.predict((dx, dy)) if rls is not None else {j: 0.0 for j in PICKUP_JOINTS}
    return {
        "ok": bool(ok),
        "dx_cm": dx_cm,
        "dy_cm": dy_cm,
        "reason": reason,
        "dx_px": dx_px,
        "dy_px": dy_px,
        "ref_center_px": [round(ref_px[0], 1), round(ref_px[1], 1)],
        "center_px": [round(c_px[0], 1), round(c_px[1], 1)],
        "in_range_cm": bool(in_range_cm),
        "has_ref": True,
        "ref_center_norm": [round(rc[0], 4), round(rc[1], 4)],
        "center_norm": [round(float(center[0]), 4), round(float(center[1]), 4)],
        "offset_norm": [round(dx, 4), round(dy, 4)],
        "offset_dist_norm": round(dist, 4),
        "belt_error_norm": round(belt_err, 4),
        "offset_mm": off_mm,
        "in_range": bool(in_range),
        "max_offset_norm": round(float(ref.max_offset_norm), 4),
        "is_cup": is_cup,
        "stable": stable,
        "suggested_delta_deg": {str(j): round(float(v), 3) for j, v in pred.items()},
        "rls_updates": rls_updates,
        **base_meta,
    }


def _run_demo() -> int:
    """컨베이어 조기 정지(-0.10, -0.05 등) 시행착오 → 선형 보간 1트 성공 자가학습 데모."""
    rls = PickupOffsetRLS()
    # 가상 물리 법칙: 베이스 관절(J1)은 시각 오차 dx 1.0당 +40° 비례, 허용 오차 ±1.0°
    true_slope_j1 = 40.0

    def _phys_grasp_ok(dx: float, delta: Dict[int, float]) -> bool:
        needed = true_slope_j1 * dx
        return abs(delta[1] - needed) <= 1.0

    print("=== 컨베이어 조기 정지 위치 오차 보정 온라인 RLS 데모 ===")
    for ep, dx in enumerate([-0.10, -0.10, -0.05, +0.08], start=1):
        for att in range(5):
            cand = rls.suggest_retry_delta((dx, 0.0), attempt=att, belt_error_norm=dx)
            ok = _phys_grasp_ok(dx, cand)
            if ok:
                rls.update((dx, 0.0), cand)
                print(f"  [에피소드 {ep}] 오차 dx={dx:+.3f} (정답 J1={true_slope_j1*dx:+.1f}°) → {att+1}트 성공! 적용 J1={cand[1]:+.2f}° (누적 학습 {rls.n_updates}회)")
                break
        else:
            print(f"  [에피소드 {ep}] 오차 dx={dx:+.3f} → 재시도 실패")
    return 0


def _run_measure_cm(
    cli,
    *,
    true_dx_cm: float = 0.0,
    true_dy_cm: float = 0.0,
    samples: int = 10,
    interval_sec: float = 0.25,
) -> Dict[str, Any]:
    """이슈 #110 실측 도구: 컵을 ±1·±2 cm 옮긴 상태에서 N회 판별하고 cm 오차 통계를 계산한다."""
    rows: List[Dict[str, Any]] = []
    for _ in range(int(samples)):
        off = cli.get_offset()
        rows.append(
            {
                "ok": bool(off.get("ok", False)),
                "dx_cm": off.get("dx_cm"),
                "dy_cm": off.get("dy_cm"),
                "dx_px": off.get("dx_px"),
                "dy_px": off.get("dy_px"),
                "confidence": off.get("confidence"),
                "reason": off.get("reason", ""),
            }
        )
        time.sleep(max(0.05, float(interval_sec)))

    valid = [r for r in rows if r["dx_cm"] is not None and r["dy_cm"] is not None]
    if not valid:
        return {"samples": int(samples), "valid": 0, "rows": rows}
    dxs = np.array([float(r["dx_cm"]) for r in valid], dtype=np.float64)
    dys = np.array([float(r["dy_cm"]) for r in valid], dtype=np.float64)
    err_x = np.abs(dxs - float(true_dx_cm))
    err_y = np.abs(dys - float(true_dy_cm))
    return {
        "samples": int(samples),
        "valid": len(valid),
        "ok_count": sum(1 for r in rows if r["ok"]),
        "true_dx_cm": round(float(true_dx_cm), 2),
        "true_dy_cm": round(float(true_dy_cm), 2),
        "mean_dx_cm": round(float(dxs.mean()), 3),
        "std_dx_cm": round(float(dxs.std()), 3),
        "mae_dx_cm": round(float(err_x.mean()), 3),
        "max_err_dx_cm": round(float(err_x.max()), 3),
        "mean_dy_cm": round(float(dys.mean()), 3),
        "std_dy_cm": round(float(dys.std()), 3),
        "mae_dy_cm": round(float(err_y.mean()), 3),
        "max_err_dy_cm": round(float(err_y.max()), 3),
        "rows": rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="비전 컵 위치 차이(cm, #110) · 보정(px->cm) · 온라인 RLS CLI")
    ap.add_argument("--role", default="arm_cam", choices=["cam1", "arm_cam"])
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--set-ref", action="store_true", help="현재 감지된 컵 위치를 픽업 기준점으로 저장")
    ap.add_argument("--calibrate-dx-cm", type=float, default=None, help="컵을 벨트 방향으로 이동한 실측 cm로 px_per_cm 자동 보정")
    ap.add_argument("--calibrate-dy-cm", type=float, default=None, help="컵을 벨트 가로 방향으로 이동한 실측 cm로 px_per_cm 자동 보정")
    ap.add_argument("--measure", action="store_true", help="이슈 #110 ±1·±2cm N회 실측 오차(cm) 집계")
    ap.add_argument("--true-dx-cm", type=float, default=0.0, help="--measure 시 실제 벨트 방향 이동 거리(cm)")
    ap.add_argument("--true-dy-cm", type=float, default=0.0, help="--measure 시 실제 가로 방향 이동 거리(cm)")
    ap.add_argument("--samples", type=int, default=10, help="--measure 반복 횟수 (기본 10)")
    ap.add_argument("--watch", action="store_true", help="0.4초마다 실시간 cm 오차·권장 보정각 표시")
    ap.add_argument("--demo", action="store_true", help="조기 정지 온라인 RLS 자가학습 데모 실행")
    args = ap.parse_args(argv)

    if args.demo:
        return _run_demo()

    from vision.vision_client import VisionClient

    cli = VisionClient.from_config(args.role)
    if args.host:
        cli.host = args.host
        cli.base = f"http://{cli.host}:{cli.port}"
    if args.port:
        cli.port = int(args.port)
        cli.base = f"http://{cli.host}:{cli.port}"

    if args.set_ref:
        res = cli.set_pickup_ref()
        print("픽업 기준점 저장 완료:", json.dumps(res, ensure_ascii=False))
        return 0

    if args.calibrate_dx_cm is not None or args.calibrate_dy_cm is not None:
        res = cli.calibrate_pickup_scale(
            known_dx_cm=0.0 if args.calibrate_dx_cm is None else float(args.calibrate_dx_cm),
            known_dy_cm=0.0 if args.calibrate_dy_cm is None else float(args.calibrate_dy_cm),
        )
        sc = res.get("scale") or {}
        print("px->cm 보정 완료:", json.dumps(sc, ensure_ascii=False))
        print("\n[vision/config.yaml 반영용]")
        print(f"    offset_cm:\n      px_per_cm_x: {sc.get('px_per_cm_x')}\n      px_per_cm_y: {sc.get('px_per_cm_y')}")
        print(f"      sign_x: {sc.get('sign_x')}\n      sign_y: {sc.get('sign_y')}\n      swap_xy: {str(sc.get('swap_xy')).lower()}")
        print(f"      max_offset_cm: {sc.get('max_offset_cm')}\n      calibrated: true")
        return 0

    if args.measure:
        rep = _run_measure_cm(
            cli,
            true_dx_cm=args.true_dx_cm,
            true_dy_cm=args.true_dy_cm,
            samples=args.samples,
        )
        print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, ensure_ascii=False, indent=2))
        if rep.get("valid", 0) > 0:
            print(
                f"\n| true ({rep['true_dx_cm']:+.1f}, {rep['true_dy_cm']:+.1f}) cm | "
                f"mean ({rep['mean_dx_cm']:+.2f}, {rep['mean_dy_cm']:+.2f}) cm | "
                f"MAE ({rep['mae_dx_cm']:.2f}, {rep['mae_dy_cm']:.2f}) cm | "
                f"max ({rep['max_err_dx_cm']:.2f}, {rep['max_err_dy_cm']:.2f}) cm | "
                f"ok {rep['ok_count']}/{rep['samples']} |"
            )
        return 0

    try:
        while True:
            off = cli.get_offset()
            print(
                f"ok={off.get('ok')} dx_cm={off.get('dx_cm')} dy_cm={off.get('dy_cm')} "
                f"dx_px={off.get('dx_px')} dy_px={off.get('dy_px')} "
                f"conf={off.get('confidence')} stable={off.get('stable')} seq={off.get('seq')} "
                f"reason={off.get('reason')!r}"
            )
            if not args.watch:
                break
            time.sleep(0.4)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
