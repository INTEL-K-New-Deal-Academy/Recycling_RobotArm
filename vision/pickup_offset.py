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


@dataclass
class PickupRef:
    """티칭 정위치 픽업 기준점 및 선택적 mm 환산 스케일."""

    ref_center_norm: Tuple[float, float]
    max_offset_norm: float = 0.15
    belt_axis: Tuple[float, float] = (1.0, 0.0)
    mm_per_norm_x: Optional[float] = None
    mm_per_norm_y: Optional[float] = None

    def normalized_axis(self) -> Tuple[float, float]:
        ax, ay = float(self.belt_axis[0]), float(self.belt_axis[1])
        n = math.hypot(ax, ay)
        if n < 1e-6:
            return (1.0, 0.0)
        return (ax / n, ay / n)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ref_center_norm": [round(float(self.ref_center_norm[0]), 4), round(float(self.ref_center_norm[1]), 4)],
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
        return cls(
            ref_center_norm=(rx, ry),
            max_offset_norm=max(0.01, float(d.get("max_offset_norm", 0.15))),
            belt_axis=(float(ba[0]), float(ba[1])),
            mm_per_norm_x=None if d.get("mm_per_norm_x") is None else float(d["mm_per_norm_x"]),
            mm_per_norm_y=None if d.get("mm_per_norm_y") is None else float(d["mm_per_norm_y"]),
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
) -> Dict[str, Any]:
    """`GET /cup` 스냅샷 + 기준점(`PickupRef`) + `PickupOffsetRLS`로 표준 `GET /offset` 응답을 구성한다."""
    center = cup.get("center_norm")
    is_cup = bool(cup.get("is_cup", False))
    stable = bool(cup.get("stable", False))
    rls_updates = int(rls.n_updates) if rls is not None else 0

    if ref is None:
        return {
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
        }

    rc = ref.ref_center_norm
    if center is None or len(center) < 2:
        return {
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
        }

    dx = float(center[0]) - float(rc[0])
    dy = float(center[1]) - float(rc[1])
    dist = math.hypot(dx, dy)
    ax, ay = ref.normalized_axis()
    belt_err = dx * ax + dy * ay
    in_range = dist <= float(ref.max_offset_norm)
    off_mm = None
    if ref.mm_per_norm_x is not None and ref.mm_per_norm_y is not None:
        off_mm = [round(dx * ref.mm_per_norm_x, 1), round(dy * ref.mm_per_norm_y, 1)]
    elif ref.mm_per_norm_x is not None:
        off_mm = [round(dx * ref.mm_per_norm_x, 1), round(dy * ref.mm_per_norm_x, 1)]

    pred = rls.predict((dx, dy)) if rls is not None else {j: 0.0 for j in PICKUP_JOINTS}
    return {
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="비전 벨트 정지 오차 측정 & 온라인 RLS 보정 CLI")
    ap.add_argument("--role", default="cam1", choices=["cam1", "arm_cam"])
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--set-ref", action="store_true", help="현재 감지된 컵 위치를 픽업 기준점으로 저장")
    ap.add_argument("--watch", action="store_true", help="0.4초마다 실시간 오차·권장 보정각 표시")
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

    try:
        while True:
            off = cli.get_offset()
            print(
                f"ref={off['ref_center_norm']} cur={off['center_norm']} "
                f"offset={off['offset_norm']} in_range={off['in_range']} "
                f"delta_deg={off['suggested_delta_deg']} (rls={off['rls_updates']})"
            )
            if not args.watch:
                break
            time.sleep(0.4)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
