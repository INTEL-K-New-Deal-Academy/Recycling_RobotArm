"""무게 변화 대응 걸쇠 보정 + 실패 시 시행착오 자가학습 제어기 (`vision/adaptive_hook.py`).

담당: D (승준, @5Color) × A (제어 협업). `arm/` 폴더는 1줄도 수정하지 않고 import만 한다.

핵심 동작 원리 (빈 컵 티칭 기준 `poses.json` → 팥·음료 등 무게가 달라져도 자동 적응)
  1. `lift_cup` 도달 직후 어깨(2)·팔꿈치(3)·손목피치(4)의 **서보 처짐(`목표각 - 실제각`)**과
     **모터 부하(`Present_Load`, 레지스터 60)**를 다중 샘플 평균으로 읽어 **무게 지수 `w`**를 측정한다.
  2. 온라인 최소자승법(`WeightCompRLS`, `robot_state/memory/hook_rls.json`)으로 무게 `w`에 필요한
     걸쇠·판자 높이 보상각 `Δθ(w) = θ0 + k·w` (안전 상한 `±6°`)를 미리 계산해 적용한다.
     (`+Δθ` = SO-101 기구학 기준 컵 수평을 유지하며 `+Z` 수직 상승)
  3. `remove_lid → pass_board` 직후 `check_lid` 자세에서 **암캠(`:8766` `GET /cup`의 `has_lid`)**
     또는 `--manual-check`로 뚜껑 제거 성공 여부를 판정한다:
       - 성공(`has_lid == False`): 이번 `(w, Δθ)`를 RLS 메모리에 강화 저장 → 바로 `pour → drop → home`.
       - 실패(`has_lid == True`): `board_bypass`로 판자를 피해 복귀 후 탐색 스케줄(`+2°, -2°, +4°`)로
         최대 3회 시행착오 재시도 → 성공한 `(w, Δθ)`를 RLS에 즉시 학습해 다음부터 첫 시도 성공!
  ※ 2·3번의 판자(`pass_board`·`board_bypass`) 흐름은 12/4에 판자를 쓰지 않기로 하면서(#96·#98) 시연에서 쓰지 않는다.
     지금 Pi 팔 경로에서는 무게 보정 부분(`AdaptiveHookConfig`, `WeightCompRLS`, `measure_cup_weight`,
     `compute_joint_lift_deltas`)만 `arm/weight_comp.py`가 가져다 쓴다 (#131). 나머지는 노트북 단독 실험용이다.

실행 예시:
  python -m vision.adaptive_hook --port fake                        # 가상 팔로 무거운 컵 시행착오 학습 검증
  python -m vision.adaptive_hook --port COM4 --slow --calibrate-empty  # 빈 컵 영점(기준선) 보정
  python -m vision.adaptive_hook --port COM4 --slow --manual-check  # 실기(암캠 미등록 시 y/n 확인으로 팥 무게 학습)
  python -m vision.adaptive_hook --port COM4 --arm-cam              # 실기 + 암캠(:8766) 완전 자동 폐루프
  python -m vision.adaptive_hook --pi-monitor --pi-host 192.168.0.114 --label beans_150g  # Pi :8001 원격 실시간 무게 모니터링 + JSONL 로그
  python -m vision.adaptive_hook --pi-calibrate-empty --pi-host 192.168.0.114             # Pi :8001 빈 컵 영점 원격 저장
  python -m vision.adaptive_hook --pi-monitor --pi-fake                                   # Pi 없이 가상 시나리오 모니터링 데모
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from vision.dtra_skills import ARM_JOINTS, TICKS_TO_DEG, ensure_arm_on_path, plan_segment

log = logging.getLogger("vision.adaptive_hook")

DEFAULT_HOOK_RLS_PATH = Path("robot_state/memory/hook_rls.json")
DEFAULT_WEIGHT_LOG_PATH = Path("robot_state/logs/weight_monitor.jsonl")
ARM_STATUS_PATH = Path("robot_state/arm_status.json")
LIFT_JOINTS: Tuple[int, ...] = (2, 3, 4)  # 어깨(2), 팔꿈치(3), 손목피치(4) — 중력 처짐 주요 관절
HOOK_COMP_POSES: Tuple[str, ...] = ("hook_engage", "hook_pull", "board_start", "board_end")
_POSE_LOG_RE = re.compile(r"자세\s*이동\s*:\s*([A-Za-z0-9_.-]+)")


def _write_arm_status(moving: bool, skill: str = "adaptive_hook") -> None:
    """`arm_cam` 패널이 팔 이동 중 판별을 일시 정지·리셋할 수 있도록 상태를 원자적으로 기록한다."""
    try:
        ARM_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {"skill": skill, "moving": bool(moving), "ts": round(time.time(), 3)}
        tmp = ARM_STATUS_PATH.with_name(f"{ARM_STATUS_PATH.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, ARM_STATUS_PATH)
    except Exception:  # noqa: BLE001
        pass


@dataclass
class WeightReading:
    """`lift_cup` 정지 직후 측정한 컵 무게·처짐 지표."""

    weight_index: float  # 0.0(빈 컵 기준) ~ 1.5+(무거운 컵)
    sag_deg: Dict[int, float]  # 관절별 (목표각 - 실제각), 도
    load_raw: Dict[int, float]  # 관절별 Present_Load 크기 (0~1000)
    sensor_ok: bool = True  # False면 센서 읽기 실패 — RLS 학습에 반영하지 않음

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class AdaptiveHookConfig:
    max_corr_deg: float = 6.0  # 티칭 각도 대비 최대 허용 보정각 (±6° 안전 가드)
    forget: float = 0.95  # RLS 망각 계수 λ
    init_cov: float = 4.0  # 기울기 k 초기 공분산 크기 (3~5회 시행착오로 빠르게 수렴)
    init_intercept_cov: float = 0.15  # 절편 θ0은 0 근처 좁은 사전분산 (무거운 컵 학습이 빈 컵 오프셋을 오염시키지 않게)
    max_cov_trace: float = 25.0  # 공분산 폭주(Windup) 방지 상한
    settle_measure_sec: float = 0.20  # `lift_cup` 정지 직후 잔여 진동 감쇠 대기 (200 ms)
    weight_samples: int = 5  # 무게·처짐 다중 샘플 평균 횟수 (단발 노이즈 제거)
    weight_sample_interval_sec: float = 0.02  # 샘플 간격 (20 ms)
    use_bspline: bool = True  # DTRA 단조 3차 B-스플라인(오버슈트 0)으로 연속 자세를 멈춤 없이 부드럽게 통과
    spline_via_sec: float = 0.25  # B-스플라인 경유점 전송 주기 (초)
    spline_min_leg_sec: float = 0.30  # 구간 최소 시간 (초)
    spline_time_slack: float = 1.25  # 구간 여유 배수
    max_retries: int = 3  # 뚜껑 제거 실패 시 시행착오 최대 재시도 횟수
    # 실패 시 시도할 높이 보정 탐색 스텝(도): 무거워서 처지는 경우가 많아 +2°(위로 상승) 먼저 탐색
    retry_step_offsets_deg: Tuple[float, ...] = (2.0, -2.0, 4.0, -4.0)
    # SO-ARM101 실기 FK 검증 보정 분배 비율:
    # J2/J3/J4 모두 +방향이 아래(-Z)로 내려가므로, {2: -0.5, 3: -0.5, 4: +1.0} 적용 시
    # +4°에서 dZ ≈ +9.2 mm 수직 상승 + 컵 기울기 변화(Δpitch ≈ 0.003) 최소화
    joint_lift_ratios: Dict[int, float] = field(default_factory=lambda: {2: -0.5, 3: -0.5, 4: 1.0})
    # 무게 지수 산출 정규화 기준 (어깨 처짐 4° 또는 부하 400 = weight_index 1.0)
    sag_norm_deg: float = 4.0
    load_norm_raw: float = 400.0
    # 빈 컵 기준선 (`--calibrate-empty` 또는 `--pi-calibrate-empty`로 실기 영점 저장)
    empty_sag_baseline_deg: float = 0.0
    empty_load_baseline: float = 0.0
    # Pi 원격 빈 컵 `lift_cup` 기준 각도 (`--pi-calibrate-empty`로 저장, poses.json 동기화 없이 상대 처짐 측정)
    empty_ref_angles_deg: Dict[int, float] = field(default_factory=dict)
    # `check_lid` 도착 후 암캠 StableVoter(n=3) 신선 프레임 확정 대기 (초)
    lid_check_wait_sec: float = 0.65
    # True(거름망 모드, 12/4 회의 #96/#98 기본값): 판자 통과를 생략하고 걸쇠 해제 후 바로 거름망 쏟기로 이동
    skip_board: bool = True


class WeightCompRLS:
    """무게 지수 `w` → 걸쇠 높이 보상각 `Δθ(w) = θ0 + k·w`를 시행착오로 학습하는 2-파라미터 온라인 RLS."""

    def __init__(self, cfg: Optional[AdaptiveHookConfig] = None) -> None:
        self.cfg = replace(cfg) if cfg is not None else AdaptiveHookConfig()
        self.theta = np.zeros(2, dtype=np.float64)  # [θ0 (기본 오프셋), k (무게 비례 기울기)]
        self.P = np.diag([float(self.cfg.init_intercept_cov), float(self.cfg.init_cov)]).astype(np.float64)
        self.n_updates: int = 0
        self.history: List[Dict[str, float]] = []

    def predict(self, weight_index: float) -> float:
        """현재 학습된 법칙으로 무게 `w`에 필요한 걸쇠 높이 보상각(도, ±max_corr_deg 클램프)을 예측한다."""
        w = max(0.0, float(weight_index))
        phi = np.array([1.0, w], dtype=np.float64)
        raw = float(phi @ self.theta)
        lim = float(self.cfg.max_corr_deg)
        return float(np.clip(raw, -lim, lim))

    def update(self, weight_index: float, target_delta_deg: float) -> float:
        """성공한 `(무게 w, 성공 보상각 Δθ)` 쌍 1개를 RLS에 즉시 반영하고 갱신된 예측값을 반환한다."""
        w = max(0.0, float(weight_index))
        lim = float(self.cfg.max_corr_deg)
        y = float(np.clip(target_delta_deg, -lim, lim))
        phi = np.array([1.0, w], dtype=np.float64)

        lam = float(np.clip(self.cfg.forget, 0.5, 1.0))
        p_phi = self.P @ phi
        denom = lam + float(phi @ p_phi)
        gain = p_phi / max(denom, 1e-8)
        err = y - float(phi @ self.theta)
        self.theta = self.theta + gain * err
        self.P = (self.P - np.outer(gain, p_phi)) / lam

        # 공분산 Windup 방지
        tr = float(np.trace(self.P))
        if tr > self.cfg.max_cov_trace:
            self.P *= self.cfg.max_cov_trace / tr

        self.n_updates += 1
        self.history.append({"w": round(w, 4), "delta_deg": round(y, 3), "pred_after": round(self.predict(w), 3)})
        if len(self.history) > 100:
            self.history = self.history[-100:]
        return self.predict(w)

    def reset(self) -> float:
        """학습 보정값을 exact 0.0으로 초기화(스냅백)한다."""
        self.theta.fill(0.0)
        self.P = np.diag([float(self.cfg.init_intercept_cov), float(self.cfg.init_cov)]).astype(np.float64)
        self.n_updates = 0
        self.history.clear()
        return float(np.max(np.abs(self.theta)))

    def save(self, path: Path = DEFAULT_HOOK_RLS_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "dtra_hook_rls_v1",
            "theta": self.theta.tolist(),
            "P": self.P.tolist(),
            "n_updates": int(self.n_updates),
            "empty_sag_baseline_deg": float(self.cfg.empty_sag_baseline_deg),
            "empty_load_baseline": float(self.cfg.empty_load_baseline),
            "empty_ref_angles_deg": {
                str(int(k)): round(float(v), 3) for k, v in (self.cfg.empty_ref_angles_deg or {}).items()
            },
            "history": self.history[-30:],
        }
        tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out)
        return out

    @classmethod
    def load(cls, path: Path = DEFAULT_HOOK_RLS_PATH, cfg: Optional[AdaptiveHookConfig] = None) -> "WeightCompRLS":
        obj = cls(cfg=cfg)
        p = Path(path)
        if not p.exists():
            return obj
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            theta = np.asarray(data.get("theta", [0.0, 0.0]), dtype=np.float64)
            cov = np.asarray(data.get("P", obj.P.tolist()), dtype=np.float64)
            if theta.shape == (2,) and cov.shape == (2, 2) and np.all(np.isfinite(theta)) and np.all(np.isfinite(cov)):
                obj.theta = theta
                obj.P = cov
            obj.n_updates = int(data.get("n_updates", 0))
            obj.cfg.empty_sag_baseline_deg = float(data.get("empty_sag_baseline_deg", obj.cfg.empty_sag_baseline_deg))
            obj.cfg.empty_load_baseline = float(data.get("empty_load_baseline", obj.cfg.empty_load_baseline))
            raw_ref = data.get("empty_ref_angles_deg")
            if isinstance(raw_ref, dict):
                obj.cfg.empty_ref_angles_deg = {
                    int(k): float(v) for k, v in raw_ref.items() if v is not None
                }
            obj.history = list(data.get("history", []))
        except (json.JSONDecodeError, ValueError, TypeError, OSError) as e:
            log.warning("RLS 메모리 파일(%s) 복원 실패 — 기본값(0)으로 시작합니다: %s", p, e)
        return obj


def _decode_signed_load(raw_load: Optional[int]) -> Optional[float]:
    """STS3215 Present_Load(bit10=방향, bit0~9=크기 0~1023 또는 이미 디코딩된 부호 정수)를 크기(0~1000)로 정규화한다."""
    if raw_load is None:
        return None
    v = int(raw_load)
    mag = v & 0x3FF if v >= 0 else abs(v)
    return float(min(mag, 1000))


def _read_loads_fast(bot) -> Dict[int, Optional[float]]:
    """필요한 관절(2, 3, 4)의 Present_Load만 빠르게 읽는다 (driver.get_load 우선, 없으면 bot.status 폴백)."""
    driver = getattr(bot, "driver", None)
    if driver is not None and callable(getattr(driver, "get_load", None)):
        out: Dict[int, Optional[float]] = {}
        for j in LIFT_JOINTS:
            try:
                out[j] = _decode_signed_load(driver.get_load(j))
            except Exception:  # noqa: BLE001
                out[j] = None
        return out
    try:
        st = bot.status() or {}
    except Exception:  # noqa: BLE001
        st = {}
    return {j: _decode_signed_load((st.get(j) or {}).get("load")) for j in LIFT_JOINTS}


def measure_cup_weight(
    arm,
    cfg: Optional[AdaptiveHookConfig] = None,
    target_angles_deg: Optional[Dict[int, float]] = None,
) -> WeightReading:
    """`lift_cup` 정지 상태에서 서보 처짐(목표각 - 실제각)과 모터 부하(Present_Load)를 평균내어 무게 지수를 측정한다."""
    c = cfg or AdaptiveHookConfig()
    is_real = bool(getattr(arm.bot, "real", False))
    if c.settle_measure_sec > 0 and is_real:
        time.sleep(c.settle_measure_sec)

    if target_angles_deg is None:
        target_angles_deg = {}
        try:
            lift_name = arm.cfg["poses"]["lift_cup"]
            saved = arm.bot.poses()
            if lift_name in saved and "angles" in saved[lift_name]:
                target_angles_deg = {
                    int(k): float(v)
                    for k, v in saved[lift_name]["angles"].items()
                    if int(k) in ARM_JOINTS and v is not None
                }
        except Exception:  # noqa: BLE001
            target_angles_deg = {}

    n_samples = max(1, int(c.weight_samples)) if is_real else 1
    sag_acc: Dict[int, List[float]] = {j: [] for j in LIFT_JOINTS}
    load_acc: Dict[int, List[float]] = {j: [] for j in LIFT_JOINTS}

    for s_idx in range(n_samples):
        try:
            actual = arm.bot.angles() or {}
        except Exception:  # noqa: BLE001
            actual = {}
        for j in LIFT_JOINTS:
            act = actual.get(j)
            tgt = target_angles_deg.get(j)
            if act is not None and tgt is not None:
                sag_acc[j].append(float(tgt - act))

        loads = _read_loads_fast(arm.bot)
        for j in LIFT_JOINTS:
            if loads.get(j) is not None:
                load_acc[j].append(float(loads[j]))

        if is_real and s_idx + 1 < n_samples and c.weight_sample_interval_sec > 0:
            time.sleep(c.weight_sample_interval_sec)

    has_sag = any(len(sag_acc[j]) > 0 for j in (2, 3))
    has_load = any(len(load_acc[j]) > 0 for j in (2, 3))
    sensor_ok = bool(has_sag or has_load)

    sag_deg: Dict[int, float] = {
        j: (round(float(np.mean(sag_acc[j])), 3) if sag_acc[j] else 0.0) for j in LIFT_JOINTS
    }
    load_raw: Dict[int, float] = {
        j: (round(float(np.mean(load_acc[j])), 2) if load_acc[j] else 0.0) for j in LIFT_JOINTS
    }

    # 어깨(2) 처짐·부하를 주 지표, 팔꿈치(3)를 보조 지표로 결합 (불연속 임계 분기 없이 연속 결합)
    raw_sag = abs(sag_deg.get(2, 0.0)) + 0.5 * abs(sag_deg.get(3, 0.0))
    raw_load = load_raw.get(2, 0.0) + 0.5 * load_raw.get(3, 0.0)
    eff_sag = max(0.0, raw_sag - c.empty_sag_baseline_deg)
    eff_load = max(0.0, raw_load - c.empty_load_baseline)
    w_sag = eff_sag / max(c.sag_norm_deg, 0.5)
    w_load = eff_load / max(c.load_norm_raw, 10.0)

    if has_sag and has_load:
        w_idx = 0.5 * w_sag + 0.5 * w_load
    elif has_sag:
        w_idx = w_sag
    elif has_load:
        w_idx = w_load
    else:
        w_idx = 0.0
    return WeightReading(
        weight_index=round(float(w_idx), 4),
        sag_deg=sag_deg,
        load_raw=load_raw,
        sensor_ok=sensor_ok,
    )


def _pose_arm_angles_with_offset(
    arm,
    pose_key: str,
    lift_delta_deg: float,
    cfg: AdaptiveHookConfig,
) -> Optional[Dict[int, float]]:
    """티칭 자세(`pose_key`)에서 그리퍼(6번)를 제외한 팔 5관절(`ARM_JOINTS`)만 추출해 높이 보정을 적용한다."""
    name = arm.cfg.get("poses", {}).get(pose_key)
    if not name:
        return None
    saved = arm.bot.poses()
    entry = saved.get(name)
    if not entry or "angles" not in entry:
        return None
    ang = entry["angles"]
    lim = float(cfg.max_corr_deg)
    clamped = float(np.clip(lift_delta_deg, -lim, lim))
    out: Dict[int, float] = {}
    for j in ARM_JOINTS:
        v = ang.get(j, ang.get(str(j)))
        if v is None:
            continue
        ratio = float(cfg.joint_lift_ratios.get(j, 0.0)) if abs(clamped) >= 1e-3 else 0.0
        out[j] = float(v) + clamped * ratio
    return out if len(out) == len(ARM_JOINTS) else None


def _go_pose_with_lift_offset(
    arm,
    pose_key: str,
    lift_delta_deg: float,
    speed: int,
    cfg: AdaptiveHookConfig,
) -> None:
    """티칭 자세(`pose_key`)에 높이 보정각(`lift_delta_deg`)을 안전하게 더해 이동한다 (6번 그리퍼 절대 미건드림)."""
    if abs(lift_delta_deg) < 1e-3:
        arm.go(pose_key, speed=speed)
        return
    angles = _pose_arm_angles_with_offset(arm, pose_key, lift_delta_deg, cfg)
    if angles is None:
        arm.go(pose_key, speed=speed)
        return
    lim = float(cfg.max_corr_deg)
    clamped = float(np.clip(lift_delta_deg, -lim, lim))
    log.info("보정 자세 이동: %s (lift_delta=%+.2f°)", arm.cfg["poses"][pose_key], clamped)
    arm.bot.move_all(angles, speed=speed)
    arm.bot.wait_until_settled(timeout=arm.timeout)


def _straight_to_with_lift_offset(
    arm,
    pose_key: str,
    lift_delta_deg: float,
    speed: int,
    cfg: AdaptiveHookConfig,
) -> None:
    """`board_end` 직선 통과 시에도 `board_start`와 동일한 `lift_delta_deg`를 적용해 수평 경로를 유지한다."""
    if abs(lift_delta_deg) < 1e-3:
        arm._straight_to(pose_key, speed=speed)
        return
    angles = _pose_arm_angles_with_offset(arm, pose_key, lift_delta_deg, cfg)
    if angles is None or not callable(getattr(arm.bot, "positions", None)):
        arm._straight_to(pose_key, speed=speed)
        return
    try:
        ensure_arm_on_path()
        from board_pass import straight_waypoints  # noqa: E402
        from soarm.robot import deg_to_pos, pos_to_deg  # noqa: E402

        end = {sid: deg_to_pos(a) for sid, a in angles.items()}
        step_m = float(arm.cfg.get("board", {}).get("step_mm", 15.0)) / 1000.0
        tol_deg = float(arm.cfg.get("board", {}).get("waypoint_tol_deg", 3.0))
        path = straight_waypoints(arm.bot.positions(), end, step_m=step_m)
        log.info("보정 판자 밑 직선 통과: 경유점 %d개 → %s (lift_delta=%+.2f°)", len(path), pose_key, lift_delta_deg)
        for wp in path[:-1]:
            cmd = {sid: pos_to_deg(p) for sid, p in wp.items() if sid in ARM_JOINTS}
            arm.bot.move_all(cmd, speed=speed)
            arm.bot.wait_until_settled(tolerance_deg=tol_deg, timeout=arm.timeout)
        _go_pose_with_lift_offset(arm, pose_key, lift_delta_deg, speed, cfg)
    except Exception as e:  # noqa: BLE001
        log.warning("보정 직선 경로 생성 실패(%s) — 기본 _straight_to 사용", e)
        arm._straight_to(pose_key, speed=speed)


@dataclass
class HookTrialResult:
    """뚜껑 제거 1에피소드(최대 1 + max_retries회 시도) 결과 요약."""

    succeeded: bool
    attempts: int
    weight_index: float
    initial_pred_deg: float
    final_delta_deg: float
    learned_pred_after_deg: float
    tried_deltas_deg: List[float]


class AdaptiveHookController:
    """`CupArm` 위에서 무게 측정 → 걸쇠 보정 → 실패 감지(암캠/수동) → 시행착오 학습을 총괄한다."""

    def __init__(
        self,
        arm,
        rls: Optional[WeightCompRLS] = None,
        rls_path: Optional[Path] = DEFAULT_HOOK_RLS_PATH,
        cfg: Optional[AdaptiveHookConfig] = None,
    ) -> None:
        self.arm = arm
        if rls is not None:
            self.rls = rls
            self.cfg = cfg if cfg is not None else rls.cfg
        elif rls_path is not None:
            self.rls = WeightCompRLS.load(rls_path, cfg=cfg)
            self.cfg = self.rls.cfg
        else:
            self.cfg = replace(cfg) if cfg is not None else AdaptiveHookConfig()
            self.rls = WeightCompRLS(self.cfg)
        self.rls_path = rls_path
        self._behind_board: bool = False

    def calibrate_empty_cup(self, save_rls: bool = True) -> WeightReading:
        """빈 컵을 `lift_cup`에 든 상태에서 실기 영점(`empty_sag_baseline_deg`, `empty_load_baseline`)을 저장한다."""
        zero_cfg = replace(self.cfg, empty_sag_baseline_deg=0.0, empty_load_baseline=0.0)
        wr = measure_cup_weight(self.arm, zero_cfg)
        if not wr.sensor_ok:
            raise RuntimeError("서보 각도/부하를 읽지 못해 빈 컵 영점을 보정할 수 없습니다.")
        sag_base = abs(wr.sag_deg.get(2, 0.0)) + 0.5 * abs(wr.sag_deg.get(3, 0.0))
        load_base = wr.load_raw.get(2, 0.0) + 0.5 * wr.load_raw.get(3, 0.0)
        self.cfg.empty_sag_baseline_deg = round(float(sag_base), 3)
        self.cfg.empty_load_baseline = round(float(load_base), 2)
        self.rls.cfg.empty_sag_baseline_deg = self.cfg.empty_sag_baseline_deg
        self.rls.cfg.empty_load_baseline = self.cfg.empty_load_baseline
        if save_rls and self.rls_path is not None:
            self.rls.save(self.rls_path)
        log.info(
            "빈 컵 영점 보정 완료: sag_base=%.3f°, load_base=%.1f",
            self.cfg.empty_sag_baseline_deg,
            self.cfg.empty_load_baseline,
        )
        return wr

    def _resolve_pose_vec(self, pose_key: str, lift_delta_deg: float = 0.0) -> Optional[np.ndarray]:
        """`poses.json`의 자세 키를 5관절 각도 벡터(도)로 풀고 필요 시 무게 높이 보정각을 더한다."""
        angles = _pose_arm_angles_with_offset(self.arm, pose_key, lift_delta_deg, self.cfg)
        if angles is None:
            return None
        return np.array([angles[j] for j in ARM_JOINTS], dtype=np.float64)

    def _run_bspline_path(
        self,
        pose_keys: Sequence[str],
        speed: int,
        lift_delta_deg: float = 0.0,
        comp_keys: Sequence[str] = (),
    ) -> bool:
        """DTRA 단조 3차 B-스플라인(`MonotoneJointSpline`, 오버슈트 0)으로 연속 자세를 멈춤 없이 통과한다."""
        if not self.cfg.use_bspline or len(pose_keys) == 0:
            return False
        cur_map = self.arm.bot.angles() or {}
        if any(cur_map.get(j) is None for j in ARM_JOINTS):
            return False
        q_start = np.array([float(cur_map[j]) for j in ARM_JOINTS], dtype=np.float64)
        keyframes: List[np.ndarray] = []
        comp_set = set(comp_keys)
        for pk in pose_keys:
            d = lift_delta_deg if pk in comp_set else 0.0
            vec = self._resolve_pose_vec(pk, lift_delta_deg=d)
            if vec is None:
                return False
            keyframes.append(vec)

        vel_deg_s = max(5.0, float(speed) * TICKS_TO_DEG)
        spline = plan_segment(
            q_start,
            keyframes,
            vel_deg_s=vel_deg_s,
            min_leg_s=float(self.cfg.spline_min_leg_sec),
            slack=float(self.cfg.spline_time_slack),
        )
        n_steps = max(2, int(round(spline.duration / max(float(self.cfg.spline_via_sec), 0.05))))
        ts = np.linspace(spline.duration / n_steps, spline.duration, n_steps)
        is_real = bool(getattr(self.arm.bot, "real", False))
        log.info(
            "DTRA B-스플라인 궤적 실행: %s (구간 %.2fs, 경유점 %d개, lift_delta=%+.2f°)",
            "→".join(pose_keys),
            spline.duration,
            len(ts),
            lift_delta_deg,
        )
        t0 = time.monotonic()
        for tq in ts:
            q_wp = spline(float(tq))
            cmd = {j: float(q_wp[idx]) for idx, j in enumerate(ARM_JOINTS)}
            self.arm.bot.move_all(cmd, speed=speed)
            if is_real:
                rem = (t0 + float(tq)) - time.monotonic()
                if rem > 0.005:
                    time.sleep(rem)
        self.arm.bot.wait_until_settled(timeout=self.arm.timeout)
        return True

    def _safe_bypass_board(self) -> None:
        """판자 뒤(`board_end`/`check_lid`)에서 복귀 시 반드시 `board_bypass`를 경유한다 (충돌 방지)."""
        if not self._behind_board:
            return
        is_real = bool(getattr(self.arm.bot, "real", False))
        has_key = "board_bypass" in self.arm.cfg.get("poses", {})
        if not has_key:
            if is_real:
                raise RuntimeError("판자 충돌 방지: 'board_bypass' 자세가 config에 없어 복귀할 수 없습니다.")
            return
        try:
            self.arm.go("board_bypass", speed=self.arm.speed_carry)
            self._behind_board = False
        except Exception as e:
            if is_real:
                raise RuntimeError(f"판자 충돌 방지: 'board_bypass' 이동 실패({e}) — 직선 복귀를 차단합니다.") from e
            self._behind_board = False

    def _run_hook_and_board(self, lift_delta_deg: float) -> None:
        """빠른 접근(`hook_ready`) 후 DTRA B-스플라인 고리 따기 → 수평 보정 직선 판자 통과를 수행한다."""
        _write_arm_status(True, "adaptive_hook")
        # 접근 구간(lift_cup → hook_ready)은 carry 속도로 빠르게 이동해 전체 사이클 시간을 단축
        self.arm.go("hook_ready", speed=self.arm.speed_carry)

        hook_seq = ("hook_engage", "hook_pull", "hook_clear")
        hook_comp = tuple(p for p in HOOK_COMP_POSES if p in hook_seq)
        if not self._run_bspline_path(
            hook_seq,
            speed=self.arm.speed_hook,
            lift_delta_deg=lift_delta_deg,
            comp_keys=hook_comp,
        ):
            _go_pose_with_lift_offset(self.arm, "hook_engage", lift_delta_deg, self.arm.speed_hook, self.cfg)
            _go_pose_with_lift_offset(self.arm, "hook_pull", lift_delta_deg, self.arm.speed_hook, self.cfg)
            self.arm.go("hook_clear", speed=self.arm.speed_hook)
        time.sleep(self.arm.cfg["wait"]["lid_drop_sec"])

        if not self.cfg.skip_board:
            _go_pose_with_lift_offset(self.arm, "board_start", lift_delta_deg, self.arm.speed_carry, self.cfg)
            _straight_to_with_lift_offset(self.arm, "board_end", lift_delta_deg, self.arm.speed_board, self.cfg)
            self._behind_board = True
            time.sleep(self.arm.cfg["wait"]["board_drop_sec"])

    def _check_lid_removed(
        self,
        lid_checker: Callable[[int, float], bool],
        attempt_idx: int,
        applied_delta_deg: float,
    ) -> bool:
        """`check_lid` 자세 정지 후 신선한 암캠/수동 확인으로 뚜껑 제거 여부를 판정한다."""
        if "check_lid" in self.arm.cfg.get("poses", {}):
            try:
                self.arm.go("check_lid", speed=self.arm.speed_carry)
            except Exception:  # noqa: BLE001 — check_lid 미티칭 시 board_end에서 그대로 확인
                pass
        _write_arm_status(False, "check_lid")
        if self.cfg.lid_check_wait_sec > 0 and getattr(self.arm.bot, "real", False):
            time.sleep(self.cfg.lid_check_wait_sec)
        return bool(lid_checker(attempt_idx, applied_delta_deg))

    def adaptive_remove_lid(
        self,
        weight_reading: WeightReading,
        lid_checker: Callable[[int, float], bool],
        *,
        save_rls: bool = True,
    ) -> HookTrialResult:
        """무게 보정으로 뚜껑 제거를 시도하고, 실패 시 `board_bypass` 우회 후 시행착오 탐색으로 학습한다."""
        w = weight_reading.weight_index
        init_pred = self.rls.predict(w)
        lim = float(self.cfg.max_corr_deg)

        # 시도할 보정각 후보 리스트: [현재 RLS 예측값] + [예측값 + 탐색 스텝들]
        candidates: List[float] = [round(init_pred, 3)]
        for step in self.cfg.retry_step_offsets_deg[: self.cfg.max_retries]:
            cand = round(float(np.clip(init_pred + step, -lim, lim)), 3)
            if all(abs(cand - prev) > 0.25 for prev in candidates):
                candidates.append(cand)

        tried: List[float] = []
        for idx, delta in enumerate(candidates):
            if idx > 0:
                _write_arm_status(True, "board_bypass")
                self._safe_bypass_board()
            tried.append(delta)
            self._run_hook_and_board(delta)
            if self._check_lid_removed(lid_checker, idx, delta):
                if weight_reading.sensor_ok:
                    learned_after = self.rls.update(w, delta)
                    if save_rls and self.rls_path is not None:
                        self.rls.save(self.rls_path)
                else:
                    learned_after = self.rls.predict(w)
                    log.warning("무게 센서 읽기 실패 상태여서 RLS 학습 반영을 건너뜁니다.")
                log.info(
                    "뚜껑 제거 성공 (시도 %d회, w=%.3f, Δθ=%+.2f° → 다음 예측 %+.2f°)",
                    idx + 1,
                    w,
                    delta,
                    learned_after,
                )
                return HookTrialResult(
                    succeeded=True,
                    attempts=idx + 1,
                    weight_index=w,
                    initial_pred_deg=round(init_pred, 3),
                    final_delta_deg=delta,
                    learned_pred_after_deg=round(learned_after, 3),
                    tried_deltas_deg=tried,
                )
            log.warning("뚜껑 제거 실패 (시도 %d회, w=%.3f, Δθ=%+.2f°) → 보정각 변경 재시도", idx + 1, w, delta)

        return HookTrialResult(
            succeeded=False,
            attempts=len(tried),
            weight_index=w,
            initial_pred_deg=round(init_pred, 3),
            final_delta_deg=tried[-1],
            learned_pred_after_deg=round(self.rls.predict(w), 3),
            tried_deltas_deg=tried,
        )

    def process_cup_adaptive(
        self,
        lid_checker: Callable[[int, float], bool],
        *,
        has_lid: bool = True,
        weight_override: Optional[WeightReading] = None,
    ) -> Optional[HookTrialResult]:
        """잡기 → 무게 측정 → (뚜껑 있으면 적응형 제거 + 자가학습) → 붓기 → 버리기 → 대기 전체 실행."""
        self._behind_board = False
        _write_arm_status(True, "pick_cup")
        self.arm.pick_cup()
        wr = weight_override if weight_override is not None else measure_cup_weight(self.arm, self.cfg)
        log.info(
            "컵 무게 측정 완료: w=%.3f, ok=%s, sag=%s, load=%s",
            wr.weight_index,
            wr.sensor_ok,
            wr.sag_deg,
            wr.load_raw,
        )

        trial: Optional[HookTrialResult] = None
        try:
            if has_lid:
                trial = self.adaptive_remove_lid(wr, lid_checker)
                if not trial.succeeded:
                    log.error(
                        "최대 재시도(%d회) 후에도 뚜껑이 남음 — board_bypass 경유 후 안전 대기 복귀",
                        trial.attempts,
                    )
                    self._safe_bypass_board()
                    self.arm.home()
                    return trial
            else:
                if not self.cfg.skip_board:
                    self.arm.pass_board()
                    self._behind_board = True

            _write_arm_status(True, "pour_drop")
            if not self._run_bspline_path(("pour_ready", "pour_tilt"), speed=self.arm.speed_carry):
                self.arm.pour()
                self.arm.drop_cup()
                self._behind_board = False
                self.arm.home()
                return trial
            time.sleep(self.arm.cfg["wait"]["pour_sec"])
            if not self._run_bspline_path(("pour_ready", "paper_bin"), speed=self.arm.speed_normal):
                self.arm.go("pour_ready")
                self.arm.go("paper_bin")
            self.arm.grip("release")
            self._behind_board = False
            self.arm.home()
            return trial
        finally:
            _write_arm_status(False, "idle")


def make_arm_cam_lid_checker(
    arm_client,
    timeout_sec: float = 2.5,
    max_age_sec: float = 0.6,
) -> Callable[[int, float], bool]:
    """암캠(`:8766` `VisionClient`)으로 뚜껑 제거 여부를 자동 판정하는 체커 (`has_lid == False`면 성공)."""

    def _check(_attempt: int, _delta: float) -> bool:
        t_end = time.time() + max(0.3, float(timeout_sec))
        while time.time() < t_end:
            try:
                r = arm_client.get_cup()
                age = r.get("age_sec")
                is_fresh = (age is None) or (float(age) <= float(max_age_sec))
                if is_fresh and r.get("stable") and r.get("is_cup") and r.get("has_lid") is not None:
                    return not bool(r["has_lid"])
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.1)
        # 확정 실패 시 보수적으로 실패 처리(안전)
        return False

    return _check


def make_manual_lid_checker() -> Callable[[int, float], bool]:
    """암캠 미등록 상태에서도 실기 팥 무게 시행착오 학습을 바로 테스트할 수 있는 수동(y/n) 체커."""

    def _check(attempt: int, delta: float) -> bool:
        ans = input(f"[시도 {attempt + 1} | 보정 {delta:+.2f}°] 뚜껑이 깔끔하게 떨어졌나요? (y/n): ").strip().lower()
        return ans in ("y", "yes", "1", "o")

    return _check


def run_conveyor_loop(
    ctrl: AdaptiveHookController,
    cam1_client,
    lid_checker: Callable[[int, float], bool],
    *,
    pi_client=None,
    max_cycles: int = 0,
    poll_sec: float = 0.15,
) -> int:
    """`cam1(:8765)` → (선택) `PiClient` 벨트 제어 → `AdaptiveHookController` 연속 통합 루프 (`main/` 무수정)."""
    def _belt(on: bool) -> None:
        if pi_client is not None:
            if on:
                pi_client.belt_on()
            else:
                pi_client.belt_off()
        else:
            log.info("[벨트 시뮬] %s", "ON (출발)" if on else "OFF (정지)")

    last_seq = 0
    done = 0
    _belt(True)
    log.info("컨베이어 통합 루프 시작 (cam1 감시 중, Ctrl+C 종료)")
    try:
        while max_cycles <= 0 or done < max_cycles:
            try:
                snap = cam1_client.poll_cup()
            except Exception as e:  # noqa: BLE001
                log.warning("cam1 조회 대기 중: %s", e)
                time.sleep(max(0.2, poll_sec))
                continue
            if snap["is_cup"] and snap["seq"] != last_seq:
                last_seq = int(snap["seq"])
                lid = True if snap["has_lid"] is None else bool(snap["has_lid"])
                log.info("새 컵 감지 (seq=%d, has_lid=%s) → 벨트 정지 후 처리 시작", last_seq, lid)
                _belt(False)
                ctrl.process_cup_adaptive(lid_checker, has_lid=lid)
                done += 1
                if max_cycles <= 0 or done < max_cycles:
                    _belt(True)
            else:
                time.sleep(max(0.02, poll_sec))
    finally:
        try:
            _belt(False)
        except Exception:  # noqa: BLE001
            pass
    return done


def compute_joint_lift_deltas(
    delta_deg: float,
    cfg: Optional[AdaptiveHookConfig] = None,
) -> Dict[int, float]:
    """스칼라 걸쇠 높이 보정각 `Δθ`를 SO-101 컵 수평 유지 관절 보정 `{2, 3, 4}`(그리퍼 6번 제외)로 분배한다."""
    c = cfg or AdaptiveHookConfig()
    lim = float(c.max_corr_deg)
    clamped = float(np.clip(float(delta_deg), -lim, lim))
    return {
        int(j): round(clamped * float(ratio), 3)
        for j, ratio in c.joint_lift_ratios.items()
        if int(j) in ARM_JOINTS
    }


def detect_pose_from_arm_log(log_lines: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    """Pi `arm_ui.py` 로그(`자세 이동: <name>`)에서 가장 최근 이동 자세 이름과 원문 줄을 추출한다."""
    for line in reversed(log_lines or ()):
        text = str(line)
        m = _POSE_LOG_RE.search(text)
        if m:
            return m.group(1), text
    return None, None


def parse_arm_ui_state(state: Mapping[str, Any]) -> Dict[str, Any]:
    """Pi 팔 시험 패널(`arm/arm_ui.py :8001`, `GET /api/state`) 응답에서 관절 각도·부하·온도를 파싱한다."""
    joints = state.get("joints") or []
    angles_deg: Dict[int, float] = {}
    loads_raw: Dict[int, float] = {}
    temps_c: Dict[int, float] = {}
    torques: Dict[int, bool] = {}

    for item in joints:
        if not isinstance(item, Mapping):
            continue
        raw_id = item.get("id")
        if raw_id is None:
            continue
        sid = int(raw_id)
        if item.get("deg") is not None:
            try:
                angles_deg[sid] = float(item["deg"])
            except (TypeError, ValueError):
                pass
        if item.get("load") is not None:
            try:
                decoded = _decode_signed_load(int(item["load"]))
                if decoded is not None:
                    loads_raw[sid] = decoded
            except (TypeError, ValueError):
                pass
        if item.get("temp") is not None:
            try:
                temps_c[sid] = float(item["temp"])
            except (TypeError, ValueError):
                pass
        if item.get("torque") is not None:
            torques[sid] = bool(item["torque"])

    pose, pose_log = detect_pose_from_arm_log(state.get("log") or ())
    connected = bool(state.get("connected", False))
    ok = bool(state.get("ok", False)) and connected
    return {
        "ok": ok,
        "connected": connected,
        "real": bool(state.get("real", False)),
        "busy": state.get("busy"),
        "pose": pose,
        "pose_log": pose_log,
        "angles_deg": angles_deg,
        "loads_raw": loads_raw,
        "temps_c": temps_c,
        "torques": torques,
    }


def estimate_weight_from_arm_state(
    state_or_samples: Any,
    cfg: Optional[AdaptiveHookConfig] = None,
    target_angles_deg: Optional[Mapping[int, float]] = None,
) -> WeightReading:
    """Pi `GET /api/state` 1개 또는 다중 샘플로부터 컵 무게 지수 `w`·처짐·모터 부하를 산출한다 (`arm/` 무수정)."""
    c = cfg or AdaptiveHookConfig()
    if isinstance(state_or_samples, Mapping):
        samples = [state_or_samples]
    else:
        samples = [s for s in (state_or_samples or ()) if isinstance(s, Mapping)]

    # 기준 각도: 호출자가 명시한 목표각 우선, 없으면 `--pi-calibrate-empty`가 저장한 빈 컵 기준각 사용
    explicit_ref = {int(k): float(v) for k, v in (target_angles_deg or {}).items() if v is not None}
    using_empty_ref = False
    if explicit_ref:
        ref_angles = explicit_ref
    elif c.empty_ref_angles_deg:
        ref_angles = {int(k): float(v) for k, v in c.empty_ref_angles_deg.items() if v is not None}
        using_empty_ref = True
    else:
        ref_angles = {}

    sag_acc: Dict[int, List[float]] = {j: [] for j in LIFT_JOINTS}
    load_acc: Dict[int, List[float]] = {j: [] for j in LIFT_JOINTS}

    for st in samples:
        parsed = parse_arm_ui_state(st)
        if not parsed["ok"]:
            continue
        angs = parsed["angles_deg"]
        lds = parsed["loads_raw"]
        for j in LIFT_JOINTS:
            if j in angs and j in ref_angles:
                sag_acc[j].append(float(ref_angles[j] - angs[j]))
            if j in lds:
                load_acc[j].append(float(lds[j]))

    has_sag = any(len(sag_acc[j]) > 0 for j in (2, 3))
    has_load = any(len(load_acc[j]) > 0 for j in (2, 3))
    sensor_ok = bool(has_sag or has_load)

    sag_deg: Dict[int, float] = {
        j: (round(float(np.mean(sag_acc[j])), 3) if sag_acc[j] else 0.0) for j in LIFT_JOINTS
    }
    load_raw: Dict[int, float] = {
        j: (round(float(np.mean(load_acc[j])), 2) if load_acc[j] else 0.0) for j in LIFT_JOINTS
    }

    raw_sag = abs(sag_deg.get(2, 0.0)) + 0.5 * abs(sag_deg.get(3, 0.0))
    raw_load = load_raw.get(2, 0.0) + 0.5 * load_raw.get(3, 0.0)
    sag_base = 0.0 if using_empty_ref else float(c.empty_sag_baseline_deg)
    eff_sag = max(0.0, raw_sag - sag_base)
    eff_load = max(0.0, raw_load - float(c.empty_load_baseline))
    w_sag = eff_sag / max(float(c.sag_norm_deg), 0.5)
    w_load = eff_load / max(float(c.load_norm_raw), 10.0)

    if has_sag and has_load:
        w_idx = 0.5 * w_sag + 0.5 * w_load
    elif has_sag:
        w_idx = w_sag
    elif has_load:
        w_idx = w_load
    else:
        w_idx = 0.0

    return WeightReading(
        weight_index=round(float(w_idx), 4),
        sag_deg=sag_deg,
        load_raw=load_raw,
        sensor_ok=sensor_ok,
    )


def measure_cup_weight_from_pi(
    pi_arm_client,
    cfg: Optional[AdaptiveHookConfig] = None,
    target_angles_deg: Optional[Mapping[int, float]] = None,
    *,
    samples: Optional[int] = None,
    interval_sec: Optional[float] = None,
) -> Tuple[WeightReading, Dict[str, Any]]:
    """Pi 팔 시험 패널(`:8001`)에서 `GET /api/state`를 다중 샘플링해 무게 지수를 측정한다 (읽기 전용)."""
    c = cfg or AdaptiveHookConfig()
    n_samples = max(1, int(c.weight_samples if samples is None else samples))
    dt = float(c.weight_sample_interval_sec if interval_sec is None else interval_sec)
    raw_states: List[Dict[str, Any]] = []
    last_parsed: Dict[str, Any] = {
        "ok": False,
        "connected": False,
        "real": False,
        "busy": None,
        "pose": None,
        "pose_log": None,
        "angles_deg": {},
        "loads_raw": {},
        "temps_c": {},
        "torques": {},
    }
    for idx in range(n_samples):
        st = pi_arm_client.state() or {}
        if isinstance(st, Mapping):
            raw_states.append(dict(st))
            last_parsed = parse_arm_ui_state(st)
        if idx + 1 < n_samples and dt > 0:
            time.sleep(dt)
    wr = estimate_weight_from_arm_state(raw_states, cfg=c, target_angles_deg=target_angles_deg)
    return wr, last_parsed


class PiWeightMonitor:
    """Pi `arm_ui.py (:8001)` 읽기 전용 원격 무게 추정·RLS 권장 보정·논문용 JSONL 로거.

    팔 시리얼 포트를 열지 않고 `GET /api/state`만 조회하므로, 사용자 콘솔(`main/console :8080`)과
    Pi 팔 시험 패널(`:8001`)이 실물 운전 중일 때도 간섭 0으로 동시 실행할 수 있다.
    """

    def __init__(
        self,
        pi_arm_client,
        *,
        rls: Optional[WeightCompRLS] = None,
        rls_path: Optional[Path] = DEFAULT_HOOK_RLS_PATH,
        cfg: Optional[AdaptiveHookConfig] = None,
        target_angles_deg: Optional[Mapping[int, float]] = None,
        log_path: Optional[Path] = DEFAULT_WEIGHT_LOG_PATH,
        label: str = "",
        settle_tol_deg: float = 0.4,
    ) -> None:
        self.pi_arm = pi_arm_client
        if rls is not None:
            self.rls = rls
            self.cfg = cfg if cfg is not None else rls.cfg
        elif rls_path is not None:
            self.rls = WeightCompRLS.load(rls_path, cfg=cfg)
            self.cfg = self.rls.cfg
        else:
            self.cfg = replace(cfg) if cfg is not None else AdaptiveHookConfig()
            self.rls = WeightCompRLS(self.cfg)
        self.rls_path = rls_path
        self.target_angles_deg = (
            {int(k): float(v) for k, v in target_angles_deg.items() if v is not None}
            if target_angles_deg
            else None
        )
        self.log_path = Path(log_path) if log_path is not None else None
        self.label = str(label or "")
        self.settle_tol_deg = float(max(0.05, settle_tol_deg))
        self._last_pose_log: Optional[str] = None
        self._prev_angles: Optional[Dict[int, float]] = None
        self._sample_count: int = 0
        self._lift_events: int = 0

    def _append_log(self, rec: Mapping[str, Any]) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    def calibrate_empty(self, save_rls: bool = True, samples: Optional[int] = None) -> WeightReading:
        """Pi 팔이 빈 컵을 `lift_cup`에 들고 있을 때 원격 영점(기준 각도 + 부하)을 저장한다."""
        n_samp = max(1, int(self.cfg.weight_samples if samples is None else samples))
        raw_states: List[Dict[str, Any]] = []
        ang_acc: Dict[int, List[float]] = {j: [] for j in LIFT_JOINTS}
        load_acc: Dict[int, List[float]] = {j: [] for j in LIFT_JOINTS}

        for idx in range(n_samp):
            st = self.pi_arm.state() or {}
            if isinstance(st, Mapping):
                raw_states.append(dict(st))
                parsed = parse_arm_ui_state(st)
                if parsed["ok"]:
                    for j in LIFT_JOINTS:
                        if j in parsed["angles_deg"]:
                            ang_acc[j].append(float(parsed["angles_deg"][j]))
                        if j in parsed["loads_raw"]:
                            load_acc[j].append(float(parsed["loads_raw"][j]))
            if idx + 1 < n_samp and self.cfg.weight_sample_interval_sec > 0:
                time.sleep(self.cfg.weight_sample_interval_sec)

        has_ang = any(len(ang_acc[j]) > 0 for j in (2, 3))
        has_load = any(len(load_acc[j]) > 0 for j in (2, 3))
        if not (has_ang or has_load):
            raise RuntimeError("Pi /api/state 에서 서보 각도/부하를 읽지 못했습니다 (팔 연결 상태를 확인하세요).")

        ref_angles = {
            j: round(float(np.mean(ang_acc[j])), 3) for j in LIFT_JOINTS if ang_acc[j]
        }
        mean_loads = {
            j: round(float(np.mean(load_acc[j])), 2) for j in LIFT_JOINTS if load_acc[j]
        }
        load_base = mean_loads.get(2, 0.0) + 0.5 * mean_loads.get(3, 0.0)

        self.cfg.empty_ref_angles_deg = ref_angles
        self.cfg.empty_sag_baseline_deg = 0.0
        self.cfg.empty_load_baseline = round(float(load_base), 2)
        self.rls.cfg.empty_ref_angles_deg = dict(ref_angles)
        self.rls.cfg.empty_sag_baseline_deg = 0.0
        self.rls.cfg.empty_load_baseline = self.cfg.empty_load_baseline
        if save_rls and self.rls_path is not None:
            self.rls.save(self.rls_path)

        wr = estimate_weight_from_arm_state(raw_states, cfg=self.cfg, target_angles_deg=self.target_angles_deg)
        log.info(
            "Pi 원격 빈 컵 영점 보정 완료: ref_angles=%s, load_base=%.1f",
            ref_angles,
            self.cfg.empty_load_baseline,
        )
        return wr

    def record_feedback(
        self,
        weight_index: float,
        applied_delta_deg: float,
        succeeded: bool,
        *,
        save_rls: bool = True,
    ) -> Dict[str, Any]:
        """뚜껑 제거 성공/실패 피드백을 RLS에 반영(성공 시에만 학습)하고 다음 예측값을 반환한다."""
        w = max(0.0, float(weight_index))
        d = float(applied_delta_deg)
        before = round(self.rls.predict(w), 3)
        if succeeded:
            after = round(self.rls.update(w, d), 3)
            if save_rls and self.rls_path is not None:
                self.rls.save(self.rls_path)
        else:
            after = before
        rec = {
            "ts": round(time.time(), 3),
            "event": "rls_feedback",
            "label": self.label,
            "succeeded": bool(succeeded),
            "weight_index": round(w, 4),
            "applied_delta_deg": round(d, 3),
            "pred_before_deg": before,
            "pred_after_deg": after,
            "rls_updates": int(self.rls.n_updates),
        }
        self._append_log(rec)
        return rec

    def sample_once(self) -> Dict[str, Any]:
        """Pi `GET /api/state` 1회 조회 → 무게 지수 `w`, RLS 권장 보상각 `Δθ(w)`, 관절별 보정각, 이벤트 반환."""
        st = self.pi_arm.state() or {}
        parsed = parse_arm_ui_state(st if isinstance(st, Mapping) else {})
        wr = estimate_weight_from_arm_state(st, cfg=self.cfg, target_angles_deg=self.target_angles_deg)
        delta_deg = round(self.rls.predict(wr.weight_index), 3) if wr.sensor_ok else 0.0
        joint_deltas = compute_joint_lift_deltas(delta_deg, self.cfg)

        angles = parsed["angles_deg"]
        max_step_deg: Optional[float] = None
        if self._prev_angles is not None and angles:
            diffs = [abs(angles[j] - self._prev_angles[j]) for j in LIFT_JOINTS if j in angles and j in self._prev_angles]
            if diffs:
                max_step_deg = round(float(max(diffs)), 3)
        if angles:
            self._prev_angles = dict(angles)

        settled = bool(max_step_deg is not None and max_step_deg <= self.settle_tol_deg)
        pose = parsed["pose"]
        pose_log = parsed["pose_log"]
        new_pose_entry = bool(pose_log and pose_log != self._last_pose_log)
        if pose_log:
            self._last_pose_log = pose_log

        event = "sample"
        if pose == "lift_cup":
            if new_pose_entry:
                event = "lift_cup_start"
                self._lift_events += 1
            elif settled:
                event = "lift_cup_hold"

        self._sample_count += 1
        rec: Dict[str, Any] = {
            "ts": round(time.time(), 3),
            "seq": self._sample_count,
            "event": event,
            "label": self.label,
            "ok": parsed["ok"],
            "connected": parsed["connected"],
            "busy": parsed["busy"],
            "pose": pose,
            "settled": settled,
            "max_step_deg": max_step_deg,
            "sensor_ok": wr.sensor_ok,
            "weight_index": wr.weight_index,
            "recommended_delta_deg": delta_deg,
            "joint_deltas_deg": {str(k): v for k, v in joint_deltas.items()},
            "sag_deg": {str(k): v for k, v in wr.sag_deg.items()},
            "load_raw": {str(k): v for k, v in wr.load_raw.items()},
            "angles_deg": {str(k): round(v, 3) for k, v in angles.items()},
            "temps_c": {str(k): round(v, 1) for k, v in parsed["temps_c"].items()},
            "rls_updates": int(self.rls.n_updates),
            "rls_theta": [round(float(x), 4) for x in self.rls.theta.tolist()],
        }
        self._append_log(rec)
        return rec

    def run(
        self,
        *,
        poll_sec: float = 0.2,
        duration_sec: float = 0.0,
        max_samples: int = 0,
        on_sample: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> List[Dict[str, Any]]:
        """실시간 모니터링 루프 (Ctrl+C, `duration_sec`, 또는 `max_samples` 도달 시 종료)."""
        records: List[Dict[str, Any]] = []
        t0 = time.monotonic()
        try:
            while True:
                try:
                    rec = self.sample_once()
                    records.append(rec)
                    if on_sample is not None:
                        on_sample(rec)
                except Exception as e:  # noqa: BLE001
                    log.warning("Pi 상태 조회 실패 (재시도 중): %s", e)
                if max_samples > 0 and len(records) >= max_samples:
                    break
                if duration_sec > 0 and (time.monotonic() - t0) >= duration_sec:
                    break
                if poll_sec > 0:
                    time.sleep(poll_sec)
        except KeyboardInterrupt:
            pass
        return records


class _FakePiArmClient:
    """`--pi-fake` 데모용 가상 Pi `:8001` 클라이언트 (빈 컵 → 중간 컵 → 무거운 컵 시나리오)."""

    def __init__(self) -> None:
        self._step = 0
        self._scenario = [
            ("home", False, "00:00:00", -40.0, 35.0, 10.0, 40, 20, 10),
            ("lift_cup", "pick", "00:00:05", -40.0, 35.0, 10.0, 120, 60, 20),
            ("lift_cup", "pick", "00:00:05", -40.1, 35.0, 10.0, 122, 60, 20),
            ("lift_cup", "pick", "00:00:20", -42.0, 35.0, 10.0, 320, 80, 25),
            ("lift_cup", "pick", "00:00:20", -42.0, 35.0, 10.0, 322, 82, 25),
            ("lift_cup", "pick", "00:00:35", -44.0, 35.0, 10.0, 520, 100, 30),
            ("lift_cup", "pick", "00:00:35", -44.1, 35.0, 10.0, 522, 100, 30),
            ("home", False, "00:00:45", -40.0, 35.0, 10.0, 40, 20, 10),
        ]

    def state(self) -> Dict[str, Any]:
        pose, busy, ts_tag, j2, j3, j4, l2, l3, l4 = self._scenario[self._step % len(self._scenario)]
        self._step += 1
        return {
            "real": False,
            "ok": True,
            "connected": True,
            "busy": busy,
            "joints": [
                {"id": 1, "name": "허리", "deg": 0.0, "torque": True, "load": 10, "temp": 33},
                {"id": 2, "name": "어깨", "deg": j2, "torque": True, "load": l2, "temp": 36},
                {"id": 3, "name": "팔꿈치", "deg": j3, "torque": True, "load": l3, "temp": 35},
                {"id": 4, "name": "손목(위아래)", "deg": j4, "torque": True, "load": l4, "temp": 34},
                {"id": 5, "name": "손목(회전)", "deg": 0.0, "torque": True, "load": 0, "temp": 32},
                {"id": 6, "name": "집게", "deg": 19.0, "torque": True, "load": 150, "temp": 34},
            ],
            "log": [f"{ts_tag} 자세 이동: {pose}"],
        }


def _format_pi_monitor_line(rec: Mapping[str, Any]) -> str:
    tag = f"[{rec['event']}]" if rec.get("event") != "sample" else "[live]"
    pose = rec.get("pose") or "-"
    w = float(rec.get("weight_index", 0.0))
    d = float(rec.get("recommended_delta_deg", 0.0))
    ld = rec.get("load_raw") or {}
    sg = rec.get("sag_deg") or {}
    jd = rec.get("joint_deltas_deg") or {}
    return (
        f"{tag:<16} pose={pose:<12} w={w:5.3f} | "
        f"load(J2={ld.get('2', 0):5.1f}, J3={ld.get('3', 0):5.1f}) "
        f"sag(J2={sg.get('2', 0):+5.2f}°) | "
        f"Δθ={d:+5.2f}° (J2={jd.get('2', 0):+5.2f}°, J3={jd.get('3', 0):+5.2f}°, J4={jd.get('4', 0):+5.2f}°)"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="무게 대응 걸쇠 보정 + 실패 시 시행착오 자가학습 제어기")
    ap.add_argument("--port", default="fake", help="로봇팔 포트 (예: COM4, /dev/ttyACM0, fake)")
    ap.add_argument("--slow", action="store_true", help="처음 실기 시험 시 느린 안전 속도(--slow)")
    ap.add_argument("--manual-check", action="store_true", help="암캠 대신 터미널 y/n으로 뚜껑 성공 여부 확인")
    ap.add_argument("--arm-cam", action="store_true", help="암캠(:8766 GET /cup)으로 뚜껑 제거 자동 판정")
    ap.add_argument("--no-board", action="store_true", help="(기본값, 호환용) 거름망 모드: 판자 통과 생략")
    ap.add_argument("--with-board", action="store_true", help="구형 고정 판자 통과(board_start→board_end) 모드 사용")
    ap.add_argument("--loop", action="store_true", help="cam1(:8765) 감시 + (선택 Pi 벨트) 연속 통합 루프 실행")
    ap.add_argument("--pi-host", default="", help="Pi 호스트 IP (기본: interfaces.pi_http.PI_HOST / --loop 시 비우면 벨트 시뮬)")
    ap.add_argument("--pi-port", type=int, default=8000, help="Pi 팀 패널 포트 (기본 8000)")
    ap.add_argument("--pi-arm-port", type=int, default=8001, help="Pi 팔 시험 패널(arm_ui.py) 포트 (기본 8001)")
    ap.add_argument("--pi-monitor", action="store_true", help="Pi :8001 읽기 전용 원격 무게 모니터링 + JSONL 로그 저장")
    ap.add_argument("--pi-calibrate-empty", action="store_true", help="Pi :8001 빈 컵 영점(기준 각도·부하) 원격 보정 저장")
    ap.add_argument("--pi-fake", action="store_true", help="Pi 없이 가상 시나리오로 --pi-monitor 데모 실행")
    ap.add_argument("--log-jsonl", default=str(DEFAULT_WEIGHT_LOG_PATH), help="--pi-monitor JSONL 로그 파일 경로")
    ap.add_argument("--no-log", action="store_true", help="--pi-monitor JSONL 로그 파일 기록 비활성화")
    ap.add_argument("--label", default="", help="--pi-monitor 실험 조건 태그 (예: empty_0g, beans_150g)")
    ap.add_argument("--poll-sec", type=float, default=0.2, help="--pi-monitor 조회 주기(초, 기본 0.2)")
    ap.add_argument("--duration", type=float, default=0.0, help="--pi-monitor 실행 시간(초, 0=Ctrl+C까지)")
    ap.add_argument("--max-samples", type=int, default=0, help="--pi-monitor 최대 샘플 수 (0=제한 없음)")
    ap.add_argument("--max-cycles", type=int, default=0, help="--loop 최대 처리 컵 수 (0=Ctrl+C까지 계속)")
    ap.add_argument("--calibrate-empty", action="store_true", help="빈 컵을 든 상태에서 무게·처짐 영점을 측정해 저장")
    ap.add_argument("--rls-path", default=str(DEFAULT_HOOK_RLS_PATH))
    ap.add_argument("--reset-rls", action="store_true", help="학습된 무게 보정 RLS 초기화(스냅백)")
    args = ap.parse_args(argv)

    def _handle_sigterm(_signum, _frame):
        raise KeyboardInterrupt("SIGTERM received")

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except (ValueError, AttributeError):
        pass

    rls_path = Path(args.rls_path)
    if args.reset_rls and rls_path.exists():
        rls_path.unlink()
        print("RLS 무게 보정 기억 초기화(스냅백) 완료.")

    cfg = AdaptiveHookConfig(skip_board=(not bool(args.with_board)))

    # ── Pi :8001 원격 무게 모니터링 / 영점 보정 (시리얼 포트 무점유, 콘솔·arm_ui와 동시 실행 안전) ──
    if args.pi_monitor or args.pi_calibrate_empty:
        if args.pi_fake:
            pi_arm = _FakePiArmClient()
            endpoint = "fake://pi-arm"
        else:
            from interfaces.pi_http import ARM_TEST_PORT, PI_HOST, ArmTestClient

            host = args.pi_host.strip() or PI_HOST
            port = int(args.pi_arm_port or ARM_TEST_PORT)
            pi_arm = ArmTestClient(host=host, port=port)
            endpoint = pi_arm.base

        log_path = None if args.no_log else Path(args.log_jsonl)
        mon = PiWeightMonitor(
            pi_arm,
            rls_path=rls_path,
            cfg=cfg,
            log_path=log_path,
            label=args.label,
        )
        if args.pi_calibrate_empty:
            wr = mon.calibrate_empty(save_rls=True)
            print(
                f"Pi 원격 빈 컵 영점 보정 완료 ({endpoint}): "
                f"ref_angles={mon.cfg.empty_ref_angles_deg}, load_base={mon.cfg.empty_load_baseline:.1f}, "
                f"reading={wr}"
            )
            if not args.pi_monitor:
                return 0

        print(
            f"Pi 원격 무게 모니터 시작 ({endpoint} | label='{args.label or '-'}' | "
            f"poll={args.poll_sec:.2f}s | log={log_path or 'OFF'} | Ctrl+C 종료)"
        )
        max_s = int(args.max_samples)
        if args.pi_fake and max_s <= 0 and args.duration <= 0:
            max_s = 8
        recs = mon.run(
            poll_sec=float(args.poll_sec),
            duration_sec=float(args.duration),
            max_samples=max_s,
            on_sample=lambda r: print(_format_pi_monitor_line(r), flush=True),
        )
        valid_w = [float(r["weight_index"]) for r in recs if r.get("sensor_ok")]
        lift_w = [
            float(r["weight_index"])
            for r in recs
            if r.get("sensor_ok") and r.get("pose") == "lift_cup"
        ]
        print(
            f"모니터 종료: 총 {len(recs)}샘플 "
            f"(유효 {len(valid_w)}, lift_cup {len(lift_w)}회) | "
            f"w_max={max(valid_w) if valid_w else 0.0:.3f} | "
            f"lift_mean={float(np.mean(lift_w)) if lift_w else 0.0:.3f} | "
            f"log={log_path or 'OFF'}"
        )
        return 0

    ensure_arm_on_path()
    from cup_arm import CupArm  # noqa: E402

    with CupArm.from_config(port=args.port, slow=args.slow) as arm:
        ctrl = AdaptiveHookController(arm, rls_path=rls_path, cfg=cfg)
        if args.calibrate_empty:
            arm.pick_cup()
            wr = ctrl.calibrate_empty_cup(save_rls=True)
            arm.home()
            print(f"빈 컵 영점 보정 완료: {wr}")
            return 0

        if args.arm_cam:
            from vision.vision_client import VisionClient

            cli = VisionClient.from_config("arm_cam")
            checker = make_arm_cam_lid_checker(cli)
        elif args.manual_check:
            checker = make_manual_lid_checker()
        elif args.port == "fake" and not args.loop:
            # 가상 팔 데모: 무거운 컵(w=0.8, 정답 보정 +3.5°)을 2회 실행해 1회차 시행착오 → 2회차 1트 성공 시연
            true_needed = 3.5

            def _sim_checker(_att: int, d: float) -> bool:
                return abs(d - true_needed) <= 0.8

            for ep in range(1, 3):
                wr = WeightReading(weight_index=0.8, sag_deg={2: 3.2, 3: 0.0, 4: 0.0}, load_raw={2: 320.0, 3: 0.0, 4: 0.0})
                res = ctrl.process_cup_adaptive(_sim_checker, has_lid=True, weight_override=wr)
                print(f"[가상 팔 에피소드 {ep}] {res}")
            return 0
        else:
            checker = make_manual_lid_checker()

        if args.loop:
            from vision.vision_client import VisionClient

            cam1 = VisionClient.from_config("cam1")
            pi = None
            if args.pi_host:
                from interfaces.pi_http import PiClient

                pi = PiClient(host=args.pi_host, port=args.pi_port)
            done = run_conveyor_loop(ctrl, cam1, checker, pi_client=pi, max_cycles=args.max_cycles)
            print(f"통합 루프 종료 (총 처리 {done}컵)")
            return 0

        res = ctrl.process_cup_adaptive(checker, has_lid=True)
        print("최종 결과:", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
