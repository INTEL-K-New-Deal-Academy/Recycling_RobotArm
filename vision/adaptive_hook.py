"""무게 변화 대응 걸쇠 보정 + 실패 시 시행착오 자가학습 제어기 (`vision/adaptive_hook.py`).

담당: D (승준, @5Color) × A (제어 협업). `arm/` 폴더는 1줄도 수정하지 않고 import만 한다.

핵심 동작 원리 (빈 컵 티칭 기준 `poses.json` → 팥·음료 등 무게가 달라져도 자동 적응)
  1. `lift_cup` 도달 직후 어깨(2)·팔꿈치(3)·손목피치(4)의 **서보 처짐(`목표각 - 실제각`)**과
     **모터 부하(`Present_Load`, 레지스터 60)**를 읽어 **무게 지수 `w`**를 0.2초 만에 측정한다.
  2. 온라인 최소자승법(`WeightCompRLS`, `robot_state/memory/hook_rls.json`)으로 무게 `w`에 필요한
     걸쇠·판자 높이 보상각 `Δθ(w) = θ0 + k·w` (안전 상한 `±6°`)를 미리 계산해 적용한다.
  3. `remove_lid → pass_board` 직후 `check_lid` 자세에서 **암캠(`:8766` `GET /cup`의 `has_lid`)**
     또는 `--manual-check`로 뚜껑 제거 성공 여부를 판정한다:
       - 성공(`has_lid == False`): 이번 `(w, Δθ)`를 RLS 메모리에 강화 저장 → 바로 `pour → drop → home`.
       - 실패(`has_lid == True`): `board_bypass`로 판자를 피해 복귀 후 탐색 스케줄(`+2°, -2°, +4°`)로
         최대 3회 시행착오 재시도 → 성공한 `(w, Δθ)`를 RLS에 즉시 학습해 다음부터 첫 시도 성공!

실행 예시:
  python -m vision.adaptive_hook --port fake                     # 가상 팔로 무거운 컵 시행착오 학습 검증
  python -m vision.adaptive_hook --port COM4 --slow --manual-check  # 실기(암캠 미등록 시 y/n 확인으로 팥 무게 학습)
  python -m vision.adaptive_hook --port COM4 --arm-cam           # 실기 + 암캠(:8766) 완전 자동 폐루프
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from vision.dtra_skills import ARM_JOINTS, TICKS_TO_DEG, ensure_arm_on_path, plan_segment

log = logging.getLogger("vision.adaptive_hook")

DEFAULT_HOOK_RLS_PATH = Path("robot_state/memory/hook_rls.json")
LIFT_JOINTS: Tuple[int, ...] = (2, 3, 4)  # 어깨(2), 팔꿈치(3), 손목피치(4) — 중력 처짐 주요 관절
HOOK_COMP_POSES: Tuple[str, ...] = ("hook_engage", "hook_pull", "board_start", "board_end")


@dataclass
class WeightReading:
    """`lift_cup` 정지 직후 측정한 컵 무게·처짐 지표."""

    weight_index: float  # 0.0(빈 컵 기준) ~ 1.5+(무거운 컵)
    sag_deg: Dict[int, float]  # 관절별 (목표각 - 실제각), 도
    load_raw: Dict[int, float]  # 관절별 Present_Load 크기 (0~1000)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass
class AdaptiveHookConfig:
    max_corr_deg: float = 6.0  # 티칭 각도 대비 최대 허용 보정각 (±6° 안전 가드)
    forget: float = 0.95  # RLS 망각 계수 λ
    init_cov: float = 4.0  # 초기 공분산 크기 (3~5회 시행착오로 빠르게 수렴)
    max_cov_trace: float = 25.0  # 공분산 폭주(Windup) 방지 상한
    settle_measure_sec: float = 0.05  # `lift_cup` 정지 직후 무게·처짐 측정 안정화 대기 (50 ms 초고속)
    use_bspline: bool = True  # DTRA 단조 3차 B-스플라인(오버슈트 0)으로 연속 자세를 멈춤 없이 부드럽게 통과
    spline_via_sec: float = 0.20  # B-스플라인 경유점 전송 주기 (초)
    spline_min_leg_sec: float = 0.30  # 구간 최소 시간 (초)
    spline_time_slack: float = 1.30  # 구간 여유 배수
    max_retries: int = 3  # 뚜껑 제거 실패 시 시행착오 최대 재시도 횟수
    # 실패 시 시도할 높이 보정 탐색 스텝(도): 무거워서 처지는 경우가 많아 +2° 먼저 탐색
    retry_step_offsets_deg: Tuple[float, ...] = (2.0, -2.0, 4.0)
    # 기본 보정 분배 비율 (어깨 2번 +1.0, 팔꿈치 3번 -0.5, 손목 4번 -0.5 → 컵을 수평 유지하며 위로 들어 올림)
    joint_lift_ratios: Dict[int, float] = field(default_factory=lambda: {2: 1.0, 3: -0.5, 4: -0.5})
    # 무게 지수 산출 정규화 기준 (어깨 처짐 4° 또는 부하 400 = weight_index 1.0)
    sag_norm_deg: float = 4.0
    load_norm_raw: float = 400.0
    # 빈 컵 기준선 (최초 빈 컵 측정 시 자동 보정 가능)
    empty_sag_baseline_deg: float = 0.0
    empty_load_baseline: float = 0.0
    lid_check_wait_sec: float = 0.35


class WeightCompRLS:
    """무게 지수 `w` → 걸쇠 높이 보상각 `Δθ(w) = θ0 + k·w`를 시행착오로 학습하는 2-파라미터 온라인 RLS."""

    def __init__(self, cfg: Optional[AdaptiveHookConfig] = None) -> None:
        self.cfg = cfg or AdaptiveHookConfig()
        self.theta = np.zeros(2, dtype=np.float64)  # [θ0 (기본 오프셋), k (무게 비례 기울기)]
        self.P = np.eye(2, dtype=np.float64) * float(self.cfg.init_cov)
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
        self.P = np.eye(2, dtype=np.float64) * float(self.cfg.init_cov)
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
            "history": self.history[-30:],
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path = DEFAULT_HOOK_RLS_PATH, cfg: Optional[AdaptiveHookConfig] = None) -> "WeightCompRLS":
        obj = cls(cfg=cfg)
        p = Path(path)
        if not p.exists():
            return obj
        data = json.loads(p.read_text(encoding="utf-8"))
        obj.theta = np.asarray(data.get("theta", [0.0, 0.0]), dtype=np.float64)
        obj.P = np.asarray(data.get("P", np.eye(2) * obj.cfg.init_cov), dtype=np.float64)
        obj.n_updates = int(data.get("n_updates", 0))
        obj.cfg.empty_sag_baseline_deg = float(data.get("empty_sag_baseline_deg", obj.cfg.empty_sag_baseline_deg))
        obj.cfg.empty_load_baseline = float(data.get("empty_load_baseline", obj.cfg.empty_load_baseline))
        obj.history = list(data.get("history", []))
        return obj


def _decode_signed_load(raw_load: Optional[int]) -> float:
    """STS3215 Present_Load(bit10=방향, bit0~9=크기 0~1023)를 절댓값 크기(0~1000)로 정규화한다."""
    if raw_load is None:
        return 0.0
    v = int(raw_load)
    mag = v & 0x3FF if v >= 0 else abs(v)
    return float(min(mag, 1000))


def measure_cup_weight(
    arm,
    cfg: Optional[AdaptiveHookConfig] = None,
    target_angles_deg: Optional[Dict[int, float]] = None,
) -> WeightReading:
    """`lift_cup` 정지 상태에서 서보 처짐(목표각 - 실제각)과 모터 부하(Present_Load)로 무게 지수를 측정한다."""
    c = cfg or AdaptiveHookConfig()
    if c.settle_measure_sec > 0 and getattr(arm.bot, "real", False):
        time.sleep(c.settle_measure_sec)

    actual = arm.bot.angles() or {}
    if target_angles_deg is None:
        # `lift_cup` 티칭 자세의 목표 각도를 기준으로 처짐 계산
        target_angles_deg = {}
        try:
            lift_name = arm.cfg["poses"]["lift_cup"]
            saved = arm.bot.poses()
            if lift_name in saved and "angles" in saved[lift_name]:
                target_angles_deg = {int(k): float(v) for k, v in saved[lift_name]["angles"].items()}
        except Exception:  # noqa: BLE001
            target_angles_deg = {}

    sag_deg: Dict[int, float] = {}
    for j in LIFT_JOINTS:
        act = actual.get(j)
        tgt = target_angles_deg.get(j)
        sag_deg[j] = round(float(tgt - act), 3) if (act is not None and tgt is not None) else 0.0

    load_raw: Dict[int, float] = {}
    try:
        st = arm.bot.status() or {}
    except Exception:  # noqa: BLE001
        st = {}
    for j in LIFT_JOINTS:
        entry = st.get(j) or {}
        load_raw[j] = round(_decode_signed_load(entry.get("load")), 2)

    # 어깨(2) 처짐·부하를 주 지표, 팔꿈치(3)를 보조 지표로 결합
    eff_sag = max(0.0, abs(sag_deg.get(2, 0.0)) + 0.5 * abs(sag_deg.get(3, 0.0)) - c.empty_sag_baseline_deg)
    eff_load = max(0.0, load_raw.get(2, 0.0) + 0.5 * load_raw.get(3, 0.0) - c.empty_load_baseline)
    w_sag = eff_sag / max(c.sag_norm_deg, 0.5)
    w_load = eff_load / max(c.load_norm_raw, 10.0)
    # 실물에서 load와 sag가 모두 읽히면 50:50 결합, 한쪽만 읽히면 읽힌 신호 사용
    if eff_load > 1.0 and eff_sag > 0.05:
        w_idx = 0.5 * w_sag + 0.5 * w_load
    else:
        w_idx = max(w_sag, w_load)
    return WeightReading(weight_index=round(float(w_idx), 4), sag_deg=sag_deg, load_raw=load_raw)


def _go_pose_with_lift_offset(
    arm,
    pose_key: str,
    lift_delta_deg: float,
    speed: int,
    cfg: AdaptiveHookConfig,
) -> None:
    """티칭 자세(`pose_key`)에 높이 보정각(`lift_delta_deg`)을 안전하게 더해 이동한다 (`arm/` 파일 무수정)."""
    if abs(lift_delta_deg) < 1e-3:
        arm.go(pose_key, speed=speed)
        return
    name = arm.cfg["poses"][pose_key]
    saved = arm.bot.poses()
    if name not in saved or "angles" not in saved[name]:
        arm.go(pose_key, speed=speed)
        return
    angles = {int(k): float(v) for k, v in saved[name]["angles"].items() if v is not None}
    lim = float(cfg.max_corr_deg)
    clamped = float(np.clip(lift_delta_deg, -lim, lim))
    for j, ratio in cfg.joint_lift_ratios.items():
        if j in angles:
            angles[j] = angles[j] + clamped * float(ratio)
    log.info("보정 자세 이동: %s (lift_delta=%+.2f°)", name, clamped)
    arm.bot.move_all(angles, speed=speed)
    arm.bot.wait_until_settled(timeout=arm.timeout)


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
        self.cfg = cfg or (rls.cfg if rls is not None else AdaptiveHookConfig())
        self.rls = rls if rls is not None else (WeightCompRLS.load(rls_path, cfg=self.cfg) if rls_path else WeightCompRLS(self.cfg))
        self.rls_path = rls_path

    def _resolve_pose_vec(self, pose_key: str, lift_delta_deg: float = 0.0) -> Optional[np.ndarray]:
        """`poses.json`의 자세 키를 5관절 각도 벡터(도)로 풀고 필요 시 무게 높이 보정각을 더한다."""
        name = self.arm.cfg.get("poses", {}).get(pose_key)
        if not name:
            return None
        saved = self.arm.bot.poses()
        entry = saved.get(name)
        if not entry or "angles" not in entry:
            return None
        ang = entry["angles"]
        vals = []
        lim = float(self.cfg.max_corr_deg)
        clamped = float(np.clip(lift_delta_deg, -lim, lim))
        for j in ARM_JOINTS:
            v = ang.get(j, ang.get(str(j)))
            if v is None:
                return None
            ratio = float(self.cfg.joint_lift_ratios.get(j, 0.0)) if abs(clamped) >= 1e-3 else 0.0
            vals.append(float(v) + clamped * ratio)
        return np.array(vals, dtype=np.float64)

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
        prev_t = 0.0
        for tq in ts:
            q_wp = spline(float(tq))
            cmd = {j: float(q_wp[idx]) for idx, j in enumerate(ARM_JOINTS)}
            self.arm.bot.move_all(cmd, speed=speed)
            if is_real:
                time.sleep(max(0.02, float(tq - prev_t)))
            prev_t = float(tq)
        self.arm.bot.wait_until_settled(timeout=self.arm.timeout)
        return True

    def _run_hook_and_board(self, lift_delta_deg: float) -> None:
        """보정각 `lift_delta_deg`를 적용해 DTRA B-스플라인 고리 따기 → 직선 판자 통과를 수행한다."""
        hook_seq = ("hook_ready", "hook_engage", "hook_pull", "hook_clear")
        if not self._run_bspline_path(
            hook_seq,
            speed=self.arm.speed_hook,
            lift_delta_deg=lift_delta_deg,
            comp_keys=("hook_engage", "hook_pull"),
        ):
            self.arm.go("hook_ready", speed=self.arm.speed_carry)
            _go_pose_with_lift_offset(self.arm, "hook_engage", lift_delta_deg, self.arm.speed_hook, self.cfg)
            _go_pose_with_lift_offset(self.arm, "hook_pull", lift_delta_deg, self.arm.speed_hook, self.cfg)
            self.arm.go("hook_clear", speed=self.arm.speed_hook)
        time.sleep(self.arm.cfg["wait"]["lid_drop_sec"])

        _go_pose_with_lift_offset(self.arm, "board_start", lift_delta_deg, self.arm.speed_carry, self.cfg)
        self.arm._straight_to("board_end", speed=self.arm.speed_board)
        time.sleep(self.arm.cfg["wait"]["board_drop_sec"])

    def _check_lid_removed(
        self,
        lid_checker: Callable[[int, float], bool],
        attempt_idx: int,
        applied_delta_deg: float,
    ) -> bool:
        """`check_lid` 자세에서 뚜껑이 실제로 떨어졌는지 확인한다 (True = 제거 성공, False = 아직 붙어 있음)."""
        if "check_lid" in self.arm.cfg.get("poses", {}):
            try:
                self.arm.go("check_lid", speed=self.arm.speed_carry)
            except Exception:  # noqa: BLE001 — check_lid 미티칭 시 board_end에서 그대로 확인
                pass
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
            if idx > 0 and "board_bypass" in self.arm.cfg.get("poses", {}):
                try:
                    self.arm.go("board_bypass", speed=self.arm.speed_carry)
                except Exception:  # noqa: BLE001
                    pass
            tried.append(delta)
            self._run_hook_and_board(delta)
            if self._check_lid_removed(lid_checker, idx, delta):
                learned_after = self.rls.update(w, delta)
                if save_rls and self.rls_path is not None:
                    self.rls.save(self.rls_path)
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
        self.arm.pick_cup()
        wr = weight_override if weight_override is not None else measure_cup_weight(self.arm, self.cfg)
        log.info("컵 무게 측정 완료: w=%.3f, sag=%s, load=%s", wr.weight_index, wr.sag_deg, wr.load_raw)

        trial: Optional[HookTrialResult] = None
        if has_lid:
            trial = self.adaptive_remove_lid(wr, lid_checker)
            if not trial.succeeded:
                log.error("최대 재시도(%d회) 후에도 뚜껑이 남음 — 안전을 위해 붓기 생략 후 대기 복귀", trial.attempts)
                self.arm.home()
                return trial
        else:
            self.arm.pass_board()

        if not self._run_bspline_path(("pour_ready", "pour_tilt"), speed=self.arm.speed_carry):
            self.arm.pour()
            self.arm.drop_cup()
            self.arm.home()
            return trial
        time.sleep(self.arm.cfg["wait"]["pour_sec"])
        if not self._run_bspline_path(("pour_ready", "paper_bin"), speed=self.arm.speed_normal):
            self.arm.go("pour_ready")
            self.arm.go("paper_bin")
        self.arm.grip("release")
        self.arm.home()
        return trial


def make_arm_cam_lid_checker(arm_client, timeout_sec: float = 2.0) -> Callable[[int, float], bool]:
    """암캠(`:8766` `VisionClient`)으로 뚜껑 제거 여부를 자동 판정하는 체커 (`has_lid == False`면 성공)."""

    def _check(_attempt: int, _delta: float) -> bool:
        t_end = time.time() + max(0.3, float(timeout_sec))
        while time.time() < t_end:
            try:
                r = arm_client.get_cup()
                if r.get("stable") and r.get("is_cup") and r.get("has_lid") is not None:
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="무게 대응 걸쇠 보정 + 실패 시 시행착오 자가학습 제어기")
    ap.add_argument("--port", default="fake", help="로봇팔 포트 (예: COM4, /dev/ttyACM0, fake)")
    ap.add_argument("--slow", action="store_true", help="처음 실기 시험 시 느린 안전 속도(--slow)")
    ap.add_argument("--manual-check", action="store_true", help="암캠 대신 터미널 y/n으로 뚜껑 성공 여부 확인")
    ap.add_argument("--arm-cam", action="store_true", help="암캠(:8766 GET /cup)으로 뚜껑 제거 자동 판정")
    ap.add_argument("--rls-path", default=str(DEFAULT_HOOK_RLS_PATH))
    ap.add_argument("--reset-rls", action="store_true", help="학습된 무게 보정 RLS 초기화(스냅백)")
    args = ap.parse_args(argv)

    ensure_arm_on_path()
    from cup_arm import CupArm  # noqa: E402

    rls_path = Path(args.rls_path)
    if args.reset_rls and rls_path.exists():
        rls_path.unlink()
        print("RLS 무게 보정 기억 초기화(스냅백) 완료.")

    with CupArm.from_config(port=args.port, slow=args.slow) as arm:
        ctrl = AdaptiveHookController(arm, rls_path=rls_path)
        if args.port == "fake" and not args.manual_check and not args.arm_cam:
            # 가상 팔 데모: 무거운 컵(w=0.8, 정답 보정 +3.5°)을 2회 실행해 1회차 시행착오 → 2회차 1트 성공 시연
            true_needed = 3.5

            def _sim_checker(_att: int, d: float) -> bool:
                return abs(d - true_needed) <= 0.8

            for ep in range(1, 3):
                wr = WeightReading(weight_index=0.8, sag_deg={2: 3.2, 3: 0.0, 4: 0.0}, load_raw={2: 320.0, 3: 0.0, 4: 0.0})
                res = ctrl.process_cup_adaptive(_sim_checker, has_lid=True, weight_override=wr)
                print(f"[가상 팔 에피소드 {ep}] {res}")
            return 0

        if args.arm_cam:
            from vision.vision_client import VisionClient

            cli = VisionClient.from_config("arm_cam")
            checker = make_arm_cam_lid_checker(cli)
        else:
            checker = make_manual_lid_checker()
        res = ctrl.process_cup_adaptive(checker, has_lid=True)
        print("최종 결과:", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
