"""티칭 자세 → DTRA 스킬 1-shot 등록 → 스플라인 궤적 실행 (학습·역전파 없음, 순수 NumPy).

담당: D (승준, @5Color). 이슈 #33.

한 줄 요약 (팀원용 비유)
    `arm/teach.py` 로 저장한 자세들은 "악보의 음표"입니다. 이 모듈은 음표를 한 번 보고(1-shot) 외워 두었다가,
    음표 사이를 부드러운 곡선(스플라인)으로 이어 연주합니다. 연주할 때마다 "늘 2° 덜 올라가네" 같은 버릇을
    조금씩 기억해 다음 연주에 미리 보정합니다(RLS). 컵 위치가 바뀌면 컵을 집는 음표만 그만큼 옮깁니다(T(3) 이송).

구성
    - `load_taught_poses`     : `arm/data/poses.json` (팔 담당 형식 그대로) → 관절 각도(도)
    - `SkillBank`             : 자세 키프레임을 잠근 기억 슬롯으로 저장/불러오기 (`robot_state/memory/dtra_skills.npz`)
    - `MonotoneJointSpline`   : 키프레임을 반드시 지나고, 관절마다 키프레임 사이에서 넘치지 않는(오버슈트 없음)
                                3차 스플라인. 구간마다 3차 Bézier = 매듭이 겹친 B-spline 이라 DTRA B-spline 궤적과 같은 계열
    - `JointBiasRLS`          : 자세마다 "명령 vs 실제 도착" 차이를 망각 계수 RLS 로 추정 (게이트·상한으로 안전하게)
    - `CupOffsetTransport`    : 컵 위치 차이(m)를 SO-101 기구학 야코비안(DLS)으로 관절 차이로 바꿔 집기 자세만 이동
    - `DTRASkillExecutor`     : 위 조각을 묶어 `arm/cup_arm.CupArm` 위에서 스킬(pick/lid/pour/drop/home)을 실행

`arm/` 코드는 수정하지 않고 import 만 합니다 (CLAUDE.md 2절 폴더 규칙).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import yaml

log = logging.getLogger("dtra_teach")

REPO_ROOT = Path(__file__).resolve().parent.parent
ARM_DIR = REPO_ROOT / "arm"
VISION_CONFIG = Path(__file__).resolve().parent / "config.yaml"
DEFAULT_POSES = ARM_DIR / "data" / "poses.json"
DEFAULT_BANK = Path("robot_state/memory/dtra_skills.npz")
DEFAULT_RLS = Path("robot_state/memory/dtra_rls.json")
FAKE_POSES = Path("robot_state/fake_poses.json")

ARM_JOINTS = (1, 2, 3, 4, 5)          # 그리퍼(6)는 궤적에 넣지 않고 cup_arm.grip() 으로 따로 연다/닫는다
TICKS_TO_DEG = 360.0 / 4096.0         # STS3215: 4096 틱 = 360°


def ensure_arm_on_path() -> None:
    """`arm/` 의 soarm SDK·cup_arm 을 import 할 수 있게 한다 (수정 없이 읽기만)."""
    p = str(ARM_DIR)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_teach_config(path: Path = VISION_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)["dtra_teach"]


# ─────────────────────────────────────────────────────────────────────────────
# 1) 티칭 자세 읽기
# ─────────────────────────────────────────────────────────────────────────────
def load_taught_poses(path: Path = DEFAULT_POSES) -> Dict[str, np.ndarray]:
    """poses.json → {자세 이름: 관절 1~5 각도(도, 0° = 서보 가운데)}.

    - 팔 담당 형식(`positions` = 가동범위 안 0~1 비율, `format: normalized`)을 soarm SDK 와 같은 식으로 푼다.
    - 연습용 가짜 자세 파일(`angles` = 도)도 읽는다.
    """
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, np.ndarray] = {}
    need_sdk = any("positions" in e for e in data.values())
    if need_sdk:
        ensure_arm_on_path()
        from soarm.driver_sdk import JOINT_LIMITS, position_from_fraction  # noqa: E402
        from soarm.robot import pos_to_deg  # noqa: E402
    for name, entry in data.items():
        if "angles" in entry:
            ang = {int(k): float(v) for k, v in entry["angles"].items() if v is not None}
        else:
            normalized = entry.get("format") == "normalized"
            ang = {}
            for k, v in (entry.get("positions") or {}).items():
                sid = int(k)
                if v is None or sid not in JOINT_LIMITS:
                    continue
                raw = position_from_fraction(v, JOINT_LIMITS[sid]) if normalized else int(v)
                ang[sid] = float(pos_to_deg(raw))
        if all(j in ang for j in ARM_JOINTS):
            out[name] = np.array([ang[j] for j in ARM_JOINTS], dtype=np.float64)
    return out


def poses_digest(poses: Dict[str, np.ndarray]) -> str:
    """자세가 다시 저장되었는지 알아보는 지문 (등록 후 teach.py 로 자세를 바꾸면 달라진다)."""
    h = hashlib.sha256()
    for name in sorted(poses):
        h.update(name.encode())
        h.update(np.round(poses[name], 3).tobytes())
    return h.hexdigest()[:16]


def required_pose_names(teach_cfg: dict, arm_cfg: dict) -> List[str]:
    """스킬 스크립트가 쓰는 자세 이름 (arm/config.yaml poses 의 값), 등장 순서대로."""
    names: List[str] = []
    for steps in teach_cfg["skills"].values():
        for st in steps:
            for key in st.get("move", []):
                n = arm_cfg["poses"][key]
                if n not in names:
                    names.append(n)
    return names


def make_fake_poses(path: Path = FAKE_POSES) -> Path:
    """가상 팔 연습용 자세 파일. 실물 값이 아니며 arm/data/poses.json 은 건드리지 않는다."""
    base = np.array([0.0, -60.0, 60.0, 30.0, 0.0])
    deltas = {
        "home": [0, -40, 30, 40, 0], "approach_cup": [-25, 5, -10, 15, 0], "grip_cup": [-25, 15, -15, 10, 0],
        "lift_cup": [-25, 0, 0, 5, 0], "hook_ready": [20, 5, -5, 0, 0], "hook_engage": [20, 10, -8, 2, 0],
        "hook_pull": [22, 15, -12, 10, 15], "hook_clear": [30, 0, 0, 0, 10], "pour_ready": [55, 0, 0, 0, 0],
        "pour_tilt": [55, 0, 0, 0, 90], "paper_bin": [80, 5, -5, 5, 0],
    }
    data = {n: {"angles": {str(j): float(base[i] + d[i]) for i, j in enumerate(ARM_JOINTS)}, "fake": True}
            for n, d in deltas.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 2) 1-shot 등록: 자세 키프레임을 잠긴 기억 슬롯으로
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class SkillBank:
    """등록된 키프레임 기억. 등록 뒤에는 바뀌지 않는다(잠금). 바꾸려면 다시 등록한다."""

    keyframes: Dict[str, np.ndarray]
    skills: Dict[str, list]
    digest: str
    source: str = ""
    created: str = ""

    @classmethod
    def register(cls, poses: Dict[str, np.ndarray], teach_cfg: dict, arm_cfg: dict, source: str = "") -> "SkillBank":
        need = required_pose_names(teach_cfg, arm_cfg)
        missing = [n for n in need if n not in poses]
        if missing:
            raise KeyError(f"아직 티칭하지 않은 자세: {missing}")
        kf = {n: poses[n].copy() for n in need}
        for v in kf.values():
            v.setflags(write=False)
        return cls(keyframes=kf, skills=teach_cfg["skills"], digest=poses_digest(kf), source=source,
                   created=time.strftime("%Y-%m-%d %H:%M:%S"))

    def save(self, path: Path = DEFAULT_BANK) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        names = sorted(self.keyframes)
        meta = {"names": names, "skills": self.skills, "digest": self.digest, "source": self.source,
                "created": self.created, "joints": list(ARM_JOINTS), "format": "dtra_skill_bank_v1"}
        np.savez(path, keyframes=np.stack([self.keyframes[n] for n in names]), meta=json.dumps(meta, ensure_ascii=False))
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_BANK) -> "SkillBank":
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            arr = z["keyframes"]
        kf = {n: arr[i].astype(np.float64) for i, n in enumerate(meta["names"])}
        return cls(keyframes=kf, skills=meta["skills"], digest=meta["digest"], source=meta.get("source", ""),
                   created=meta.get("created", ""))


# ─────────────────────────────────────────────────────────────────────────────
# 3) 궤적: 키프레임을 지나는 오버슈트 없는 3차 스플라인
# ─────────────────────────────────────────────────────────────────────────────
class MonotoneJointSpline:
    """관절마다 Fritsch–Carlson 단조 3차 Hermite 스플라인 (시작·끝 속도 0).

    - 모든 키프레임을 정확히 지난다 → 고리에 거는 `hook_engage` 같은 중요한 자세를 건너뛰지 않는다.
    - 키프레임 사이에서 두 값의 범위를 넘지 않는다 → 고리·벨트에 부딪힐 수 있는 출렁임(오버슈트)이 없다.
    - 각 구간은 3차 Bézier(제어점 4개)이고, 이는 내부 매듭이 겹친 3차 B-spline 과 같다.
    """

    def __init__(self, times: Sequence[float], points: np.ndarray):
        t = np.asarray(times, dtype=np.float64)
        y = np.asarray(points, dtype=np.float64)
        if len(t) != len(y) or len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("시간은 2개 이상, 증가 순서여야 합니다")
        self.t, self.y = t, y
        h = np.diff(t)[:, None]
        d = np.diff(y, axis=0) / h                     # 구간 기울기
        m = np.zeros_like(y)                           # 끝점 속도 0 (정지 → 정지)
        for i in range(1, len(t) - 1):
            a, b = d[i - 1], d[i]
            same = (a * b) > 0
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                hm = (w1 + w2) / (w1 / a + w2 / b)
            m[i] = np.where(same, hm, 0.0)             # 꺾이는 곳은 속도 0 → 넘치지 않음
        self.m = m
        # Bézier 제어점 (구간 수, 4, 관절 수) — 저장·시각화용
        self.ctrl = np.stack([y[:-1], y[:-1] + m[:-1] * h / 3, y[1:] - m[1:] * h / 3, y[1:]], axis=1)

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def __call__(self, tq: float) -> np.ndarray:
        tq = float(np.clip(tq, self.t[0], self.t[-1]))
        i = int(min(np.searchsorted(self.t, tq, side="right") - 1, len(self.t) - 2))
        u = (tq - self.t[i]) / (self.t[i + 1] - self.t[i])
        b = np.array([(1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3])
        return b @ self.ctrl[i]


def plan_segment(q_start: np.ndarray, keyframes: List[np.ndarray], vel_deg_s: float,
                 min_leg_s: float = 0.4, slack: float = 1.5) -> MonotoneJointSpline:
    """현재 자세 → 키프레임들. 구간 시간 = 가장 많이 움직이는 관절 각도 / 속도 × 여유."""
    pts = [np.asarray(q_start, dtype=np.float64)] + [np.asarray(k, dtype=np.float64) for k in keyframes]
    times = [0.0]
    for a, b in zip(pts[:-1], pts[1:]):
        dq = float(np.max(np.abs(b - a)))
        times.append(times[-1] + max(min_leg_s, slack * dq / max(vel_deg_s, 1e-3)))
    return MonotoneJointSpline(times, np.stack(pts))


# ─────────────────────────────────────────────────────────────────────────────
# 4) 온라인 보정: 자세별 관절 편차 RLS (게이트·상한 포함)
# ─────────────────────────────────────────────────────────────────────────────
class JointBiasRLS:
    """자세마다 '명령했는데 실제로는 b° 덜/더 갔다' 를 추정해 다음 명령에 미리 더한다.

    상수 편차 모델의 망각 계수 RLS: P ← (P/λ)/(1+P/λ), b ← b + P·(e − b).
    - 게이트: |e| > gate_deg 이면 충돌·사람 손 개입으로 보고 배우지 않는다 (오기입 방지).
    - 상한: |보정| ≤ max_corr_deg. 보정이 팔을 엉뚱한 곳으로 보내지 않는다.
    - `reset()` = 스냅백 (티칭한 자세 그대로로 되돌림).
    """

    def __init__(self, forget: float = 0.9, gate_deg: float = 8.0, max_corr_deg: float = 3.0, p0: float = 1.0):
        self.lam, self.gate, self.cap, self.p0 = float(forget), float(gate_deg), float(max_corr_deg), float(p0)
        self.b: Dict[str, np.ndarray] = {}
        self.P: Dict[str, float] = {}
        self.n_write = 0
        self.n_reject = 0

    def correction(self, name: str) -> np.ndarray:
        return np.clip(self.b.get(name, np.zeros(len(ARM_JOINTS))), -self.cap, self.cap)

    def update(self, name: str, commanded: np.ndarray, reached: np.ndarray, target: np.ndarray) -> bool:
        """target 에 가려고 commanded 를 보냈더니 reached 에 섰다. 남은 오차 e = target − reached."""
        e = np.asarray(target, dtype=np.float64) - np.asarray(reached, dtype=np.float64)
        if not np.all(np.isfinite(e)) or np.max(np.abs(e)) > self.gate:
            self.n_reject += 1
            return False
        # 지금 보정까지 포함한 '필요한 총 보정' 관측값: (commanded − target) + e
        need = (np.asarray(commanded) - np.asarray(target)) + e
        b = self.b.get(name, np.zeros(len(ARM_JOINTS)))
        P = self.P.get(name, self.p0) / self.lam
        P = P / (1.0 + P)
        self.b[name] = np.clip(b + P * (need - b), -self.cap, self.cap)
        self.P[name] = P
        self.n_write += 1
        return True

    def reset(self) -> None:
        self.b.clear()
        self.P.clear()

    def save(self, path: Path = DEFAULT_RLS, digest: str = "") -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"digest": digest, "b": {k: v.tolist() for k, v in self.b.items()},
                                    "P": self.P, "n_write": self.n_write}, indent=1), encoding="utf-8")

    def load(self, path: Path = DEFAULT_RLS, digest: str = "") -> bool:
        path = Path(path)
        if not path.exists():
            return False
        d = json.loads(path.read_text(encoding="utf-8"))
        if digest and d.get("digest") != digest:
            log.info("자세가 다시 저장되어 이전 보정값을 버립니다 (스냅백)")
            return False
        self.b = {k: np.asarray(v, dtype=np.float64) for k, v in d.get("b", {}).items()}
        self.P = {k: float(v) for k, v in d.get("P", {}).items()}
        self.n_write = int(d.get("n_write", 0))
        return True


# ─────────────────────────────────────────────────────────────────────────────
# 5) 컵 위치 이송 T(3): 컵이 (dx, dy) 옮겨지면 집기 자세만 관절 공간에서 옮긴다
# ─────────────────────────────────────────────────────────────────────────────
class CupOffsetTransport:
    """컵 위치 차이(로봇 바닥 좌표, m) → 관절 차이(도). SO-101 기구학 DLS 1단계 + 반복 보정.

    ⚠️ 실기 관절 영점·부호(`joint_signs`, `joint_zero_deg`)는 arm 담당과 맞춰야 한다 (팀 합의 필요).
    값이 확인되기 전에는 `run_dtra_arm` 에서 컵 위치 이송을 기본으로 끈다.
    """

    def __init__(self, joint_signs: Sequence[float], joint_zero_deg: Sequence[float],
                 max_shift_m: float = 0.06, damping: float = 0.02):
        vdir = str(Path(__file__).resolve().parent)
        if vdir not in sys.path:
            sys.path.insert(0, vdir)
        from so101_kinematics_np import SO101Kinematics  # noqa: E402

        self.kin = SO101Kinematics()
        self.sign = np.asarray(joint_signs, dtype=np.float64)
        self.zero = np.asarray(joint_zero_deg, dtype=np.float64)
        self.max_shift = float(max_shift_m)
        self.lam = float(damping)

    def _to_q(self, servo_deg: np.ndarray) -> np.ndarray:
        q = np.zeros(6)
        q[:5] = np.deg2rad(self.sign * (np.asarray(servo_deg) - self.zero))
        return q

    def claw_xyz(self, servo_deg: np.ndarray) -> np.ndarray:
        return np.asarray(self.kin.claw_pos(self._to_q(servo_deg))).reshape(-1)[:3]

    def shift(self, servo_deg: np.ndarray, dxy: Sequence[float], iters: int = 5) -> np.ndarray:
        dxy = np.asarray(dxy, dtype=np.float64)
        n = float(np.linalg.norm(dxy))
        if n < 1e-6:
            return np.asarray(servo_deg, dtype=np.float64).copy()
        if n > self.max_shift:
            raise ValueError(f"컵이 티칭 위치에서 {n * 100:.1f} cm 떨어져 있습니다 (허용 {self.max_shift * 100:.0f} cm). 다시 티칭하세요")
        goal = self.claw_xyz(servo_deg) + np.array([dxy[0], dxy[1], 0.0])
        s = np.asarray(servo_deg, dtype=np.float64).copy()
        for _ in range(iters):
            err = goal - self.claw_xyz(s)
            J = np.zeros((3, 4))
            for j in range(4):                       # 손목 회전(5)은 위치에 거의 영향 없음 → 고정
                d = np.zeros(5)
                d[j] = 0.05
                J[:, j] = (self.claw_xyz(s + d) - self.claw_xyz(s - d)) / np.deg2rad(0.1)   # m/rad
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam ** 2 * np.eye(3), err)        # rad
            s[:4] += np.rad2deg(dq)
        return s


# ─────────────────────────────────────────────────────────────────────────────
# 6) 실행기: CupArm(arm/) 위에서 스킬을 스플라인으로 돌린다
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class ExecStats:
    segments: int = 0
    ticks: int = 0
    max_track_err_deg: float = 0.0
    fallbacks: List[str] = field(default_factory=list)


class DTRASkillExecutor:
    """스킬 스크립트(config.yaml `dtra_teach.skills`)를 실행한다.

    스크립트 한 줄 = `{move: [자세키...], speed: normal|slow|hook, cup_relative: bool}`
                    | `{grip: open|hold|release}` | `{wait: lid_drop_sec|pour_sec}`
    연속한 자세는 한 번에 이어진 곡선으로 움직이고(멈추지 않음), 그리퍼·기다림에서만 멈춘다.
    """

    def __init__(self, arm, bank: SkillBank, teach_cfg: dict, *, rls: Optional[JointBiasRLS] = None,
                 transport: Optional[CupOffsetTransport] = None, cup_dxy: Sequence[float] = (0.0, 0.0),
                 slow: bool = False, time_scale: float = 1.0, sleep: Callable[[float], None] = time.sleep):
        self.arm = arm
        self.bot = arm.bot
        self.bank = bank
        self.cfg = teach_cfg
        self.rls = rls
        self.transport = transport
        self.cup_dxy = np.asarray(cup_dxy, dtype=np.float64)
        self.slow = slow
        self.time_scale = float(time_scale)
        self.sleep = sleep
        self.stats = ExecStats()
        self.status_path: Optional[Path] = None
        self.current_skill = ""

    # 현재 관절 각도 (도, 관절 1~5)
    def current(self) -> np.ndarray:
        a = self.bot.angles()
        if any(a.get(j) is None for j in ARM_JOINTS):
            raise RuntimeError("관절 각도를 읽지 못했습니다 (케이블·전원 확인)")
        return np.array([a[j] for j in ARM_JOINTS], dtype=np.float64)

    def _speed_ticks(self, cls: str) -> int:
        sp = self.arm.cfg["speed"]
        v = sp["test"] if self.slow else sp[cls]
        if self.slow and cls == "hook":
            v = min(sp["test"], sp["hook"])
        return int(v)

    def _target(self, key: str, cup_relative: bool) -> tuple:
        name = self.arm.cfg["poses"][key]
        kf = self.bank.keyframes[name]
        if cup_relative and self.transport is not None:
            kf = self.transport.shift(kf, self.cup_dxy)
        cmd = kf + (self.rls.correction(name) if self.rls is not None else 0.0)
        return name, kf, cmd

    def move(self, keys: Sequence[str], speed: str = "normal", cup_relative: bool = False) -> None:
        targets = [self._target(k, cup_relative) for k in keys]
        ticks = self._speed_ticks(speed)
        self._set_accel()
        if self.cfg.get("motion", "servo") == "servo":
            self._move_servo(targets, ticks, speed)
        else:
            self._move_spline(targets, ticks, speed)
        reached = self.current()
        name, kf, cmd = targets[-1]
        err = float(np.max(np.abs(kf - reached)))
        self.stats.max_track_err_deg = max(self.stats.max_track_err_deg, err)
        self.stats.segments += 1
        if self.rls is not None:
            self.rls.update(name, cmd, reached, kf)

    def _set_accel(self) -> None:
        """서보 가속도를 낮춰 출발·정지를 부드럽게 (SDK 기본 32 → config servo_accel). 한 번만 쓴다."""
        acc = int(self.cfg.get("servo_accel", 8))
        if getattr(self, "_accel_done", None) == acc:
            return
        for j in ARM_JOINTS:
            self.bot.driver.set_acceleration(j, acc)
        self._accel_done = acc

    def _move_servo(self, targets: list, ticks: int, speed: str) -> None:
        """서보 내부 속도 계획을 쓰는 방식 (기본). 자세 하나당 목표·속도를 한 번만 보낸다.

        - 관절마다 '같은 시간에 함께 도착'하도록 속도를 나눠 준다 → 팔이 비틀리지 않고 곧게 간다.
        - 서보가 스스로 가속→등속→감속하므로 끊김·떨림이 없다 (목표를 자주 바꾸면 매번 계획을 새로 해서 떤다).
        - 중간 자세는 남은 거리가 blend 만큼일 때 다음 자세로 넘겨 멈추지 않고 이어 간다.
        """
        vel = ticks * TICKS_TO_DEG * self.time_scale
        floor = float(self.cfg.get("min_servo_speed", 20))
        blend_frac = float(self.cfg.get("blend_frac", 0.2))
        timeout = float(self.arm.cfg.get("pose_timeout_sec", 10.0))
        poses = [n for n, _, _ in targets]
        log.info("이동 %s (%s)", poses, speed)
        cur = self.current()
        for idx, (_, _, cmd) in enumerate(targets):
            d = np.abs(cmd - cur)
            dmax = float(np.max(d))
            T = max(self.cfg.get("min_leg_sec", 0.4) / self.time_scale, dmax / max(vel, 1e-3))
            spd = np.clip(np.ceil(d / T / TICKS_TO_DEG), floor, max(ticks, floor))
            for i, j in enumerate(ARM_JOINTS):
                self.bot.move(j, float(cmd[i]), speed=int(spd[i]))
            last = idx == len(targets) - 1
            tol = 0.7 if last else max(2.0, blend_frac * dmax)
            t_end = time.monotonic() + T * 2.0 + timeout
            prev, still = None, None
            while time.monotonic() < t_end:
                q = self.current()
                self._status(q, poses, (idx + 1, len(targets)))
                if np.max(np.abs(cmd - q)) <= tol:
                    break
                if prev is not None and np.max(np.abs(q - prev)) < 0.2:      # 막혀서 멈춤 (물체·한계)
                    still = still or time.monotonic()
                    if time.monotonic() - still > 0.5:
                        break
                else:
                    still = None
                prev = q
                self.sleep(0.05)
            cur = cmd.copy() if not last else self.current()

    def _move_spline(self, targets: list, ticks: int, speed: str) -> None:
        """곡선 경유점 방식 (motion: spline). 곡선을 더 정확히 따르지만 실기에서 떨림이 남을 수 있다."""
        vel = ticks * TICKS_TO_DEG * self.time_scale
        spline = plan_segment(self.current(), [c for _, _, c in targets], vel_deg_s=vel,
                              min_leg_s=self.cfg.get("min_leg_sec", 0.4) / self.time_scale,
                              slack=self.cfg.get("time_slack", 1.5))
        # 경유점 방식: 20 Hz 로 목표를 쏘면 서보가 매번 가속·감속을 다시 해서 뚝뚝 끊기고 떤다.
        # 대신 via_sec 마다 곡선 위 '조금 앞' 점(lookahead)을 목표로 주고, 관절마다 그 점에 딱 맞춰
        # 도착할 속도를 준다 → 서보가 멈추지 않고 일정한 속도로 이어서 움직인다.
        via = float(self.cfg.get("via_sec", 0.3))
        ahead = int(self.cfg.get("lookahead_vias", 2))
        n = max(1, int(math.ceil(spline.duration / via)))
        times = np.linspace(0.0, spline.duration, n + 1)
        log.info("곡선 이동 %s (%.1f s, %s, 경유점 %d개)", [n_ for n_, _, _ in targets], spline.duration, speed, n)
        t0 = time.monotonic()
        for k in range(n):
            t_goal = times[min(k + ahead, n)]
            goal = spline(t_goal)
            span = max(t_goal - times[k], 1e-3)
            spd = np.abs(goal - spline(times[k])) / span / TICKS_TO_DEG          # 틱/초
            spd = np.clip(np.ceil(spd / 5.0) * 5.0, 5, 4000)                     # 5 단위로 (쓰기 줄임), 0 은 '최고속'이라 금지
            for i, j in enumerate(ARM_JOINTS):
                self.bot.move(j, float(goal[i]), speed=int(spd[i]))
            self.stats.ticks += 1
            self._status(goal, [n_ for n_, _, _ in targets], (k + 1, n))
            wait = t0 + times[k + 1] - time.monotonic()
            if wait > 0:
                self.sleep(wait)
        _, _, final_cmd = targets[-1]
        self.bot.move_all({j: float(final_cmd[i]) for i, j in enumerate(ARM_JOINTS)}, speed=ticks)
        self.bot.wait_until_settled(timeout=float(self.arm.cfg.get("pose_timeout_sec", 10.0)))

    def _status(self, q: np.ndarray, poses: List[str], progress: tuple = (0, 0)) -> None:
        """카메라 패널(vision/cam_panel.py)이 읽는 현재 상태. 실패해도 동작은 계속한다."""
        if self.status_path is None:
            return
        try:
            tmp = Path(str(self.status_path) + ".tmp")
            tmp.write_text(json.dumps({"time": time.time(), "skill": self.current_skill, "poses": poses,
                                       "q_cmd": [round(float(v), 1) for v in q], "progress": list(progress),
                                       "rls_writes": self.rls.n_write if self.rls else None,
                                       "fallbacks": self.stats.fallbacks}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.status_path)
        except OSError:
            pass

    def run_skill(self, skill: str) -> None:
        self.current_skill = skill
        for st in self.bank.skills[skill]:
            if "move" in st:
                self.move(st["move"], st.get("speed", "normal"), bool(st.get("cup_relative", False)))
            elif "grip" in st:
                self.arm.grip(st["grip"])
            elif "wait" in st:
                self.sleep(float(self.arm.cfg["wait"][st["wait"]]) / self.time_scale)
            else:
                raise ValueError(f"모르는 스크립트 줄: {st}")

    def safe_stop(self) -> None:
        """대기 자세(곡선) → 토크 끄기. 실패해도 토크는 끈다 (CLAUDE.md 4.3)."""
        try:
            self.bot.stop()
            self.move(["home"], "normal")
        except Exception as e:  # noqa: BLE001 — 정지 중에는 어떤 오류여도 토크 끄기까지 간다
            log.error("대기 자세 복귀 실패: %s", e)
        finally:
            self.bot.torque(False)
            log.info("토크 끔")
