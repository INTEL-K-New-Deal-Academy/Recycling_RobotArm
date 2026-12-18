"""컵 무게 보정 (#131) — 컵이 무거워 팔이 처져도 hook_engage 에 티칭한 그대로 들어가게 한다.

무게 지수 w 측정과 보정각 학습(RLS)은 승준 님(D) `vision/adaptive_hook.py` (#91·#117) 것을 그대로 쓴다.
여기서는 "어느 자세에 언제 더할지"만 정한다 (12/9 C 결정):

    grip_cup (그대로) → lift_cup 도착 → 처짐·부하로 무게 w 측정 → Δθ = RLS(w) (또는 시험 보정각)
      → lift_cup 다시 (Δθ 더함) → hook_ready (Δθ 더함) → hook_engage 부터는 티칭값 그대로

12/9 A 실기 뒤 바꿈 (config.yaml weight_comp.poses: [], hold_poses: [hook_ready]):
    관절 비율 보정은 이 팔에서 1°에 위로 1~1.5mm·몸 쪽으로 2.3mm 라, 보정각이 클수록 컵이 고리에서 뒤로 빠졌다.
    지금은 lift_cup 에서 무게만 재고, 무게 지수가 hold_min_w 이상이면 hook_ready 에 도착한 뒤
    처진 관절(2·3·4)만 더 보내 티칭한 자리에 맞춘다 (hold_extra). 비율 보정·RLS 는 poses 를 채우면 다시 쓸 수 있다.

Δθ 하나를 관절 2·3·4 에 {-0.5, -0.5, +1.0} 비율로 나눠 더한다 (컵 기울기는 그대로, 위로 +Δθ ≈ 2.3mm/°).
그리퍼(6)는 건드리지 않는다. config.yaml weight_comp.max_deg(기본 15°) 를 넘지 않는다.

RLS 는 뚜껑 열기에 성공한 (w, Δθ) 만 배운다. 처음에는 학습값이 0 이라 보정도 0 이다:
  1) 빈 컵을 lift_cup 에 든 채 「빈 컵 영점」 → 2) 무거운 컵에서 시험 보정각(+2° 등)으로 해 보고
  3) 뚜껑이 잘 열리면 「성공」 → 그 (w, Δθ) 를 배워 다음부터 같은 무게면 알아서 보정한다.

vision/ 을 못 불러오면(numpy 없음 등) 보정 없이 예전처럼 돈다.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

log = logging.getLogger("arm")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

_SHARED: dict = {}
_LOCK = threading.Lock()


def _import_adaptive_hook(root: Path = REPO_ROOT):
    """root/vision/adaptive_hook.py 를 불러온다. 기본 root 는 저장소 (arm/ 의 부모)"""
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from vision import adaptive_hook  # noqa: E402  numpy 필요
    return adaptive_hook


class WeightComp:
    """무게 측정 → lift_cup·hook_ready 관절 보정값. 팔 시험 패널이 실행마다 CupArm 을 새로 만들어도
    학습값·마지막 측정값이 남도록 shared() 로 하나만 만든다."""

    def __init__(self, section: Optional[dict] = None):
        s = section or {}
        self.enabled = bool(s.get("enabled", False))
        self.measure_pose = str(s.get("measure_pose", "lift_cup"))
        poses = s.get("poses")                      # [] = 비율 보정 안 함 (빈 목록을 기본값으로 바꾸지 않는다)
        self.poses = [str(p) for p in (["lift_cup", "hook_ready"] if poses is None else poses)]
        self.min_delta_deg = float(s.get("min_delta_deg", 0.1))
        self.max_deg = float(s.get("max_deg", 15.0))    # 보정 한도. adaptive_hook 기본(±6°) 대신 이 값 (12/9 C)
        # 도착 뒤 처짐 맞추기 (12/9 A): 이 자세들은 도착한 뒤 실제 각도를 재서 처진 만큼 더 보낸다
        self.hold_poses = [str(p) for p in (s.get("hold_poses") or [])]
        self.hold_joints = [int(j) for j in (s.get("hold_joints") or [2, 3, 4])]
        self.hold_deadband_deg = float(s.get("hold_deadband_deg", 0.5))
        self.hold_iters = int(s.get("hold_iters", 3))
        self.hold_max_deg = float(s.get("hold_max_deg", 10.0))
        self.hold_min_w = float(s.get("hold_min_w", 0.15))   # 이 무게 지수 이상인 컵만 처짐 맞추기 (빈 컵은 그대로)
        # hook_ready 에서 더한 양을 이어서 더할 자세 (12/14 A 실기 #152): 300g 컵이 hook_engage 에서 티칭값으로
        # 돌아가 다시 처져 걸쇠에 안 걸렸다. 비우면 예전처럼 hook_engage 부터 티칭값 그대로
        self.hold_carry = [str(p) for p in (s.get("hold_carry") or [])]
        self.carry: dict[int, float] = {}           # 마지막 처짐 맞추기에서 더한 양 (도) — hold_carry 자세에 더한다
        self.heavy = False                          # 지금 들고 있는 컵이 처짐 맞추기 대상인지
        rls = Path(s.get("rls_file", "data/hook_rls.json"))
        self.rls_path = rls if rls.is_absolute() else HERE / rls
        self.try_delta: Optional[float] = None      # 시험 보정각 — 정하면 RLS 예측 대신 이 값을 쓴다
        self.deltas: dict[int, float] = {}          # 지금 들고 있는 컵의 관절 보정값 (도)
        self.last: Optional[dict] = None            # 마지막 측정 (화면·피드백용)
        self.error: Optional[str] = None
        self.ah = None
        self.rls = None
        if not self.enabled:
            return
        # vision/ 이 있는 폴더. 비우면 저장소(arm/ 의 부모). 저장소 밖 복사본에서 돌릴 때만 적는다 (arm/ 기준)
        root = Path(s["vision_root"]) if s.get("vision_root") else REPO_ROOT
        root = root if root.is_absolute() else HERE / root
        try:
            self.ah = _import_adaptive_hook(root)
            hook_cfg = self.ah.AdaptiveHookConfig(max_corr_deg=self.max_deg)
            self.rls = self.ah.WeightCompRLS.load(self.rls_path, cfg=hook_cfg)
        except Exception as e:      # noqa: BLE001  vision/ 이 없거나 numpy 가 없으면 보정 없이
            self.error = f"vision.adaptive_hook 을 불러오지 못해 무게 보정을 끕니다: {e}"
            log.warning(self.error)

    @classmethod
    def shared(cls, config: dict) -> "WeightComp":
        section = config.get("weight_comp") or {}
        key = repr(sorted(section.items()))
        with _LOCK:
            if key not in _SHARED:
                _SHARED.clear()
                _SHARED[key] = cls(section)
            return _SHARED[key]

    @property
    def active(self) -> bool:
        return self.enabled and self.rls is not None

    # ── 동작 중 ───────────────────────────────────────────────────────────
    def offsets(self, key: str) -> dict[int, float]:
        """key 자세로 갈 때 더할 관절 보정값. 보정하는 자세가 아니면 {}"""
        if not self.active or key == self.measure_pose:
            return {}
        out = dict(self.deltas) if key in self.poses else {}
        if self.heavy and key in self.hold_carry:   # hook_ready 에서 더한 만큼 이어서 (#152)
            for sid, d in self.carry.items():
                out[sid] = out.get(sid, 0.0) + d
        return out

    def holds(self, key: str) -> bool:
        """key 자세에서 도착 뒤 처짐 맞추기를 할지. lift_cup 에서 잰 무게 지수가 hold_min_w 이상인 컵만 (12/9 A)"""
        return bool(self.active and self.heavy and key in self.hold_poses and key != self.measure_pose)

    def hold_extra(self, goal: dict, now: dict, done: dict) -> dict[int, float]:
        """목표 각도 goal 과 실제 각도 now 를 비교해 관절마다 더 보낼 양(도). 허용 범위(deadband) 안이면 0.
        done 은 지금까지 더한 양 — 합이 hold_max_deg 를 넘지 않게 자른다"""
        db, lim = self.hold_deadband_deg, self.hold_max_deg
        out: dict[int, float] = {}
        for sid in self.hold_joints:
            g, a = goal.get(sid), now.get(sid)
            if g is None or a is None:
                continue
            err = float(g) - float(a)
            if abs(err) <= db:
                continue
            d = err - db if err > 0 else err + db          # 허용 범위를 넘는 만큼만
            prev = done.get(sid, 0.0)
            d = max(-lim, min(lim, prev + d)) - prev
            if abs(d) >= 0.05:
                out[sid] = d
        return out

    def note_hold(self, added: dict) -> None:
        self.carry = {int(k): float(v) for k, v in added.items()}
        if self.last is not None:
            self.last["hold"] = {str(k): round(v, 2) for k, v in added.items()}

    def clear(self) -> None:
        """컵을 놓았거나 새 컵을 잡으러 갈 때"""
        self.deltas = {}
        self.carry = {}
        self.heavy = False

    def measure(self, arm, key: str, target_deg: dict) -> dict[int, float]:
        """measure_pose 에 티칭값 그대로 도착한 직후 무게를 재고 관절 보정값을 정한다.
        돌려준 값이 있으면 호출한 쪽이 measure_pose 를 그만큼 더해 다시 간다"""
        self.deltas = {}
        self.carry = {}
        self.heavy = False
        if not self.active or key != self.measure_pose:
            return {}
        ah = self.ah
        cfg = self.rls.cfg
        target = {int(j): float(v) for j, v in target_deg.items() if v is not None and int(j) != 6}
        try:
            wr = ah.measure_cup_weight(arm, cfg, target_angles_deg=target)
        except Exception as e:      # noqa: BLE001  재다가 실패해도 동작은 보정 없이 계속
            log.warning("컵 무게를 재지 못해 보정 없이 갑니다: %s", e)
            return {}
        pred = float(self.rls.predict(wr.weight_index))
        delta = float(self.try_delta) if self.try_delta is not None else pred
        lim = float(cfg.max_corr_deg)
        delta = max(-lim, min(lim, delta))
        ok = bool(wr.sensor_ok)
        if not ok:
            delta = 0.0
        self.last = {"time": time.strftime("%H:%M:%S"), "w": wr.weight_index, "sensor_ok": ok,
                     "pred_deg": round(pred, 3), "applied_deg": round(delta, 3),
                     "source": "시험" if self.try_delta is not None else "학습",
                     "sag_deg": wr.sag_deg, "load": wr.load_raw, "feedback": None}
        self.heavy = ok and wr.weight_index >= self.hold_min_w
        if ok and abs(delta) >= self.min_delta_deg and self.poses:
            self.deltas = {int(j): float(v) for j, v in ah.compute_joint_lift_deltas(delta, cfg).items()
                           if abs(v) > 1e-6}
        if self.poses:
            log.info("컵 무게: w=%.3f (처짐 %s, 부하 %s) → 보정 %+.2f° (%s%s) — %s",
                     wr.weight_index, wr.sag_deg, wr.load_raw, delta, self.last["source"],
                     "" if ok else ", 센서 못 읽음", ", ".join(self.poses))
        if self.hold_poses:
            log.info("컵 무게: w=%.3f (처짐 %s, 부하 %s) → %s 처짐 맞추기 %s",
                     wr.weight_index, wr.sag_deg, wr.load_raw, "·".join(self.hold_poses),
                     "함" if self.heavy else f"안 함 (w {self.hold_min_w:g} 미만{'' if ok else ', 센서 못 읽음'})")
        # 보정 자세 목록에 measure_pose 가 있을 때만 그 자리에서 다시 맞춰 간다
        return dict(self.deltas) if self.measure_pose in self.poses else {}

    # ── 패널 명령 ─────────────────────────────────────────────────────────
    def _need(self) -> None:
        if not self.enabled:
            raise RuntimeError("config.yaml weight_comp.enabled 가 false 입니다")
        if self.rls is None:
            raise RuntimeError(self.error or "무게 보정을 쓸 수 없습니다")

    def calibrate_empty(self, arm, target_deg: dict) -> dict:
        """빈 컵을 measure_pose 에 (티칭값 그대로) 든 상태에서 처짐·부하 기준을 저장한다"""
        self._need()
        cfg0 = replace(self.rls.cfg, empty_sag_baseline_deg=0.0, empty_load_baseline=0.0)
        target = {int(j): float(v) for j, v in target_deg.items() if v is not None and int(j) != 6}
        wr = self.ah.measure_cup_weight(arm, cfg0, target_angles_deg=target)
        if not wr.sensor_ok:
            raise RuntimeError("서보 각도·부하를 읽지 못했습니다")
        sag = abs(wr.sag_deg.get(2, 0.0)) + 0.5 * abs(wr.sag_deg.get(3, 0.0))
        load = wr.load_raw.get(2, 0.0) + 0.5 * wr.load_raw.get(3, 0.0)
        self.rls.cfg.empty_sag_baseline_deg = round(float(sag), 3)
        self.rls.cfg.empty_load_baseline = round(float(load), 2)
        self.rls.cfg.empty_ref_angles_deg = {}
        self.rls.save(self.rls_path)
        msg = f"빈 컵 영점 저장: 처짐 {sag:.2f}°, 부하 {load:.0f}"
        log.info(msg)
        return {"msg": msg}

    def feedback(self, success: bool) -> str:
        """마지막 컵의 뚜껑 열기 결과. 성공이면 그때의 (w, Δθ) 를 배운다. 실패는 배우지 않는다"""
        self._need()
        if not self.last:
            raise RuntimeError("아직 잰 컵이 없습니다 (lift_cup 까지 실행하세요)")
        if self.last.get("feedback"):
            raise RuntimeError(f"이 컵은 이미 「{self.last['feedback']}」으로 기록했습니다")
        if not self.last["sensor_ok"]:
            raise RuntimeError("이 컵은 무게를 못 읽어 배울 수 없습니다")
        w, d = self.last["w"], self.last["applied_deg"]
        if success:
            after = self.rls.update(w, d)
            self.rls.save(self.rls_path)
            self.last["feedback"] = "성공"
            msg = f"성공으로 배움: w={w:.3f}, Δθ={d:+.2f}° → 이 무게면 다음부터 {after:+.2f}°"
        else:
            self.last["feedback"] = "실패"
            msg = f"실패 기록 (배우지 않음): w={w:.3f}, Δθ={d:+.2f}°. 시험 보정각을 바꿔 다시 해 보세요"
        log.info(msg)
        return msg

    def set_try(self, value) -> str:
        if value is None or value == "":
            self.try_delta = None
            return "시험 보정각 끔 — 학습값으로 보정합니다"
        v = float(value)
        lim = self.max_deg
        if abs(v) > lim:
            raise RuntimeError(f"시험 보정각은 ±{lim:g}° 안에서")
        self.try_delta = v
        return f"시험 보정각 {v:+.1f}° — 다음 컵부터 학습값 대신 이 값으로 보정합니다"

    def reset(self) -> str:
        self._need()
        self.rls.reset()
        self.rls.save(self.rls_path)
        return "무게 보정 학습값을 0 으로 되돌림 (빈 컵 영점은 그대로)"

    def state(self) -> dict:
        d = {"enabled": self.enabled, "active": self.active, "error": self.error,
             "poses": self.poses, "measure_pose": self.measure_pose,
             "try_delta": self.try_delta, "last": self.last, "hold_poses": self.hold_poses,
             "deltas": {str(k): round(v, 3) for k, v in self.deltas.items()}}
        if self.rls is not None:
            c = self.rls.cfg
            d.update({"theta": [round(float(x), 4) for x in self.rls.theta], "n_updates": self.rls.n_updates,
                      "empty_sag_deg": c.empty_sag_baseline_deg, "empty_load": c.empty_load_baseline,
                      "max_deg": c.max_corr_deg, "ratios": {str(k): v for k, v in c.joint_lift_ratios.items()}})
        return d
