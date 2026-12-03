"""옹알이(모터 바블링)로 스스로 학습하고, 학습했다는 것을 숫자·그래프로 증명한다 (역전파·사전학습 없음).

    python -m vision.babble_learn --port COM8              # 실물 (약 5~8분)
    python -m vision.babble_learn --port fake              # 팔 없이 연습 (가상 중력 처짐을 넣은 가상 팔)
    python -m vision.babble_learn --port COM8 --moves 40 --tests 10 --amp 8

비유 (팀원용)
    아기가 팔을 이리저리 흔들며 "이렇게 힘주면 팔이 여기까지 가는구나"를 익히는 것이 옹알이입니다.
    로봇팔도 같습니다. 명령한 각도와 실제로 멈춘 각도는 중력·기어 유격 때문에 조금씩 다릅니다(처짐).
    1단계 옹알이: 작게 무작위로 움직이며, 매번 "이번엔 얼마나 처질까?"를 먼저 예측하고 → 실제로 재고 →
                  예측을 고칩니다 (온라인 RLS, 닫힌 해 한 줄 갱신). 예측 오차가 줄어드는 것이 '학습'입니다.
    2단계 시험:   처음 가 보는 자세들에 대해 (a) 그냥 명령 (b) 배운 처짐만큼 미리 보정해서 명령 을 번갈아 하고,
                  목표에 얼마나 정확히 도착했는지 비교합니다. (b)가 더 정확하면 배운 것을 '쓴다'는 증명입니다.

결과: robot_state/babble/<시각>/ 에 report.png(그래프), summary.txt(디스코드에 붙일 요약), report.json, moves.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from vision.dtra_skills import ARM_JOINTS, ensure_arm_on_path

log = logging.getLogger("babble")
OUT_ROOT = Path("robot_state/babble")
STATUS = Path("robot_state/arm_status.json")
LEARN_JOINTS = 4                 # 베이스·어깨·팔꿈치·손목 (손목 회전은 중력 영향이 거의 없어 제외)


# ─────────────────────────────────────────────────────────────────────────────
# 학습 모델: 자세 → 처짐(명령 − 실제) 을 관절마다 RLS 로
# ─────────────────────────────────────────────────────────────────────────────
def features(q_deg: np.ndarray) -> np.ndarray:
    """중력 처짐을 설명하는 특징: 상수 + 어깨·팔꿈치·손목 누적 각도의 sin/cos (팔 길이·무게를 몰라도 됨)."""
    q = np.deg2rad(np.asarray(q_deg, dtype=np.float64))
    a2, a23, a234 = q[1], q[1] + q[2], q[1] + q[2] + q[3]
    return np.array([1.0, math.sin(a2), math.cos(a2), math.sin(a23), math.cos(a23), math.sin(a234), math.cos(a234)])


class SagRLS:
    """관절마다 독립 RLS: s_j ≈ w_jᵀ φ(q). 처음엔 '처짐 0' 이라고 믿고 시작한다 (아무것도 모르는 상태)."""

    def __init__(self, n_feat: int = 7, n_joint: int = LEARN_JOINTS, lam: float = 0.98, p0: float = 4.0):
        self.W = np.zeros((n_joint, n_feat))
        self.P = np.stack([np.eye(n_feat) * p0 for _ in range(n_joint)])
        self.lam = float(lam)
        self.n = 0

    def predict(self, q: np.ndarray) -> np.ndarray:
        return self.W @ features(q)

    def update(self, q: np.ndarray, sag: np.ndarray) -> None:
        phi = features(q)
        for j in range(self.W.shape[0]):
            P = self.P[j]
            k = P @ phi / (self.lam + phi @ P @ phi)
            self.W[j] += k * (sag[j] - self.W[j] @ phi)
            self.P[j] = (P - np.outer(k, phi @ P)) / self.lam
        self.n += 1


# ─────────────────────────────────────────────────────────────────────────────
# 팔 다루기
# ─────────────────────────────────────────────────────────────────────────────
def install_fake_gravity(k_ticks: float = 14.0) -> None:
    """가상 팔에 '어깨·팔꿈치가 자세에 따라 처지는' 중력을 넣는다 (연습·시험용, 실물에는 쓰지 않음)."""
    from soarm import fake

    if getattr(fake.FakeServo, "_gravity", False):
        return
    def step(self):
        now = time.monotonic()
        dt, self._t = now - self._t, now
        if self.mem[fake.TORQUE]:
            goal, speed = float(self.get16(fake.GOAL)), self.get16(fake.SPEED)
            if self.id in (2, 3, 4):           # 자세에 따라 처진 자리가 실제 '도착점'
                bus = fake.FakeSerial.bus
                ang = {sid: (s._pos - 2048) * 2 * math.pi / 4096 for sid, s in bus.servos.items()}
                a = ang[2] + (ang[3] if self.id >= 3 else 0.0) + (ang[4] if self.id >= 4 else 0.0)
                goal -= k_ticks * {2: 1.0, 3: 0.6, 4: 0.3}[self.id] * math.cos(a) + 3.0
            d = goal - self._pos
            if speed == 0 or abs(d) <= speed * dt:
                self._pos = goal
            else:
                self._pos += speed * dt * (1 if d > 0 else -1)
        self.set16(fake.PRESENT, int(round(self._pos)))

    fake.FakeServo.step = step
    fake.FakeServo._gravity = True


class Arm:
    def __init__(self, bot, speed: int, accel: int, sleep=time.sleep):
        self.bot, self.speed, self.sleep = bot, int(speed), sleep
        for j in ARM_JOINTS:
            bot.driver.set_acceleration(j, accel)

    def q(self) -> np.ndarray:
        a = self.bot.angles()
        if any(a.get(j) is None for j in ARM_JOINTS):
            raise RuntimeError("관절 각도를 읽지 못했습니다 (케이블·전원 확인)")
        return np.array([a[j] for j in ARM_JOINTS], dtype=np.float64)

    def go(self, cmd: np.ndarray, timeout: float = 8.0) -> np.ndarray:
        """명령 → 완전히 멈출 때까지(0.4초 동안 0.1° 이하로 움직임) 기다린 뒤 실제 각도를 돌려준다."""
        self.bot.move_all({j: float(cmd[i]) for i, j in enumerate(ARM_JOINTS)}, speed=self.speed)
        t_end, prev, still = time.monotonic() + timeout, None, None
        while time.monotonic() < t_end:
            q = self.q()
            if prev is not None and np.max(np.abs(q - prev)) < 0.1:
                still = still or time.monotonic()
                if time.monotonic() - still >= 0.4:
                    return q
            else:
                still = None
            prev = q
            self.sleep(0.05)
        return self.q()


def joint_limits_deg() -> np.ndarray:
    from soarm.driver_sdk import JOINT_LIMITS
    from soarm.robot import pos_to_deg

    return np.array([[pos_to_deg(JOINT_LIMITS[j]["min"]), pos_to_deg(JOINT_LIMITS[j]["max"])] for j in ARM_JOINTS])


def write_status(phase: str, k: int, n: int, q: np.ndarray, extra: dict) -> None:
    try:
        STATUS.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(STATUS) + ".tmp")
        tmp.write_text(json.dumps({"time": time.time(), "skill": phase, "poses": [f"{phase} {k}/{n}"],
                                   "q_cmd": [round(float(v), 1) for v in q], "progress": [k, n],
                                   **extra}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(STATUS)
    except OSError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# 실험
# ─────────────────────────────────────────────────────────────────────────────
def run_experiment(arm: Arm, center: np.ndarray, moves: int, tests: int, amp: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    lim = joint_limits_deg()
    lo, hi = lim[:, 0] + 3.0, lim[:, 1] - 3.0
    scale = np.array([1.0, 1.0, 1.0, 1.0, 0.5])

    def sample() -> np.ndarray:
        return np.clip(center + rng.uniform(-amp, amp, size=5) * scale, lo, hi)

    model = SagRLS()
    rows: List[dict] = []
    # 1단계: 옹알이 — 예측 → 측정 → 갱신
    log.info("1단계 옹알이: %d번 작게 움직이며 처짐을 배웁니다 (진폭 ±%.0f°)", moves, amp)
    for k in range(moves):
        tgt = sample()
        pred = model.predict(tgt)
        reached = arm.go(tgt)
        sag = (tgt - reached)[:LEARN_JOINTS]
        pred_err = float(np.mean(np.abs(sag - pred)))
        model.update(tgt, sag)
        rows.append({"phase": "babble", "k": k + 1, "pred_err_deg": pred_err,
                     "arrive_err_deg": float(np.mean(np.abs(sag))), "sag": sag.round(3).tolist()})
        write_status("babble", k + 1, moves, tgt, {"rls_writes": model.n, "fallbacks": []})
        log.info("  옹알이 %2d/%d  예측 오차 %.2f°  (실제 처짐 평균 %.2f°)", k + 1, moves, pred_err, np.mean(np.abs(sag)))

    # 2단계: 처음 보는 자세에서 (a) 그냥 (b) 배운 만큼 보정 — 번갈아, 공정하게
    log.info("2단계 시험: 처음 가 보는 자세 %d곳에서 '그냥' vs '배운 만큼 보정' 도착 정확도 비교", tests)
    raw, comp = [], []
    for k in range(tests):
        tgt = sample()
        order = ("raw", "comp") if k % 2 == 0 else ("comp", "raw")
        for mode in order:
            arm.go(center)
            cmd = tgt.copy()
            if mode == "comp":
                cmd[:LEARN_JOINTS] += model.predict(tgt)
            reached = arm.go(np.clip(cmd, lo, hi))
            err = float(np.mean(np.abs((tgt - reached)[:LEARN_JOINTS])))
            (raw if mode == "raw" else comp).append(err)
            rows.append({"phase": f"test_{mode}", "k": k + 1, "arrive_err_deg": err})
        write_status("test", k + 1, tests, tgt, {"rls_writes": model.n, "fallbacks": []})
        log.info("  시험 %2d/%d  그냥 %.2f°  →  보정 %.2f°", k + 1, tests, raw[-1], comp[-1])
    arm.go(center)

    pe = np.array([r["pred_err_deg"] for r in rows if r["phase"] == "babble"])
    m = max(1, min(3, len(pe) // 4))     # 처음·마지막 3번 평균
    return {
        "moves": moves, "tests": tests, "amp_deg": amp, "seed": seed, "center_deg": center.round(2).tolist(),
        "pred_err_first_deg": float(pe[:m].mean()), "pred_err_last_deg": float(pe[-m:].mean()),
        "arrive_raw_mean_deg": float(np.mean(raw)), "arrive_raw_std_deg": float(np.std(raw)),
        "arrive_comp_mean_deg": float(np.mean(comp)), "arrive_comp_std_deg": float(np.std(comp)),
        "comp_better_count": int(sum(c < r for r, c in zip(raw, comp))),
        "learned_W": model.W.round(4).tolist(), "rows": rows,
    }


def save_report(res: dict, out: Path, fake: bool) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(out / "moves.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "k", "pred_err_deg", "arrive_err_deg"])
        for r in res["rows"]:
            w.writerow([r["phase"], r["k"], r.get("pred_err_deg", ""), r.get("arrive_err_deg", "")])
    a, b = res["pred_err_first_deg"], res["pred_err_last_deg"]
    ra, ca = res["arrive_raw_mean_deg"], res["arrive_comp_mean_deg"]
    drop = (1 - b / a) * 100 if a > 1e-9 else 0.0
    gain = (1 - ca / ra) * 100 if ra > 1e-9 else 0.0
    tag = " (가상 팔 연습 — 실물 아님)" if fake else ""
    summary = (
        f"[DTRA 옹알이 학습 결과{tag}] {time.strftime('%Y-%m-%d %H:%M')}\n"
        f"- 옹알이 {res['moves']}번 (진폭 ±{res['amp_deg']:.0f}°), 역전파·사전학습 없이 온라인 RLS 로만 학습\n"
        f"- 처짐 예측 오차: 처음 {a:.2f}° → 마지막 {b:.2f}°  ({drop:.0f}% 감소)\n"
        f"- 처음 가 보는 자세 {res['tests']}곳 도착 오차: 그냥 {ra:.2f}° → 배운 만큼 보정 {ca:.2f}°  "
        f"({gain:.0f}% 개선, {res['comp_better_count']}/{res['tests']}곳에서 더 정확)\n"
        f"- 그래프: report.png / 원자료: report.json, moves.csv\n"
    )
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rows = res["rows"]
        pe = [r["pred_err_deg"] for r in rows if r["phase"] == "babble"]
        sg = [r["arrive_err_deg"] for r in rows if r["phase"] == "babble"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2, 1]})
        x = np.arange(1, len(pe) + 1)
        ax[0].plot(x, sg, color="#bbbbbb", lw=1, label="actual sag |cmd - reached|")
        ax[0].plot(x, pe, "o-", color="#2a6fdb", ms=3, lw=1.2, label="prediction error (before update)")
        if len(pe) >= 5:
            mv = np.convolve(pe, np.ones(5) / 5, mode="valid")
            ax[0].plot(np.arange(5, len(pe) + 1), mv, color="#d23f31", lw=2.2, label="moving avg (5)")
        ax[0].set_xlabel("babbling move #")
        ax[0].set_ylabel("deg (mean of 4 joints)")
        ax[0].set_title(f"1) Online learning while babbling: {a:.2f} -> {b:.2f} deg")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.3)
        ax[1].bar(["plain", "learned\ncompensation"], [ra, ca], yerr=[res["arrive_raw_std_deg"], res["arrive_comp_std_deg"]],
                  color=["#9aa5b1", "#2e9e5b"], capsize=6)
        ax[1].set_ylabel("arrival error on NEW poses (deg)")
        ax[1].set_title(f"2) Uses what it learned: {gain:+.0f}%")
        ax[1].grid(axis="y", alpha=0.3)
        fig.suptitle("DTRA zero-backprop motor babbling" + (" (FAKE ARM)" if fake else " (SO-101 real arm)"), fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "report.png", dpi=130)
        plt.close(fig)
    except ImportError:
        log.warning("matplotlib 이 없어 그래프는 건너뜁니다 (summary.txt, report.json 은 저장됨)")
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="옹알이로 스스로 학습하고 증명하기")
    ap.add_argument("--port", required=True, help='팔 포트 (COM8, /dev/ttyACM0). "fake" = 가상 팔 연습')
    ap.add_argument("--moves", type=int, default=30, help="옹알이 횟수 (기본 30)")
    ap.add_argument("--tests", type=int, default=8, help="시험 자세 수 (기본 8, 자세마다 2번씩 움직임)")
    ap.add_argument("--amp", type=float, default=8.0, help="옹알이 진폭 ± 도 (기본 8)")
    ap.add_argument("--speed", type=int, default=150, help="서보 속도 틱/초 (기본 150 ≈ 13°/s)")
    ap.add_argument("--accel", type=int, default=8, help="서보 가속도 (작을수록 부드러움)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yes", action="store_true", help="시작 확인을 묻지 않음")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    ensure_arm_on_path()
    from soarm import Robot  # noqa: E402  (arm/ — 읽기만)

    fake = args.port.lower() == "fake"
    if fake:
        from soarm.fake import FakeBus, FakeSerial

        install_fake_gravity()
        FakeSerial.bus = FakeBus(present={1: 2048, 2: 1700, 3: 2500, 4: 2000, 5: 2048, 6: 2400})
    bot = Robot(args.port, speed=args.speed)
    arm = Arm(bot, args.speed, args.accel, sleep=(lambda s: None) if fake else time.sleep)
    try:
        if not fake:
            bot.torque(False)
            print("\n토크를 껐습니다. 팔을 손으로 받쳐 주세요.")
            print("팔을 [벨트 위 공중, 앞으로 반쯤 뻗은 자세]로 옮겨 두세요. 이 자세를 중심으로 ±%.0f° 옹알이합니다." % args.amp)
            print("주변(특히 아래쪽)에 물건·손이 없는지 확인하세요.")
            if not args.yes:
                input("준비되면 Enter (그만두려면 Ctrl+C) ")
        bot.torque(True)                       # 지금 자세 그대로 잠금 (튀지 않음)
        center = arm.q()
        log.info("중심 자세: %s", np.round(center, 1).tolist())
        res = run_experiment(arm, center, args.moves, args.tests, args.amp, args.seed)
        out = save_report(res, OUT_ROOT / time.strftime("%Y%m%d_%H%M%S"), fake)
        print("\n" + (out / "summary.txt").read_text(encoding="utf-8"))
        print(f"결과 폴더: {out.resolve()}")
    except KeyboardInterrupt:
        log.warning("Ctrl+C: 멈춥니다")
        try:
            bot.stop()
        except Exception:  # noqa: BLE001
            pass
    finally:
        if not fake:
            print("\n팔을 손으로 받쳐 주세요 — 3초 뒤 토크를 끕니다.")
            time.sleep(3)
        try:
            bot.torque(False)
        finally:
            bot.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
