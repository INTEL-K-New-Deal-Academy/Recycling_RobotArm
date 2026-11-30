"""2단계: 등록한 DTRA 스킬로 로봇팔을 구동한다. Ctrl+C → 대기 자세 → 토크 끄기.

    python -m vision.run_dtra_arm --port fake                 # 팔 없이 흐름 확인
    python -m vision.run_dtra_arm --port COM4 --slow          # 처음엔 느리게, 물로 시험
    python -m vision.run_dtra_arm --port COM4 --step lid      # 한 단계만 (pick, lid, pour, drop, home)
    python -m vision.run_dtra_arm --port COM4 --count 10      # 10회 연속 (성공률 기록용)
    python -m vision.run_dtra_arm --port COM4 --reset-adapt   # 온라인 보정 지우고 티칭 그대로 (스냅백)

동작 순서는 arm/run_cup.py 와 같다: pick → lid → pour → drop → home.
DTRA 경로에서 오류가 나면 그 단계는 arm/cup_arm.py 의 자세 재생으로 자동 전환한다 (--no-fallback 으로 끔).
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path
from typing import List, Optional

from vision.dtra_skills import (
    DEFAULT_BANK, DEFAULT_RLS, CupOffsetTransport, DTRASkillExecutor, JointBiasRLS, SkillBank,
    ensure_arm_on_path, load_teach_config,
)

ORDER = ["pick", "lid", "pour", "drop", "home"]
FALLBACK = {"pick": "pick_cup", "lid": "remove_lid", "pour": "pour", "drop": "drop_cup", "home": "home"}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DTRA 스킬로 컵 분리 로봇팔 구동")
    ap.add_argument("--port", help='포트 (기본: arm/config.yaml). "fake" = 가상 팔')
    ap.add_argument("--bank", default=str(DEFAULT_BANK), help=f"등록 파일 (기본 {DEFAULT_BANK})")
    ap.add_argument("--slow", action="store_true", help="처음 시험: 모두 느리게")
    ap.add_argument("--step", choices=ORDER + ["all"], default="all")
    ap.add_argument("--count", type=int, default=1)
    ap.add_argument("--no-adapt", action="store_true", help="온라인 보정(RLS) 끄기")
    ap.add_argument("--reset-adapt", action="store_true", help="온라인 보정값 지우고 시작 (스냅백)")
    ap.add_argument("--cup-offset", nargs=2, type=float, metavar=("DX", "DY"), default=None,
                    help="컵이 티칭 위치에서 옮겨진 거리 (m, 로봇 바닥 좌표). config 의 cup_transport.enabled 필요")
    ap.add_argument("--no-fallback", action="store_true", help="오류 시 자세 재생으로 넘어가지 않음")
    ap.add_argument("--time-scale", type=float, default=1.0, help=argparse.SUPPRESS)  # 시험용
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    log = logging.getLogger("dtra_teach")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    if not Path(args.bank).exists():
        log.error("등록 파일이 없습니다: %s  →  먼저  python -m vision.teach_dtra --port %s",
                  args.bank, args.port or "COM4")
        return 1
    bank = SkillBank.load(Path(args.bank))
    teach_cfg = load_teach_config()

    ensure_arm_on_path()
    from cup_arm import CupArm  # noqa: E402  (arm/ — 읽기만)

    arm = CupArm.from_config(args.port, slow=args.slow)
    if args.time_scale != 1.0:
        arm.cfg = {**arm.cfg, "speed": {k: int(v * args.time_scale) for k, v in arm.cfg["speed"].items()},
                   "wait": {k: v / args.time_scale for k, v in arm.cfg["wait"].items()}}

    rls = None
    if not args.no_adapt:
        r = teach_cfg["rls"]
        rls = JointBiasRLS(forget=r["forget"], gate_deg=r["gate_deg"], max_corr_deg=r["max_corr_deg"])
        if args.reset_adapt:
            DEFAULT_RLS.unlink(missing_ok=True)
        elif rls.load(DEFAULT_RLS, bank.digest):
            log.info("이전 온라인 보정값 불러옴 (%d회 기록)", rls.n_write)

    transport, dxy = None, (0.0, 0.0)
    if args.cup_offset is not None:
        tc = teach_cfg["cup_transport"]
        if not tc["enabled"]:
            log.error("cup_transport.enabled 가 false 입니다 (관절 영점·부호 실기 확인 전). --cup-offset 없이 실행하세요")
            arm.close()
            return 1
        transport = CupOffsetTransport(tc["joint_signs"], tc["joint_zero_deg"], tc["max_shift_m"])
        dxy = tuple(args.cup_offset)

    ex = DTRASkillExecutor(arm, bank, teach_cfg, rls=rls, transport=transport, cup_dxy=dxy,
                           slow=args.slow)  # 시험용 --time-scale 은 위에서 arm.cfg 속도·대기에 이미 반영
    ex.status_path = Path("robot_state/arm_status.json")   # 카메라 패널에 현재 단계·각도 표시
    ex.status_path.parent.mkdir(parents=True, exist_ok=True)
    steps = ORDER if args.step == "all" else [args.step]
    try:
        for i in range(args.count):
            if i > 0:
                input(f"[{i + 1}/{args.count}] 다음 컵을 놓고 Enter ")
            log.info("=== DTRA %s 시작 (%d/%d) ===", args.step, i + 1, args.count)
            for s in steps:
                try:
                    ex.run_skill(s)
                except KeyboardInterrupt:
                    raise
                except Exception as e:  # noqa: BLE001
                    if args.no_fallback:
                        raise
                    log.warning("DTRA '%s' 실패 (%s) → 자세 재생(arm/cup_arm.py)으로 대신합니다", s, e)
                    ex.stats.fallbacks.append(s)
                    getattr(arm, FALLBACK[s])()
            log.info("=== 완료 | 곡선 %d개, 최대 도착 오차 %.2f°, 폴백 %s, 보정 기록 %s ===",
                     ex.stats.segments, ex.stats.max_track_err_deg, ex.stats.fallbacks or "없음",
                     rls.n_write if rls else "끔")
    except KeyboardInterrupt:
        log.warning("Ctrl+C: 대기 자세로 돌아간 뒤 토크를 끕니다")
    finally:
        if rls is not None:
            rls.save(DEFAULT_RLS, bank.digest)
        ex.safe_stop()
        arm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
