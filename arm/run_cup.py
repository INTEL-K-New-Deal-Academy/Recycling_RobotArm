"""컵 분리 동작을 실행한다. Ctrl+C 로 멈추면 대기 자세 → 토크 끄기 순서로 안전하게 멈춘다.

    python run_cup.py                    # config.yaml 의 port 로 컵 1개 처리
    python run_cup.py --port fake        # 가상 팔로 흐름만 확인
    python run_cup.py --port COM4 --slow # 처음 시험할 때: 모든 동작을 느리게
    python run_cup.py --step pour        # 한 단계만 (home, pick, lid, board, pour, drop)
    python run_cup.py --step pick,board  # 여러 단계를 이어서 (컵을 쥔 채로 다음 단계, #73)

config.yaml board.enabled 가 false 면 all 은 판자 통과를 건너뛴다. --step board 로 직접 고르면 시험용으로 실행한다.
    python run_cup.py --count 3          # 컵 3개 연속 (Enter 를 눌러 다음 컵)
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys

from cup_arm import CupArm

STEPS = {
    "home": CupArm.home,
    "pick": CupArm.pick_cup,
    "lid": CupArm.remove_lid,
    "board": CupArm.pass_board,
    "pour": CupArm.pour,
    "drop": CupArm.drop_cup,
    "all": CupArm.process_cup,
}

# 단계마다 쓰는 자세 (config.yaml poses 의 key). 실기에서는 고른 단계의 자세만 저장돼 있으면 된다.
# home 은 멈출 때(safe_stop) 항상 쓰므로 늘 필요하다
STEP_POSES = {
    "home": ["home"],
    "pick": ["approach_cup", "grip_cup", "lift_cup"],
    "lid": ["hook_ready", "hook_engage", "hook_pull", "hook_clear"],
    "board": ["board_start", "board_end"],
    "pour": ["pour_ready", "pour_tilt"],
    "drop": ["paper_bin"],
    "all": None,                      # 위 단계 전부
}
# config.yaml 에는 있지만 아직 어느 단계도 쓰지 않는 (제안) 자세 — 실기 실행 전에 저장돼 있지 않아도 된다
# look_cup·±2 cm 자세(#111)는 pick_offset 을 켰을 때만 pick 이 쓴다. 없으면 그때 pick 이 멈추며 알려 준다
PICK_OFFSET_POSES = ["look_cup"] + [f"{k}_{s}" for s in ("p2", "m2") for k in ("approach_cup", "grip_cup", "lift_cup")]
UNUSED_POSES = ["check_lid", "board_bypass"] + PICK_OFFSET_POSES


def parse_steps(text: str) -> list[str]:
    """'pick,board' → ['pick', 'board']. 단계 사이에는 대기 자세로 돌아가지 않고 그대로 이어간다"""
    steps = [s.strip() for s in text.split(",") if s.strip()]
    bad = [s for s in steps if s not in STEPS]
    if not steps or bad:
        raise argparse.ArgumentTypeError(
            f"모르는 단계: {', '.join(bad) or repr(text)}  (고를 수 있는 것: {', '.join(STEPS)})")
    if "all" in steps and len(steps) > 1:
        raise argparse.ArgumentTypeError("all 은 다른 단계와 같이 쓸 수 없습니다")
    return steps


def needed_poses(steps: list[str], use_board: bool = True) -> list[str]:
    """고른 단계에 필요한 자세 key. use_board=False 면 all 에서 판자 자세는 빼고 본다"""
    if "all" in steps:
        steps = [s for s in STEPS if s != "all" and (use_board or s != "board")]
    keys = ["home"]
    for s in steps:
        keys += [k for k in STEP_POSES[s] if k not in keys]
    return keys


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="컵 분리 로봇팔 실행")
    ap.add_argument("--port", help='포트 (기본: config.yaml). "fake" = 가상 팔')
    ap.add_argument("--slow", action="store_true", help="처음 시험하는 동작: 모두 느리게")
    ap.add_argument("--step", type=parse_steps, default=["all"],
                    help=f"실행할 단계. 쉼표로 이어서 여러 개 (예: pick,board). {', '.join(STEPS)} (기본: all)")
    ap.add_argument("--count", type=int, default=1, help="반복 횟수 (기본 1)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")
    log = logging.getLogger("arm")

    # kill 등 SIGTERM 도 Ctrl+C 와 같게 처리
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    arm = CupArm.from_config(args.port, slow=args.slow)
    missing = arm.missing_poses(needed_poses(args.step, use_board=arm.use_board))
    if missing and not arm.is_fake:
        log.error("아직 저장하지 않은 자세가 있습니다: %s  →  python teach.py 로 먼저 저장하세요", missing)
        arm.bot.torque(False)
        arm.close()
        return 1

    try:
        for i in range(args.count):
            if i > 0:
                input(f"[{i + 1}/{args.count}] 다음 컵을 놓고 Enter ")
            for step in args.step:
                log.info("=== %s 시작 (%d/%d) ===", step, i + 1, args.count)
                STEPS[step](arm)
                log.info("=== %s 완료 ===", step)
    except KeyboardInterrupt:
        log.warning("Ctrl+C: 대기 자세로 돌아간 뒤 토크를 끕니다")
    finally:
        arm.safe_stop()
        arm.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
