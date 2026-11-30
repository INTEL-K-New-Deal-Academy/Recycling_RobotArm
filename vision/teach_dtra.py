"""1단계: 티칭 자세를 DTRA 스킬로 등록한다 (학습 없음, 1초 안에 끝남).

    python -m vision.teach_dtra --port COM4          # 빠진 자세만 그 자리에서 티칭 → 등록
    python -m vision.teach_dtra                      # 이미 저장된 arm/data/poses.json 으로 등록만
    python -m vision.teach_dtra --check              # 어떤 자세가 있고 없는지만 보기
    python -m vision.teach_dtra --port fake          # 팔 없이 연습 (가짜 자세, arm/data 는 건드리지 않음)

자세 저장은 arm 담당의 `arm/teach.py` 를 그대로 부른다 (토크 끄고 손으로 옮긴 뒤 Enter).
등록 결과: robot_state/memory/dtra_skills.npz (현장마다 다르므로 Git 에 올리지 않음).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

from vision.dtra_skills import (
    DEFAULT_BANK, DEFAULT_POSES, DEFAULT_RLS, FAKE_POSES, SkillBank, ensure_arm_on_path, load_taught_poses,
    load_teach_config, make_fake_poses, required_pose_names,
)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="티칭 자세 → DTRA 스킬 등록")
    ap.add_argument("--port", help='팔 포트 (COM4, /dev/ttyACM0). 주면 빠진 자세를 바로 티칭. "fake" = 연습')
    ap.add_argument("--poses", default=None, help=f"자세 파일 (기본 {DEFAULT_POSES})")
    ap.add_argument("--out", default=str(DEFAULT_BANK), help=f"등록 파일 (기본 {DEFAULT_BANK})")
    ap.add_argument("--check", action="store_true", help="자세 상태만 보고 끝")
    ap.add_argument("--reteach", nargs="*", default=None, metavar="자세",
                    help="이 자세들을 다시 티칭 (이름 없이 쓰면 전부)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    ensure_arm_on_path()
    from cup_arm import load_config  # noqa: E402  (arm/ — 읽기만)

    arm_cfg = load_config()
    teach_cfg = load_teach_config()
    need = required_pose_names(teach_cfg, arm_cfg)

    fake = (args.port or "").lower() == "fake"
    if fake and args.poses is None:
        poses_path = make_fake_poses(FAKE_POSES)
        print(f"[연습] 가상 팔용 가짜 자세를 {poses_path} 에 만들었습니다 (실물 값 아님).")
    else:
        poses_path = Path(args.poses) if args.poses else DEFAULT_POSES

    poses = load_taught_poses(poses_path)
    missing = [n for n in need if n not in poses]
    print(f"\n자세 {len(need) - len(missing)}/{len(need)} 개 준비됨 ({poses_path})")
    for n in need:
        print(f"  [{'O' if n in poses else ' '}] {n}")
    if args.check:
        return 0 if not missing else 1

    # 빠진 자세(또는 다시 하라고 한 자세)는 arm/teach.py 로 그 자리에서 저장
    redo = list(missing)
    if args.reteach is not None:
        redo = need if len(args.reteach) == 0 else [n for n in need if n in args.reteach or n in missing]
    if redo and not fake:
        if not args.port:
            print(f"\n아직 없는 자세: {redo}\n→ --port COM4 (또는 /dev/ttyACM0) 를 붙여 다시 실행하면 바로 티칭합니다.")
            return 1
        import teach  # noqa: E402  (arm/teach.py)

        print("\n티칭을 시작합니다. 팔을 손으로 받쳐 주세요 (토크가 꺼집니다).")
        for n in redo:
            rc = teach.main(["--port", args.port, "--only", n])
            if rc:
                return rc
        poses = load_taught_poses(poses_path)
        missing = [n for n in need if n not in poses]
        if missing:
            print(f"아직 없는 자세: {missing} — 다시 실행해 주세요.")
            return 1

    bank = SkillBank.register(poses, teach_cfg, arm_cfg, source=str(poses_path))
    out = bank.save(Path(args.out))
    # 자세가 바뀌었으면 이전 온라인 보정값은 의미가 없다 → 스냅백 (파일 지움)
    if DEFAULT_RLS.exists():
        DEFAULT_RLS.unlink()
    print(f"\n등록 완료: 자세 {len(bank.keyframes)}개, 스킬 {list(bank.skills)} → {out}  (지문 {bank.digest})")
    port_hint = args.port or "COM4"
    print(f"다음 단계:  python -m vision.run_dtra_arm --port {port_hint} --slow")
    return 0


if __name__ == "__main__":
    sys.exit(main())
