"""컵 등록 도구 — 현장에서 컵을 보여 주고 Enter만 누르면 된다 (학습·GPU 없음).

`arm/teach.py`처럼 화면 안내를 따라 Enter를 누르는 방식이다.

    # 1) 실제 카메라로 등록 (옆 카메라 0번, 위 카메라 2번 예시)
    python -m vision.enroll_cups --side 0 --top 2

    # 2) 등록한 기억으로 바로 확인 (컵을 올리면 1초마다 판별 결과 출력, Ctrl+C로 종료)
    python -m vision.enroll_cups --side 0 --top 2 --test

    # 3) 한 종류만 다시 등록 (예: 투명컵 뚜껑 있음)
    python -m vision.enroll_cups --side 0 --top 2 --only clear_pet_with_lid

    # 4) "컵 아님" 예시 추가 등록 (컵 홀더, 종이 상자, 손 등 → OTHER_TRASH 강화)
    python -m vision.enroll_cups --side 0 --negative
    python -m vision.enroll_cups --side 0 --only not_cup_holder
    python -m vision.enroll_cups --side 0 --negative custom_tray

    # 카메라 없이 흐름만 연습
    python -m vision.enroll_cups --fake

순서
  1. 벨트를 비우고(가능하면 벨트 가동 상태 + 웹캠 AE/AWB 고정) Enter  -> 빈 벨트 평균·잡음 분산을 기억한다(배경).
  2. 컵 종류마다 정면·측면·후면 등 각도를 돌려가며 Enter (멀티 프로토타입으로 개별 보관).
  3. 필요 시 --negative 로 컵 홀더·상자·손 같은 "컵 아님(is_cup=False)" 예시를 추가 등록할 수 있다.
  4. 기억 파일 저장: 기본 `robot_state/memory/cup_bank.npz` (현장마다 다른 파일, Git에 올리지 않음).
주의: 기존 `vision/weights/dtra_bank.npz`에는 저장하지 않는다(보존 파일).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from vision.camera import CameraSource, FakeCameraSource, OpenCVCameraSource
from vision.cup_classifier import Stage0CupClassifier

# (이름, 안내 문구, cup_type, 투명, 뚜껑)
CUP_CLASSES: List[Tuple[str, str, str, bool, bool]] = [
    ("paper_cup_with_lid", "종이컵 + 뚜껑", "paper_cup", False, True),
    ("paper_cup_no_lid", "종이컵 (뚜껑 없음)", "paper_cup", False, False),
    ("clear_pet_with_lid", "투명컵 + 뚜껑", "clear_pet", True, True),
    ("clear_pet_no_lid", "투명컵 (뚜껑 없음)", "clear_pet", True, False),
]
# (이름, 안내 문구, cup_type, 투명, 뚜껑) — 모두 is_cup=False (OTHER_TRASH)
NEGATIVE_CLASSES: List[Tuple[str, str, str, bool, Optional[bool]]] = [
    ("not_cup_holder", "컵 홀더만 (컵 아님)", "OTHER_TRASH", False, None),
    ("not_cup_box", "종이 상자/팝콘통 (컵 아님)", "OTHER_TRASH", False, None),
    ("not_cup_hand", "손/기타 이물질 (컵 아님)", "OTHER_TRASH", False, None),
]
DEFAULT_OUT = Path("robot_state/memory/cup_bank.npz")


def _open(index: Optional[int], fake: bool, width: int, height: int) -> Optional[CameraSource]:
    if fake:
        return FakeCameraSource(mode="empty", width=width, height=height)
    if index is None:
        return None
    return OpenCVCameraSource(index=index, width=width, height=height)


def _grab_rgb(cam: Optional[CameraSource], n_avg: int = 5) -> Optional[np.ndarray]:
    """Average a few frames (less sensor noise) and return RGB uint8."""
    if cam is None:
        return None
    frames = []
    for _ in range(max(1, n_avg) + 3):  # first frames after a pause are often stale
        ok, f = cam.read()
        if ok and f is not None:
            frames.append(f.astype(np.float32))
    if not frames:
        raise RuntimeError("카메라에서 화면을 읽지 못했습니다. 연결과 --side/--top 번호를 확인하세요.")
    bgr = np.mean(frames[-n_avg:], axis=0).astype(np.uint8)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _grab_rgb_burst(cam: Optional[CameraSource], n_frames: int = 12) -> Optional[List[np.ndarray]]:
    """Collect a burst of raw RGB uint8 frames so reset_background() can measure per-pixel flicker std."""
    if cam is None:
        return None
    frames: List[np.ndarray] = []
    for _ in range(max(2, n_frames) + 3):
        ok, f = cam.read()
        if ok and f is not None:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    if not frames:
        raise RuntimeError("카메라에서 화면을 읽지 못했습니다. 연결과 --side/--top 번호를 확인하세요.")
    return frames[-n_frames:]


def _wait(msg: str) -> None:
    input(f"\n>> {msg}  [Enter] ")


def _fake_cup(cam: Optional[CameraSource], kind: str) -> None:
    if isinstance(cam, FakeCameraSource):
        cam.mode = kind


_RESERVED_NAMES = {"EMPTY", "OTHER_TRASH", "UNKNOWN"}
_CUP_NAMES = {c[0] for c in CUP_CLASSES}


def _resolve_targets(args: argparse.Namespace) -> List[Tuple[str, str, str, bool, bool, Optional[bool]]]:
    """Return list of (name, desc, cup_type, is_cup, transparent, has_lid)."""
    if getattr(args, "shots", 1) < 1:
        raise ValueError("--shots 는 1 이상이어야 합니다.")
    if getattr(args, "only", None) and getattr(args, "negative", None) is not None:
        raise ValueError("--only 와 --negative 는 동시에 사용할 수 없습니다.")
    if getattr(args, "negative", None) is not None:
        if args.negative == "__all__":
            return [(n, d, ct, False, tr, lid) for n, d, ct, tr, lid in NEGATIVE_CLASSES]
        for n, d, ct, tr, lid in NEGATIVE_CLASSES:
            if n == args.negative:
                return [(n, d, ct, False, tr, lid)]
        custom = str(args.negative).strip()
        if not custom or custom.upper() in _RESERVED_NAMES or custom in _CUP_NAMES:
            raise ValueError(
                f"잘못된 --negative 이름입니다: {args.negative!r} "
                "(빈 문자열, 예약어 EMPTY/OTHER_TRASH/UNKNOWN, 기존 컵 이름은 사용할 수 없습니다)."
            )
        return [(custom, f"{custom} (컵 아님)", "OTHER_TRASH", False, False, None)]
    if args.only:
        for n, d, ct, tr, lid in CUP_CLASSES:
            if n == args.only:
                return [(n, d, ct, True, tr, lid)]
        for n, d, ct, tr, lid in NEGATIVE_CLASSES:
            if n == args.only:
                return [(n, d, ct, False, tr, lid)]
    return [(n, d, ct, True, tr, lid) for n, d, ct, tr, lid in CUP_CLASSES]


def enroll(args: argparse.Namespace, side: CameraSource, top: Optional[CameraSource]) -> int:
    targets = _resolve_targets(args)
    clf = Stage0CupClassifier()
    out = Path(args.out)
    partial_update = bool(args.only or getattr(args, "negative", None) is not None)
    if partial_update and out.exists():
        try:
            clf.load_bank(out)  # 나머지 종류는 그대로 두고 선택한 슬롯만 추가/교체
        except ValueError as e:
            print(f"!! 기존 기억 파일과 형식이 다릅니다: {e}")
            print("   -> --only / --negative 없이 컵을 처음부터 새로 등록해 주세요.")
            return 1
    print(f"망막 엔진: {clf.backend}  /  저장 위치: {out}")

    _fake_cup(side, "empty")
    _fake_cup(top, "empty")
    _wait("벨트 위를 비우고(가능하면 벨트 가동 + 웹캠 AE/AWB 고정), 팔은 대기 자세로 두세요")
    clf.reset_background(_grab_rgb_burst(side, 12), _grab_rgb_burst(top, 12))
    print("   빈 벨트 평균과 픽셀별 흔들림(노출·진동) 분산을 기억했습니다.")

    replace_slot = bool(args.only)
    for name, desc, cup_type, is_cup, transparent, lid in targets:
        sides, tops = [], []
        for k in range(args.shots):
            fake_mode = "other_trash" if not is_cup else ("cup_with_lid" if lid else "cup_no_lid")
            _fake_cup(side, fake_mode)
            _fake_cup(top, fake_mode)
            where = "픽업 자리에" if k == 0 else "각도를 돌리거나(정면·측면·후면) 조금(2~3 cm) 옮겨서"
            _wait(f"[{desc}] {where} 놓으세요 ({k + 1}/{args.shots})")
            sides.append(_grab_rgb(side))
            t = _grab_rgb(top)
            if t is not None:
                tops.append(t)
        try:
            r = clf.enroll_class(
                name,
                sides,
                tops if top is not None else None,
                cup_type=cup_type,
                is_cup=is_cup,
                is_transparent=transparent,
                has_lid=lid,
                replace=replace_slot,
            )
        except (RuntimeError, ValueError) as e:
            print(f"   !! {desc} 등록 실패: {e}\n   -> 물체가 화면 안에 보이는지, 배경을 찍을 때 벨트가 비어 있었는지 확인하세요.")
            return 1
        kind_tag = "컵" if is_cup else "컵 아님(OTHER_TRASH)"
        print(f"   {desc} [{kind_tag}] 등록 완료 (프로토타입 {r.get('num_samples')}개, 자기 유사도 {r.get('self_sim')})")
        _fake_cup(side, "empty")
        _fake_cup(top, "empty")
        _wait("물체를 치우세요")

    saved = clf.save_bank(out)
    print(f"\n저장했습니다: {saved}  ({saved.stat().st_size / 1024:.1f} KB)")
    print("확인: python -m vision.enroll_cups " + _cam_args(args) + " --test")
    return 0


def test(args: argparse.Namespace, side: CameraSource, top: Optional[CameraSource]) -> int:
    out = Path(args.out)
    if not out.exists():
        print(f"기억 파일이 없습니다: {out}. 먼저 등록하세요.")
        return 1
    clf = Stage0CupClassifier()
    try:
        clf.load_bank(out)
    except ValueError as e:
        print(f"!! {e}")
        return 1
    _wait("벨트 위를 비우세요 (빈 화면 평균·잡음 분산을 다시 찍습니다)")
    clf.reset_background(_grab_rgb_burst(side, 12), _grab_rgb_burst(top, 12))
    print("컵이나 이물질을 올려 보세요. 1초마다 결과를 출력합니다. 끝내려면 Ctrl+C")
    try:
        while True:
            r = clf.predict(_grab_rgb(side, 1), _grab_rgb(top, 1))
            lid = "-" if r.has_lid is None else ("뚜껑 O" if r.has_lid else "뚜껑 X")
            print(
                f"  {r.status:22s} {r.cup_type:11s} {lid:6s} "
                f"확신 {r.confidence:.2f}  u={r.u_geom:.2f} m={r.margin:.2f}  {r.latency_ms:.1f} ms"
            )
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n종료")
    return 0


def _cam_args(args: argparse.Namespace) -> str:
    if args.fake:
        return "--fake"
    s = f"--side {args.side}"
    return s + (f" --top {args.top}" if args.top is not None else "")


def build_parser() -> argparse.ArgumentParser:
    all_choices = [c[0] for c in CUP_CLASSES] + [c[0] for c in NEGATIVE_CLASSES]
    ap = argparse.ArgumentParser(description="컵 및 비컵(OTHER_TRASH) 등록 도구 (Enter 방식, 학습 없음)")
    ap.add_argument("--side", type=int, default=0, help="옆(주) 카메라 번호 (기본 0)")
    ap.add_argument("--top", type=int, default=None, help="위 카메라 번호 (없으면 생략)")
    ap.add_argument("--fake", action="store_true", help="카메라 없이 흐름만 연습")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help=f"기억 파일 (기본 {DEFAULT_OUT})")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--only", choices=all_choices, help="이 종류 하나만 교체/다시 등록 (컵 또는 not_cup_*)")
    grp.add_argument(
        "--negative",
        nargs="?",
        const="__all__",
        default=None,
        metavar="NAME",
        help="컵 아님(is_cup=False) 예시 추가 등록 (이름 생략 시 컵홀더·상자·손 3종, 이름 지정 시 사용자 슬롯)",
    )
    ap.add_argument("--shots", type=int, default=2, help="종류마다 보여 줄 횟수 (기본 2, 다각도 4~6회 권장)")
    ap.add_argument("--test", action="store_true", help="등록한 기억으로 실시간 확인")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--no-roi", action="store_true", help="패널에서 지정한 판별 구역을 쓰지 않고 화면 전체로")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)

    side = _open(args.side, args.fake, args.width, args.height)
    if side is not None and not args.fake and not args.no_roi:
        from vision.roi import RoiCamera, load_roi, roi_path

        roi = load_roi(args.side)
        if roi is not None:
            side = RoiCamera(side, roi)
            print(f"판별 구역 사용: {roi_path(args.side)} (패널에서 바꾸면 다시 등록하세요)")
    top = _open(args.top, args.fake, args.width, args.height) if (args.top is not None or args.fake) else None
    try:
        return test(args, side, top) if args.test else enroll(args, side, top)
    finally:
        for c in (side, top):
            if c is not None:
                c.release()


if __name__ == "__main__":
    sys.exit(main())
