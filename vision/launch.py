"""비전 표준 런처 — `vision/config.yaml` 의 `vision_runtime` 값을 읽어 패널·등록·상태확인을 실행한다.

실행 스크립트나 터미널에서 이 모듈만 호출하므로, 카메라 번호·포트·뱅크 경로가 바뀌어도
`vision/config.yaml` 한 곳만 수정하면 모든 실행 파일에 자동 반영된다.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from vision.vision_client import VISION_CONFIG, load_runtime_config


def build_panel_cmd(role: str, config_path: Path = VISION_CONFIG) -> List[str]:
    rt = load_runtime_config(config_path)
    sec = rt[role]
    cmd = [
        sys.executable,
        "-m",
        "vision.cam_panel",
        "--role",
        str(role),
        "--camera",
        str(sec["camera"]),
        "--host",
        str(rt.get("host", "127.0.0.1")),
        "--port",
        str(sec["port"]),
        "--width",
        str(sec.get("width", rt.get("width", 640))),
        "--height",
        str(sec.get("height", rt.get("height", 480))),
        "--fps",
        str(sec.get("fps", rt.get("fps", 30))),
        "--bank",
        str(sec["bank"]),
    ]
    if bool(sec.get("bg_free", False)):
        cmd.append("--bg-free")
    if bool(sec.get("pause_on_arm_move", role == "arm_cam")):
        cmd.append("--pause-on-arm-move")
    return cmd


def build_dual_panel_cmds(config_path: Path = VISION_CONFIG) -> List[List[str]]:
    """CAM 1(:8765) + 암캠(:8766) 두 패널을 동시에 띄우는 표준 명령 목록을 반환한다."""
    return [
        build_panel_cmd("cam1", config_path=config_path),
        build_panel_cmd("arm_cam", config_path=config_path),
    ]


def build_enroll_cmds(role: str, mode: str, config_path: Path = VISION_CONFIG) -> List[List[str]]:
    rt = load_runtime_config(config_path)
    sec = rt[role]
    shots = str(rt.get("shots", 4))
    base = [
        sys.executable,
        "-m",
        "vision.enroll_cups",
        "--side",
        str(sec["camera"]),
        "--out",
        str(sec["bank"]),
    ]
    if mode == "paper":
        return [
            base + ["--shots", shots, "--only", "paper_cup_with_lid"],
            base + ["--shots", shots, "--only", "paper_cup_no_lid"],
        ]
    if mode == "all":
        return [base + ["--shots", shots]]
    if mode == "negative":
        return [base + ["--shots", "3", "--negative"]]
    if mode == "test":
        return [base + ["--test"]]
    raise ValueError(f"알 수 없는 등록 모드: {mode!r}")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="비전 표준 런처 (vision/config.yaml 기반)")
    ap.add_argument("action", choices=("panel", "dual", "enroll", "enroll-menu", "watch"))
    ap.add_argument("--role", choices=("cam1", "arm_cam"), default="cam1")
    ap.add_argument("--mode", choices=("paper", "all", "negative", "test"), default="paper")
    args = ap.parse_args(argv)

    if args.action == "dual":
        print("[CAM 1 + 암캠] 듀얼 실시간 비전 패널을 동시에 시작합니다 (설정: vision/config.yaml)")
        print("종료하려면 Ctrl+C 를 누르세요.\n")
        cmds = build_dual_panel_cmds()
        procs = []
        try:
            import time

            for idx, c in enumerate(cmds):
                if idx > 0:
                    # Windows DirectShow / 공용 USB 허브 동시 오픈 충돌 방지용 시차 기동
                    time.sleep(1.5)
                print("실행:", " ".join(c))
                procs.append(subprocess.Popen(c))
            while all(p.poll() is None for p in procs):
                time.sleep(0.3)
            return next((p.returncode for p in procs if p.returncode not in (None, 0)), 0)
        except KeyboardInterrupt:
            return 0
        finally:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            for p in procs:
                try:
                    p.wait(timeout=3.0)
                except Exception:  # noqa: BLE001
                    p.kill()

    label = "CAM 1" if args.role == "cam1" else "암캠"
    if args.action == "panel":
        print(f"[{label}] 실시간 비전 패널 + HTTP GET /cup 서버를 시작합니다 (설정: vision/config.yaml)")
        print("종료하려면 Ctrl+C 를 누르세요.\n")
        cmd = build_panel_cmd(args.role)
        print("실행:", " ".join(cmd))
        return subprocess.call(cmd)
    if args.action == "enroll-menu":
        print("============================================================")
        print(f"  [{label}] 컵 / 이물질 등록 (설정: vision/config.yaml)")
        print("  * 주의: 먼저 패널 창을 닫고(Ctrl+C) 실행하세요.")
        print("============================================================")
        print("  1. 종이컵 2종 등록 (뚜껑+빨대 O / 뚜껑 X) [권장]")
        print("  2. 컵 전체 4종 등록 (종이컵 2종 + 투명컵 2종)")
        print("  3. 이물질(컵 아님) 추가 등록 (--negative)")
        print("  4. 등록된 기억 실시간 확인 (--test)")
        print("============================================================")
        sel = input("번호를 입력하세요 (1~4, 기본 1): ").strip() or "1"
        mode_map = {"1": "paper", "2": "all", "3": "negative", "4": "test"}
        if sel not in mode_map:
            print(f"잘못된 번호입니다: {sel!r}")
            return 1
        args.mode = mode_map[sel]
        args.action = "enroll"
    if args.action == "enroll":
        for cmd in build_enroll_cmds(args.role, args.mode):
            print("\n실행:", " ".join(cmd))
            rc = subprocess.call(cmd)
            if rc != 0:
                return rc
        return 0
    print(f"[{label}] HTTP GET /cup (평탄 12키) 실시간 상태 확인 (끝내려면 Ctrl+C)\n")
    cmd = [sys.executable, "-m", "vision.vision_client", "--role", args.role, "--watch"]
    print("실행:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
