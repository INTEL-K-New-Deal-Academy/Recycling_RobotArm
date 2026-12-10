"""캠 패널에서 학습한 뚜껑 확인(CAM 1 보조 구역) 내용을 저장소로 옮긴다 — 사용자 콘솔이 이 파일을 쓴다 (#134).

    python -m main.console.deploy_lid               # CAM 1 카메라 번호는 vision/config.yaml
    python -m main.console.deploy_lid --camera 2    # 학습할 때 쓴 카메라 번호를 직접 지정

개발자가 캠 패널(:8765, `python -m vision.launch panel --role cam1`)에서 「뚜껑 확인 구역 지정」과
[닫힘 / 해제됨 / 빈 구역] 학습을 하면 robot_state/(.gitignore)에만 저장된다. 이 스크립트가 그 두 파일을
main/console/lid_default/ 로 복사하고, 커밋·PR 을 거쳐 다른 노트북의 콘솔에도 같은 학습 내용이 들어간다.
  - robot_state/memory/check_lid_bank.npz      → lid_default/check_lid_bank.npz
  - robot_state/roi_cam<N>_check_lid.json      → lid_default/check_lid_roi.json
메인 컵 인식(cup_bank.npz)은 사용자가 콘솔에서 등록하는 기능이라 옮기지 않는다.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SRC_BANK = ROOT / "robot_state" / "memory" / "check_lid_bank.npz"
DEPLOY_DIR = Path(__file__).resolve().parent / "lid_default"
DEPLOY_BANK = DEPLOY_DIR / "check_lid_bank.npz"
DEPLOY_ROI = DEPLOY_DIR / "check_lid_roi.json"


def _cam1_index() -> int:
    from vision.vision_client import load_runtime_config
    return int(load_runtime_config().get("cam1", {}).get("camera", 2))


def _bank_summary(path: Path) -> str:
    import numpy as np
    d = np.load(path, allow_pickle=True)
    parts = [f"{k[len('samples_'):]} {d[k].shape[0]}장" for k in d.files if k.startswith("samples_")]
    return ", ".join(parts) or "샘플 없음"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="뚜껑 확인 학습 내용을 저장소(main/console/lid_default/)로 복사")
    ap.add_argument("--camera", type=int, default=None, help="학습할 때 쓴 CAM 1 번호 (기본 vision/config.yaml)")
    args = ap.parse_args(argv)
    cam = args.camera if args.camera is not None else _cam1_index()
    src_roi = ROOT / "robot_state" / f"roi_cam{cam}_check_lid.json"

    if not SRC_BANK.exists():
        print(f"학습 파일이 없습니다: {SRC_BANK}\n캠 패널에서 [닫힘 / 해제됨 / 빈 구역]을 먼저 학습해 주세요.")
        return 1
    if not src_roi.exists():
        print(f"카메라 {cam}번의 뚜껑 확인 구역 파일이 없습니다: {src_roi}\n"
              "캠 패널에서 「뚜껑 확인 구역 지정」을 하거나 --camera 로 번호를 맞춰 주세요.")
        return 1
    roi = json.loads(src_roi.read_text(encoding="utf-8")).get("roi")
    if not (isinstance(roi, list) and len(roi) == 4):
        print(f"구역 파일 형식이 맞지 않습니다: {src_roi}")
        return 1

    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC_BANK, DEPLOY_BANK)
    DEPLOY_ROI.write_text(json.dumps({"roi": roi, "camera": cam,
                                      "deployed_at": datetime.now().isoformat(timespec="seconds")},
                                     ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"복사했습니다 ({_bank_summary(DEPLOY_BANK)}, 카메라 {cam}번 구역)")
    print(f"  {DEPLOY_BANK.relative_to(ROOT)}\n  {DEPLOY_ROI.relative_to(ROOT)}")
    print("커밋·PR 로 올리면 다른 노트북의 콘솔에도 반영됩니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
