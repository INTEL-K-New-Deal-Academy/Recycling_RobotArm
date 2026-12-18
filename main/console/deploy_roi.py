"""CAM 1 컵 판별 구역(ROI)을 저장소 기본값으로 옮긴다 — 현장 구역 파일이 없는 콘솔이 이 값을 쓴다 (#164).

    python -m main.console.deploy_roi               # CAM 1 카메라 번호는 vision/config.yaml
    python -m main.console.deploy_roi --camera 2    # 구역을 지정할 때 쓴 카메라 번호를 직접 지정

판별 구역은 CAM 1 비전 패널(start_cam_panel.bat)에서 정하면 robot_state/roi_cam<N>.json(.gitignore)에만 저장된다.
그래서 다른 노트북·Pi 에서 콘솔을 처음 켜면 구역이 없어 화면 전체를 보고, 배경(팔·전원장치·벨트)을 컵으로
잘못 볼 수 있었다 (#142). 팔 자세·동작처럼 판별 구역도 우리가 정한 값을 저장소에 넣어 두고 기본으로 쓴다.
  - robot_state/roi_cam<N>.json  → main/console/cam1_default/cup_roi.json
새 사용자는 타겟 컵·기타 쓰레기 사진만 등록하면 된다. 현장에서 구역을 새로 지정하면 그 값이 기본값보다 우선한다.
뚜껑 확인 구역은 deploy_lid.py 가 따로 옮긴다. 시연 배치(CAM 1 위치)가 바뀌면 다시 지정하고 다시 옮긴다.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEPLOY_DIR = Path(__file__).resolve().parent / "cam1_default"
DEPLOY_ROI = DEPLOY_DIR / "cup_roi.json"


def _cam1_index() -> int:
    from vision.vision_client import load_runtime_config
    return int(load_runtime_config().get("cam1", {}).get("camera", 2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CAM 1 컵 판별 구역을 저장소(main/console/cam1_default/)로 복사")
    ap.add_argument("--camera", type=int, default=None, help="구역을 지정할 때 쓴 CAM 1 번호 (기본 vision/config.yaml)")
    args = ap.parse_args(argv)
    cam = args.camera if args.camera is not None else _cam1_index()
    src = ROOT / "robot_state" / f"roi_cam{cam}.json"
    if not src.exists():
        print(f"카메라 {cam}번의 판별 구역 파일이 없습니다: {src}\n"
              "CAM 1 비전 패널에서 판별 구역을 먼저 정하거나 --camera 로 번호를 맞춰 주세요.")
        return 1
    try:
        from vision.roi import normalize
        roi = normalize(json.loads(src.read_text(encoding="utf-8"))["roi"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"구역 파일 형식이 맞지 않습니다: {src} ({e})")
        return 1
    if roi is None:
        print(f"구역이 비어 있습니다: {src}")
        return 1
    DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
    DEPLOY_ROI.write_text(json.dumps({"roi": [round(v, 4) for v in roi], "camera": cam,
                                      "deployed_at": datetime.now().isoformat(timespec="seconds")},
                                     ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    x0, y0, x1, y1 = roi
    print(f"복사했습니다 (카메라 {cam}번 구역: 가로 {x0:.0%}~{x1:.0%}, 세로 {y0:.0%}~{y1:.0%})")
    print(f"  {DEPLOY_ROI.relative_to(ROOT)}")
    print("커밋·PR 로 올리면 구역 파일이 없는 다른 노트북·Pi 의 콘솔도 이 구역을 씁니다.")
    print("주의: 구역이 바뀌면 판별기 입력이 달라지므로, 이미 등록한 컵은 다시 등록해야 할 수 있습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
