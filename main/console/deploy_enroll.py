"""현장 등록(타겟 컵·기타 쓰레기 사진)을 저장소 기본 등록으로 옮긴다 (#176).

    python -m main.console.deploy_enroll --list            # 현장 등록과 지금 기본 등록 보기 (바꾸지 않음)
    python -m main.console.deploy_enroll                   # 현장 등록 전부를 기본 등록으로 (기존 기본 등록은 바뀜)
    python -m main.console.deploy_enroll --kind other      # 기타 쓰레기만 바꾸고 기본 타겟 컵은 그대로
    python -m main.console.deploy_enroll --kind target     # 타겟 컵만 바꾸고 기본 기타 쓰레기는 그대로

#152 실험에서 기타 쓰레기를 등록하지 않고 돌리자 캔을 컵으로 보고 집었다. 판별기는 등록한 기타 쓰레기가 있어야
"컵보다 이쪽에 더 가깝다"는 반례 비교를 한다. 사용자가 쓰레기를 일일이 등록할 리 없으니, 팀이 시연 배치에서
캔·페트병·상자·손 등을 한 번 찍어 저장소에 넣어 두고 콘솔이 현장 등록과 합쳐 쓴다.
  - robot_state/console/registry.json + images/  →  main/console/cam1_default/enroll/
기본 등록은 콘솔에서 바꿀 수 없다. 콘솔을 다시 켜면 바뀐 기본 등록을 스스로 비전에 반영한다.
사진은 지금 판별 구역(cam1_default/cup_roi.json) 기준이다. 구역·CAM 1 위치·조명이 바뀌면 다시 찍고 다시 옮긴다.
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

from main.console.store import DEFAULT_DIR, KINDS, DefaultSet  # noqa: E402

SITE_DIR = ROOT / "robot_state" / "console"
CUP_ROI_DEFAULT = Path(__file__).resolve().parent / "cam1_default" / "cup_roi.json"
KIND_KO = {"target": "타겟 컵", "other": "기타 쓰레기"}


def _site_targets(site_dir: Path) -> list[dict]:
    path = site_dir / "registry.json"
    if not path.exists():
        return []
    d = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for t in d.get("targets") or []:
        imgs = [i for i in t.get("images") or [] if (site_dir / "images" / t["id"] / i["file"]).exists()]
        if imgs and t.get("kind") in KINDS:
            out.append({"id": t["id"], "name": t["name"], "kind": t["kind"],
                        "images": [{"file": i["file"], "lid": None if t["kind"] == "other" else i.get("lid")}
                                   for i in imgs]})
    return out


def _show(title: str, targets: list[dict]) -> None:
    print(title)
    if not targets:
        print("  (없음)")
    for t in targets:
        lid = ""
        if t["kind"] == "target":
            yes = sum(1 for i in t["images"] if i["lid"] is True)
            no = sum(1 for i in t["images"] if i["lid"] is False)
            lid = f" (뚜껑 있음 {yes} · 없음 {no})"
        print(f"  - [{KIND_KO[t['kind']]}] {t['name']}: 사진 {len(t['images'])}장{lid}")


def deploy(kinds: tuple[str, ...], site_dir: Path = SITE_DIR, dest: Path = DEFAULT_DIR,
           roi_file: Path = CUP_ROI_DEFAULT) -> list[dict]:
    """kinds 에 든 종류는 현장 등록으로 바꾸고, 나머지 종류의 기본 등록은 그대로 둔다. 새 기본 등록 목록을 돌려준다"""
    site = [t for t in _site_targets(site_dir) if t["kind"] in kinds]
    keep = [{k: t[k] for k in ("id", "name", "kind", "images")}
            for t in DefaultSet(dest).targets if t["kind"] not in kinds]
    targets = keep + site
    img_root = dest / "images"
    img_root.mkdir(parents=True, exist_ok=True)
    for t in site:                                   # 사진 복사 (같은 대상은 새로 덮어씀)
        folder = img_root / t["id"]
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for i in t["images"]:
            shutil.copy2(site_dir / "images" / t["id"] / i["file"], folder / i["file"])
    used = {t["id"] for t in targets}
    for folder in img_root.iterdir():                # 기본 등록에서 빠진 대상의 사진 정리
        if folder.is_dir() and folder.name not in used:
            shutil.rmtree(folder)
    roi = None
    try:
        roi = json.loads(roi_file.read_text(encoding="utf-8")).get("roi")
    except (OSError, ValueError):
        pass
    (dest / "registry.json").write_text(json.dumps(
        {"deployed_at": datetime.now().isoformat(timespec="seconds"), "roi": roi, "targets": targets},
        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return targets


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="현장 등록 사진을 저장소 기본 등록(main/console/cam1_default/enroll/)으로 복사")
    ap.add_argument("--kind", choices=KINDS, action="append",
                    help="이 종류만 바꿈 (여러 번 쓸 수 있음). 없으면 타겟 컵·기타 쓰레기 둘 다")
    ap.add_argument("--list", action="store_true", help="현장 등록과 기본 등록을 보여 주기만 함")
    ap.add_argument("--from", dest="src", type=Path, default=SITE_DIR,
                    help="이 폴더(registry.json + images/)에서 옮김. 다른 노트북에서 받은 등록을 넣을 때. 기본: robot_state/console")
    args = ap.parse_args(argv)
    src = args.src.resolve()
    site = _site_targets(src)
    if args.list:
        _show(f"현장 등록 ({src})", site)
        _show(f"기본 등록 ({DEFAULT_DIR.relative_to(ROOT)})", DefaultSet().targets)
        return 0
    kinds = tuple(args.kind or KINDS)
    if not any(t["kind"] in kinds for t in site):
        print("옮길 현장 등록이 없습니다. 콘솔에서 먼저 등록하고 사진을 찍어 주세요.")
        return 1
    if not CUP_ROI_DEFAULT.exists():
        print("주의: 판별 구역 기본값(cam1_default/cup_roi.json)이 없습니다. deploy_roi.py 로 먼저 옮기는 것을 권합니다.")
    targets = deploy(kinds, site_dir=src)
    _show("기본 등록을 바꿨습니다", targets)
    size = sum(f.stat().st_size for f in (DEFAULT_DIR / "images").rglob("*.jpg"))
    print(f"  {DEFAULT_DIR.relative_to(ROOT)} (사진 {size / 1024:.0f} KB)")
    print("커밋·PR 로 올리면 다른 노트북·Pi 의 콘솔도 이 등록을 기본으로 씁니다 (콘솔을 다시 켜면 스스로 반영).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
