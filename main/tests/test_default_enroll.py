"""저장소 기본 등록 시험 (#176) — 카메라·비전 없이 임시 폴더로 확인한다.

    .venv/Scripts/python.exe -m pytest main/tests -q
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from main.console import deploy_enroll  # noqa: E402
from main.console.store import DefaultSet, Store, StoreError, has_cup  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0fake-jpeg"


def write_defaults(root: Path, targets: list[dict], stamp: str = "2026-12-15T10:00:00") -> Path:
    for t in targets:
        for i in t["images"]:
            (root / "images" / t["id"]).mkdir(parents=True, exist_ok=True)
            (root / "images" / t["id"] / i["file"]).write_bytes(JPEG)
    (root / "registry.json").write_text(json.dumps({"deployed_at": stamp, "roi": [0.1, 0.2, 0.5, 0.8],
                                                    "targets": targets}), encoding="utf-8")
    return root


CAN = {"id": "can00001", "name": "캔", "kind": "other", "images": [{"file": "aaaaaa000001.jpg", "lid": True}]}
CUP = {"id": "cup00001", "name": "시연 컵", "kind": "target",
       "images": [{"file": "bbbbbb000001.jpg", "lid": True}, {"file": "bbbbbb000002.jpg", "lid": False}]}


@pytest.fixture
def defaults(tmp_path):
    return DefaultSet(write_defaults(tmp_path / "enroll", [CAN, CUP]))


def test_default_set_reads_valid_targets(tmp_path):
    bad_id = {"id": "BAD/../x", "name": "x", "kind": "other", "images": [{"file": "cccccc000001.jpg"}]}
    no_img = {"id": "noimg001", "name": "사진 없음", "kind": "other", "images": [{"file": "dddddd000001.jpg"}]}
    root = write_defaults(tmp_path / "enroll", [CAN, CUP])
    reg = json.loads((root / "registry.json").read_text(encoding="utf-8"))
    reg["targets"] += [bad_id, no_img]           # no_img 는 사진 파일이 없다
    (root / "registry.json").write_text(json.dumps(reg), encoding="utf-8")
    d = DefaultSet(root)
    assert [t["id"] for t in d.targets] == ["can00001", "cup00001"]
    assert d.targets[0]["images"][0]["lid"] is None          # 기타 쓰레기는 뚜껑 표시를 쓰지 않는다
    assert all(t["default"] for t in d.targets)
    assert d.stamp == "2026-12-15T10:00:00" and d.roi == [0.1, 0.2, 0.5, 0.8]


def test_no_default_folder(tmp_path):
    d = DefaultSet(tmp_path / "없음")
    assert d.targets == [] and d.stamp == "" and not d.error


def test_store_merges_defaults(tmp_path, defaults):
    s = Store(tmp_path / "site", defaults)
    snap = s.snapshot()
    assert snap["targets"] == [] and [t["id"] for t in snap["defaults"]] == ["can00001", "cup00001"]
    assert has_cup(s.all_targets(snap))                      # 현장 등록 없이도 운전할 수 있다
    assert s.names()["can00001"] == {"name": "기타 쓰레기", "kind": "other"}   # 기본 등록 이름은 감춘다
    assert s.names()["cup00001"] == {"name": "컵", "kind": "target"}
    site = s.create("우리 컵", "target")
    assert [t["id"] for t in s.all_targets()][-1] == site["id"]   # 현장 등록은 기본에 더해진다
    assert len(s.all_targets()) == 3


def test_public_snapshot_hides_defaults(tmp_path, defaults):
    s = Store(tmp_path / "site", defaults)
    pub = s.public_snapshot()
    text = json.dumps(pub, ensure_ascii=False)
    assert "defaults" not in pub and "default_stamp" not in pub and "applied_default" not in pub
    assert "캔" not in text and "can00001" not in text and "cup00001" not in text
    assert pub["base_ready"] is True and pub["targets"] == []
    only_trash = Store(tmp_path / "site2", DefaultSet(write_defaults(tmp_path / "enroll2", [CAN])))
    assert only_trash.public_snapshot()["base_ready"] is False   # 기본 컵이 없으면 컵을 등록해야 한다


def test_defaults_are_read_only_and_unknown(tmp_path, defaults):
    s = Store(tmp_path / "site", defaults)
    for fn in (lambda: s.rename("can00001", "새 이름"), lambda: s.delete("can00001"),
               lambda: s.add_image("can00001", JPEG, None)):
        with pytest.raises(StoreError, match="없는 등록 대상"):
            fn()
    assert s.is_default("can00001") and not s.is_default("zzz")


def test_default_photos_only_for_vision(tmp_path, defaults):
    s = Store(tmp_path / "site", defaults)
    assert not s.image_path("can00001", "aaaaaa000001.jpg").exists()      # 화면(/api/img)에는 안 보인다
    assert s.load_path("can00001", "aaaaaa000001.jpg").read_bytes() == JPEG  # 비전 반영에는 쓴다
    site = s.create("우리 컵", "target")
    img = s.add_image(site["id"], JPEG, True)
    assert s.load_path(site["id"], img["file"]).parent.parent == s.img_root
    with pytest.raises(StoreError):
        s.image_path("../x", "aaaaaa000001.jpg")


def test_site_wins_on_same_id(tmp_path, defaults):
    s = Store(tmp_path / "site", defaults)
    s.data["targets"].append({"id": "can00001", "name": "현장 캔", "kind": "other", "created": 0, "images": []})
    snap = s.snapshot()
    assert [t["id"] for t in snap["defaults"]] == ["cup00001"]
    assert s.names()["can00001"]["name"] == "현장 캔" and not s.is_default("can00001")


def test_dirty_until_defaults_applied(tmp_path, defaults):
    s = Store(tmp_path / "site", defaults)
    assert s.snapshot()["dirty"]
    s.mark_applied(s.snapshot()["rev"], defaults.stamp)
    assert not s.snapshot()["dirty"]
    s2 = Store(tmp_path / "site", DefaultSet(write_defaults(tmp_path / "enroll2", [CAN], stamp="2026-12-16T09:00:00")))
    assert s2.snapshot()["dirty"]                             # 기본 등록이 바뀌면 다시 반영해야 한다


def test_store_without_defaults_unchanged(tmp_path):
    s = Store(tmp_path / "site")
    snap = s.snapshot()
    assert snap["defaults"] == [] and snap["default_stamp"] == ""
    s.mark_applied(snap["rev"])
    assert not s.snapshot()["dirty"]


def make_site(site: Path) -> None:
    s = Store(site)
    cup = s.create("시연 컵", "target")
    s.add_image(cup["id"], JPEG, True)
    can = s.create("캔", "other")
    s.add_image(can["id"], JPEG, None)
    s.create("사진 없는 대상", "other")


def test_deploy_all_and_partial(tmp_path):
    site, dest = tmp_path / "site", tmp_path / "enroll"
    make_site(site)
    roi = tmp_path / "cup_roi.json"
    roi.write_text(json.dumps({"roi": [0.1, 0.2, 0.5, 0.8]}), encoding="utf-8")
    out = deploy_enroll.deploy(("target", "other"), site, dest, roi)
    assert sorted(t["name"] for t in out) == ["시연 컵", "캔"]   # 사진 없는 대상은 빼고 옮긴다
    d = DefaultSet(dest)
    assert len(d.targets) == 2 and d.roi == [0.1, 0.2, 0.5, 0.8] and d.stamp
    old_cup = next(t["id"] for t in d.targets if t["kind"] == "target")

    # 기타 쓰레기만 바꾸면 기본 타겟 컵은 그대로, 빠진 대상의 사진은 지운다
    site2 = tmp_path / "site2"
    s2 = Store(site2)
    box = s2.create("상자", "other")
    s2.add_image(box["id"], JPEG, None)
    deploy_enroll.deploy(("other",), site2, dest, roi)
    d = DefaultSet(dest)
    assert sorted(t["name"] for t in d.targets) == ["상자", "시연 컵"]
    assert old_cup in {t["id"] for t in d.targets}
    assert sorted(p.name for p in (dest / "images").iterdir()) == sorted(t["id"] for t in d.targets)
