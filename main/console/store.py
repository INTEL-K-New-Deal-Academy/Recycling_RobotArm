"""등록 대상(타겟 컵·기타 쓰레기) 저장소 — JSON 한 파일 + 사진 폴더.

robot_state/console/
├─ registry.json      대상 목록, 처음 로그인 안내를 봤는지, 비전에 반영한 버전
└─ images/<id>/<파일>.jpg

robot_state/ 는 .gitignore 에 있다 (현장마다 다른 등록 기억, CLAUDE.md 4.5).

저장소 기본 등록(#176): 팀이 시연 배치에서 한 번 찍은 타겟 컵·기타 쓰레기(캔·상자·손 등)를
main/console/cam1_default/enroll/ 에 넣어 두고(deploy_enroll.py), 현장 등록과 합쳐 비전에 반영한다.
사용자는 기타 쓰레기를 등록하지 않아도 되고, 시연 컵이 기본에 있으면 컵 등록도 건너뛸 수 있다.
기본 등록은 읽기 전용이고 **사용자에게 보이지 않는다**: 화면 상태(public_snapshot)에는 현장 등록만 담고,
판별 이름도 "컵"·"기타 쓰레기"로만 낸다. 같은 id 가 현장에도 있으면(배포한 노트북) 현장 것을 쓴다.

main/console/cam1_default/enroll/
├─ registry.json      {"deployed_at", "roi", "targets": [{id, name, kind, images: [{file, lid}]}]}
└─ images/<id>/<파일>.jpg
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from pathlib import Path

KINDS = ("target", "other")          # target = 분리수거할 컵, other = 헷갈릴 수 있는 기타 쓰레기
NAME_MAX = 30
DEFAULT_LABEL = {"target": "컵", "other": "기타 쓰레기"}   # 기본 등록을 인식했을 때 화면에 보일 이름 (#176)
IMAGES_MAX = 40                      # 대상 하나에 넣을 수 있는 사진 수
DEFAULT_DIR = Path(__file__).resolve().parent / "cam1_default" / "enroll"   # deploy_enroll.py 가 채움 (#176)
ID_RE = re.compile(r"[0-9a-z]{1,16}")
FILE_RE = re.compile(r"[0-9a-f]{6,32}\.jpg")


class StoreError(ValueError):
    """사용자에게 그대로 보여 줄 수 있는 입력 오류"""


class DefaultSet:
    """저장소 기본 등록 (#176) — 읽기 전용. 콘솔을 켤 때 한 번 읽는다 (바뀌면 git pull 뒤 다시 켠다)"""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root is not None else DEFAULT_DIR
        self.img_root = self.root / "images"
        self.targets: list[dict] = []
        self.stamp = ""                  # 배포 시각. 바뀌면 비전에 다시 반영해야 한다
        self.roi = None                  # 배포할 때 쓴 판별 구역 (현장 구역과 다르면 안내)
        self.error = ""
        path = self.root / "registry.json"
        if not path.exists():
            return
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            self.error = f"기본 등록 파일을 읽지 못했습니다: {e}"
            return
        for t in d.get("targets") or []:
            tid, kind = str(t.get("id", "")), t.get("kind")
            if not ID_RE.fullmatch(tid) or kind not in KINDS:
                continue
            imgs = [{"file": i["file"], "lid": None if kind == "other" else i.get("lid")}
                    for i in t.get("images") or []
                    if FILE_RE.fullmatch(str(i.get("file", ""))) and (self.img_root / tid / i["file"]).exists()]
            if imgs:
                self.targets.append({"id": tid, "name": str(t.get("name") or tid)[:NAME_MAX], "kind": kind,
                                     "images": imgs, "default": True})
        self.stamp = str(d.get("deployed_at") or "") if self.targets else ""
        self.roi = d.get("roi")

    def ids(self) -> set[str]:
        return {t["id"] for t in self.targets}

    def image_path(self, tid: str, file: str) -> Path:
        return self.img_root / tid / file


def has_cup(targets: list[dict]) -> bool:
    """사진이 있는 타겟 컵이 하나라도 있는지 — 비전 반영·운전 시작 조건"""
    return any(t["kind"] == "target" and t["images"] for t in targets)


class Store:
    def __init__(self, root: Path, defaults: DefaultSet | None = None):
        self.defaults = defaults if defaults is not None else DefaultSet(Path(root) / "_no_defaults")
        self.root = Path(root)
        self.img_root = self.root / "images"
        self.path = self.root / "registry.json"
        self.lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)
        self.img_root.mkdir(parents=True, exist_ok=True)
        self.data = self._load()

    # ── 파일 ────────────────────────────────────────────────────────────
    def _load(self) -> dict:
        base = {"onboarded": False, "rev": 0, "applied_rev": -1, "applied_at": None, "targets": []}
        if self.path.exists():
            try:
                base.update(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                bad = self.path.with_suffix(f".broken-{int(time.time())}.json")
                self.path.replace(bad)        # 깨진 파일은 지우지 않고 옆에 보관
        return base

    def _save(self, bump: bool = True) -> None:
        if bump:
            self.data["rev"] += 1
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    # ── 읽기 ────────────────────────────────────────────────────────────
    def _default_targets(self) -> list[dict]:
        """현장에 같은 id 가 없는 기본 등록 (현장 것이 우선)"""
        site = {t["id"] for t in self.data["targets"]}
        return [t for t in self.defaults.targets if t["id"] not in site]

    def snapshot(self) -> dict:
        """targets = 현장 등록(콘솔에서 고칠 수 있음), defaults = 저장소 기본 등록(읽기 전용)"""
        with self.lock:
            d = json.loads(json.dumps(self.data))
            d["defaults"] = json.loads(json.dumps(self._default_targets()))
        d["default_stamp"] = self.defaults.stamp
        d["dirty"] = d["rev"] != d["applied_rev"] or d.get("applied_default", "") != self.defaults.stamp
        return d

    def public_snapshot(self) -> dict:
        """화면으로 보내는 상태 — 기본 등록은 빼고, 기본 컵으로 운전할 수 있는지만 알린다 (#176)"""
        d = self.snapshot()
        d["base_ready"] = has_cup(d.pop("defaults"))
        d.pop("default_stamp", None)
        d.pop("applied_default", None)
        return d

    def all_targets(self, snap: dict | None = None) -> list[dict]:
        """비전에 반영할 전체 대상: 기본 등록 + 현장 등록"""
        snap = snap if snap is not None else self.snapshot()
        return snap["defaults"] + snap["targets"]

    def names(self) -> dict[str, dict]:
        """{대상 id: {"name", "kind"}} — 운전 중 판정마다 부르므로 snapshot() 처럼 전체를 깊은 복사하지 않는다.
        기본 등록은 이름을 감추고 "컵"·"기타 쓰레기"로만 낸다"""
        with self.lock:
            out = {t["id"]: {"name": DEFAULT_LABEL[t["kind"]], "kind": t["kind"]} for t in self._default_targets()}
            out.update({t["id"]: {"name": t["name"], "kind": t["kind"]} for t in self.data["targets"]})
            return out

    def is_default(self, tid: str) -> bool:
        with self.lock:
            return tid in self.defaults.ids() and all(t["id"] != tid for t in self.data["targets"])

    def get(self, tid: str) -> dict:
        for t in self.data["targets"]:
            if t["id"] == tid:
                return t
        raise StoreError("없는 등록 대상입니다")      # 기본 등록 id 도 사용자에게는 없는 대상

    def image_path(self, tid: str, file: str) -> Path:
        if not FILE_RE.fullmatch(file) or not ID_RE.fullmatch(tid):
            raise StoreError("잘못된 사진 이름")
        return self.img_root / tid / file

    def load_path(self, tid: str, file: str) -> Path:
        """비전 반영용 사진 경로 — 기본 등록 사진도 찾는다 (화면용 image_path 는 현장 사진만)"""
        site = self.image_path(tid, file)
        if not site.exists() and tid in self.defaults.ids():
            return self.defaults.image_path(tid, file)
        return site

    # ── 처음 로그인 안내 ─────────────────────────────────────────────────
    def set_onboarded(self, done: bool) -> None:
        with self.lock:
            self.data["onboarded"] = bool(done)
            self._save(bump=False)

    # ── 대상 CRUD ───────────────────────────────────────────────────────
    @staticmethod
    def _clean_name(name: str) -> str:
        name = re.sub(r"\s+", " ", str(name or "")).strip()
        if not name:
            raise StoreError("이름을 입력해 주세요")
        if len(name) > NAME_MAX:
            raise StoreError(f"이름은 {NAME_MAX}자까지 쓸 수 있습니다")
        return name

    def create(self, name: str, kind: str) -> dict:
        if kind not in KINDS:
            raise StoreError("종류는 target 또는 other")
        name = self._clean_name(name)
        with self.lock:
            if any(t["name"] == name and t["kind"] == kind for t in self.data["targets"]):
                raise StoreError(f"'{name}' 은(는) 이미 있습니다")
            t = {"id": uuid.uuid4().hex[:8], "name": name, "kind": kind,
                 "created": time.time(), "images": []}
            self.data["targets"].append(t)
            self._save()
            return t

    def rename(self, tid: str, name: str) -> dict:
        name = self._clean_name(name)
        with self.lock:
            t = self.get(tid)
            if any(o["name"] == name and o["kind"] == t["kind"] and o["id"] != tid for o in self.data["targets"]):
                raise StoreError(f"'{name}' 은(는) 이미 있습니다")
            t["name"] = name
            # 이름만 바뀌면 비전 기억은 그대로 쓸 수 있다 (슬롯은 id 로 묶임) → rev 를 올리지 않는다
            self._save(bump=False)
            return t

    def delete(self, tid: str) -> None:
        with self.lock:
            t = self.get(tid)
            self.data["targets"].remove(t)
            folder = self.img_root / tid
            for img in t["images"]:
                (folder / img["file"]).unlink(missing_ok=True)
            try:
                folder.rmdir()
            except OSError:
                pass
            self._save()

    def add_image(self, tid: str, jpeg: bytes, lid: bool | None) -> dict:
        if not jpeg or jpeg[:2] != b"\xff\xd8":
            raise StoreError("JPEG 사진만 받을 수 있습니다")
        with self.lock:
            t = self.get(tid)
            if len(t["images"]) >= IMAGES_MAX:
                raise StoreError(f"사진은 대상마다 {IMAGES_MAX}장까지입니다")
            if t["kind"] == "other":
                lid = None
            file = f"{uuid.uuid4().hex[:12]}.jpg"
            (self.img_root / tid).mkdir(parents=True, exist_ok=True)
            (self.img_root / tid / file).write_bytes(jpeg)
            img = {"file": file, "lid": lid, "added": time.time()}
            t["images"].append(img)
            self._save()
            return img

    def set_image_lid(self, tid: str, file: str, lid: bool | None) -> None:
        with self.lock:
            t = self.get(tid)
            for img in t["images"]:
                if img["file"] == file:
                    img["lid"] = None if t["kind"] == "other" else lid
                    self._save()
                    return
            raise StoreError("없는 사진입니다")

    def delete_image(self, tid: str, file: str) -> None:
        with self.lock:
            t = self.get(tid)
            for img in t["images"]:
                if img["file"] == file:
                    t["images"].remove(img)
                    self.image_path(tid, file).unlink(missing_ok=True)
                    self._save()
                    return
            raise StoreError("없는 사진입니다")

    def mark_applied(self, rev: int, default_stamp: str = "") -> None:
        with self.lock:
            self.data["applied_rev"] = rev
            self.data["applied_default"] = default_stamp
            self.data["applied_at"] = time.time()
            self._save(bump=False)
