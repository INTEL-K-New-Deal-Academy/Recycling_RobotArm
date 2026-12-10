"""등록 대상(타겟 컵·기타 쓰레기) 저장소 — JSON 한 파일 + 사진 폴더.

robot_state/console/
├─ registry.json      대상 목록, 처음 로그인 안내를 봤는지, 비전에 반영한 버전
└─ images/<id>/<파일>.jpg

robot_state/ 는 .gitignore 에 있다 (현장마다 다른 등록 기억, CLAUDE.md 4.5).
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
IMAGES_MAX = 40                      # 대상 하나에 넣을 수 있는 사진 수


class StoreError(ValueError):
    """사용자에게 그대로 보여 줄 수 있는 입력 오류"""


class Store:
    def __init__(self, root: Path):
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
    def snapshot(self) -> dict:
        with self.lock:
            d = json.loads(json.dumps(self.data))
        d["dirty"] = d["rev"] != d["applied_rev"]
        return d

    def names(self) -> dict[str, dict]:
        """{대상 id: {"name", "kind"}} — 운전 중 판정마다 부르므로 snapshot() 처럼 전체를 깊은 복사하지 않는다"""
        with self.lock:
            return {t["id"]: {"name": t["name"], "kind": t["kind"]} for t in self.data["targets"]}

    def get(self, tid: str) -> dict:
        for t in self.data["targets"]:
            if t["id"] == tid:
                return t
        raise StoreError("없는 등록 대상입니다")

    def image_path(self, tid: str, file: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{6,32}\.jpg", file) or not re.fullmatch(r"[0-9a-z]{1,16}", tid):
            raise StoreError("잘못된 사진 이름")
        return self.img_root / tid / file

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

    def mark_applied(self, rev: int) -> None:
        with self.lock:
            self.data["applied_rev"] = rev
            self.data["applied_at"] = time.time()
            self._save(bump=False)
