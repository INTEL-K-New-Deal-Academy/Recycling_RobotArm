"""CAM 1 비전을 콘솔 안에서 돌린다 — vision/ 코드를 고치지 않고 라이브러리로만 쓴다.

- 카메라를 여는 것은 여전히 비전 코드(vision.cam_panel.Panel)다 (interfaces/README "카메라는 비전 프로그램만").
  콘솔은 그 Panel 을 같은 프로세스에서 띄우고 화면·판별 결과를 읽는다.
- 등록 대상 사진으로 컵 기억(Stage0CupClassifier 슬롯)을 새로 만들어 콘솔 전용 기억 파일에 저장하고,
  실행 중인 Panel 의 분류기를 바꿔 끼운다 (패널을 다시 켤 필요 없음).
- 슬롯 이름은 등록 대상 id 로 만든다. 사용자가 이름을 바꿔도 기억은 그대로 쓸 수 있다.
    타겟 컵: t_<id>_lid (뚜껑 있음) · t_<id>_nolid (뚜껑 없음) · t_<id>_cup (뚜껑 표시 안 함)
    기타 쓰레기: not_cup_<id>   (vision 이 OTHER_TRASH 로 다루는 이름 규칙)

- 뚜껑 확인(CAM 1 보조 구역, #134): 개발자가 캠 패널에서 학습해 저장소에 올린 main/console/lid_default/
  (deploy_lid.py 로 복사)의 학습 파일·구역을 쓴다. 사용자가 콘솔에서 바꾸지 않는다.
  판정은 운전 코드가 hook_clear 직후에 lid_verdict() 로 한 번만 묻는다. 그 전에 나온 판정은 쓰지 않는다.
- 컵 판별 구역 기본값(#164): 현장 구역 파일(robot_state/roi_cam<N>.json)이 없으면 저장소의
  main/console/cam1_default/cup_roi.json(deploy_roi.py 로 복사)을 쓴다. 카메라 번호와 상관없이 같은 값을 쓰고,
  파일에 저장하지 않는다. 현장에서 「판별 구역 지정」을 하면 그 값(파일)이 우선한다.

비전 내부 속성(_recent_rgb, _clf_lock, voter, lid_roi, lid_voter, _lid_ts)을 읽으므로
vision/cam_panel.py 가 바뀌면 같이 확인한다.
"""
from __future__ import annotations

import itertools
import json
import re
import threading
import time
from pathlib import Path

LID_DIR = Path(__file__).resolve().parent / "lid_default"   # deploy_lid.py 가 채우는 저장소 폴더
LID_BANK = LID_DIR / "check_lid_bank.npz"
LID_ROI = LID_DIR / "check_lid_roi.json"
CUP_ROI_DEFAULT = Path(__file__).resolve().parent / "cam1_default" / "cup_roi.json"   # deploy_roi.py 가 채움 (#164)

SLOT_RE = re.compile(r"^(?:t_([0-9a-z]+)_(lid|nolid|cup)|not_cup_([0-9a-z]+))$")


def slot_name(tid: str, kind: str, lid: bool | None) -> str:
    if kind == "other":
        return f"not_cup_{tid}"
    return f"t_{tid}_" + ("lid" if lid is True else "nolid" if lid is False else "cup")


def parse_slot(label: str) -> tuple[str | None, bool | None]:
    """슬롯 이름 → (대상 id, 뚜껑). 콘솔이 만든 이름이 아니면 (None, None)"""
    m = SLOT_RE.match(str(label or ""))
    if not m:
        return None, None
    if m.group(3):
        return m.group(3), None
    return m.group(1), {"lid": True, "nolid": False}.get(m.group(2))


def lid_result(c: dict) -> str:
    """비전 뚜껑 판정 한 건 → "open" | "closed" | "no_cup" | "unknown" """
    status = c.get("status")
    probs = c.get("probs") or {}
    if status in ("EMPTY", "OTHER_TRASH") or not c.get("is_cup"):
        if status in (None, "UNKNOWN", "MOVING"):
            return "unknown"
        # 확신이 낮은 판정도 비전이 OTHER_TRASH 로 바꿔 내보낸다 → '빈 구역'이 가장 높을 때만 컵 없음
        top = max(probs, key=probs.get) if probs else "empty"
        return "no_cup" if top == "empty" else "unknown"
    if c.get("lid_removed") or c.get("has_lid") is False:
        return "open"
    if c.get("has_lid") is True:
        return "closed"
    return "unknown"


class _TapCamera:
    """비전 카메라를 감싸 마지막 원본 프레임(판별 구역으로 자르기 전)을 기억한다. 나머지는 그대로 넘긴다"""
    _counter = itertools.count(1)    # 카메라를 바꿔 새로 감싸도 번호가 겹치지 않게 모두가 같이 쓴다

    def __init__(self, cam):
        self._cam = cam
        self.last = None
        self.seq = 0                  # 새 프레임마다 바뀌는 번호 — 화면 스트림이 같은 프레임을 다시 인코딩하지 않게

    def read(self):
        ok, bgr = self._cam.read()
        if ok and bgr is not None:
            self.last = bgr.copy()   # 비전이 같은 배열 위에 박스를 그리므로 복사해 둔다
            self.seq = next(self._counter)
        return ok, bgr

    def __getattr__(self, name):
        return getattr(self._cam, name)


class VisionLink:
    def __init__(self, camera: int, fake: bool, width: int, height: int, bank: Path, fps: int = 15):
        self.bank = Path(bank)
        self.error = ""
        self._jpeg: tuple[int, bytes] | None = None   # 마지막으로 인코딩한 (프레임 번호, JPEG)
        self._jpeg_lock = threading.Lock()
        self.panel = None
        self.camera = camera
        self.fake = fake
        self.roi_source = "none"      # 판별 구역이 어디서 왔는지: "site"(현장 파일) | "default"(저장소) | "none"(화면 전체)
        self._roi_cleared = False     # 사용자가 이번 실행에서 구역을 풀었으면 기본값을 다시 넣지 않는다
        try:
            import cv2  # noqa: F401 — 비전에 필요한 패키지가 있는지 먼저 본다
            from vision.cam_panel import Panel
        except Exception as e:  # noqa: BLE001 — 비전 없이도 콘솔(벨트·등록 목록)은 켠다
            self.error = f"비전 모듈을 불러오지 못했습니다: {e}"
            return
        self.lid_roi = self._load_lid_roi()
        lid_bank = LID_BANK if LID_BANK.exists() else None   # 없으면 비전 기본(robot_state) 파일
        try:
            self.panel = Panel(camera, fake, width, height, self.bank, cam_fps=fps, bg_free=True, role="cam1",
                               lid_bank=lid_bank)
        except Exception as e:  # noqa: BLE001
            self.error = f"비전 시작 실패: {e}"
            return
        self._tap()
        self._apply_lid_roi()
        self._apply_default_roi()
        threading.Thread(target=self.panel.loop, daemon=True).start()

    def _tap(self) -> None:
        p = self.panel
        with p._cam_lock:
            if p.cam is not None and not isinstance(p.cam, _TapCamera):
                p.cam = _TapCamera(p.cam)

    @staticmethod
    def _load_lid_roi():
        try:
            roi = json.loads(LID_ROI.read_text(encoding="utf-8")).get("roi")
        except (OSError, ValueError, AttributeError):
            return None
        return roi if isinstance(roi, list) and len(roi) == 4 else None

    def _apply_lid_roi(self) -> None:
        """저장소의 뚜껑 확인 구역을 비전에 넣는다. robot_state 의 구역 파일은 덮어쓰지 않는다
        (set_check_lid_roi 는 파일에 저장하므로 쓰지 않는다). 카메라를 바꾼 뒤에도 다시 넣는다"""
        if self.panel is None or self.lid_roi is None:
            return
        from vision.roi import normalize
        p = self.panel
        with p._state_lock:
            p.lid_roi = normalize(self.lid_roi)
            p.lid_voter.reset()
            p._prev_lid_small = None
            p._recent_lid_rgb.clear()

    @staticmethod
    def _load_default_roi():
        try:
            roi = json.loads(CUP_ROI_DEFAULT.read_text(encoding="utf-8")).get("roi")
        except (OSError, ValueError, AttributeError):
            return None
        return roi if isinstance(roi, list) and len(roi) == 4 else None

    def _apply_default_roi(self) -> None:
        """현장 구역 파일이 없으면 저장소 기본 구역을 비전에 넣는다 (#164). 파일에는 저장하지 않는다.
        가상 카메라는 비전이 구역을 쓰지 않으므로 건너뛴다. 카메라를 바꾼 뒤에도 다시 본다"""
        p = self.panel
        if p is None:
            return
        with p._state_lock:
            has_site = p.roi is not None
        if has_site:
            self.roi_source = "site"
            return
        self.roi_source = "none"
        if self.fake or self._roi_cleared:
            return
        roi = self._load_default_roi()
        if roi is None:
            return
        from vision.roi import normalize
        try:
            roi = normalize(roi)
        except (TypeError, ValueError):
            return
        with p._state_lock:
            p.roi = roi
            p.bg_gen += 1
            p.want_bg = not p.bg_free
            p._invalidate_cup_locked(clear_active=True)
            p.roi_note = "기본 판별 구역 (저장소 값, 현장에서 다시 지정하면 그 값을 씁니다)"
        self.roi_source = "default"

    @property
    def ok(self) -> bool:
        return self.panel is not None

    def close(self) -> None:
        if self.panel is not None:
            self.panel.running = False
            cam = getattr(self.panel, "cam", None)
            if cam is not None:
                try:
                    cam.release()
                except Exception:  # noqa: BLE001
                    pass

    # ── 화면 ────────────────────────────────────────────────────────────
    def full_jpeg(self) -> tuple[int, bytes] | None:
        """(프레임 번호, 카메라 전체 화면 JPEG) — 판별 구역으로 자르기 전, 박스 없음. 화면 표시용.
        새 프레임일 때만 한 번 인코딩하고, 화면 스트림 여러 개(메인·서랍·마법사)가 같은 결과를 나눠 쓴다"""
        if self.panel is None:
            return None
        cam = self.panel.cam
        seq, bgr = getattr(cam, "seq", 0), getattr(cam, "last", None)
        if bgr is None:
            return None
        with self._jpeg_lock:
            if self._jpeg is not None and self._jpeg[0] == seq:
                return self._jpeg
            import cv2
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                return None
            self._jpeg = (seq, buf.tobytes())
            return self._jpeg

    def raw_jpeg(self) -> bytes:
        """판별 구역만 자른 원본 프레임 (박스 없음) — 비전이 실제로 보는 부분이라 등록 사진으로 쓴다"""
        if self.panel is None:
            raise RuntimeError(self.error or "비전이 꺼져 있습니다")
        import cv2
        with self.panel._state_lock:
            frames = list(self.panel._recent_rgb)[-1:]
        if not frames:
            raise RuntimeError("아직 카메라 화면이 들어오지 않았습니다. 잠시 뒤 다시 눌러 주세요")
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(frames[0], cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("사진 저장 실패")
        return buf.tobytes()

    def set_roi(self, roi) -> dict:
        """판별 구역 [x0, y0, x1, y1] (0~1) 저장. None 이면 화면 전체. 비전이 카메라 번호별 파일에 저장한다"""
        if self.panel is None:
            raise RuntimeError(self.error or "비전이 꺼져 있습니다")
        res = self.panel.set_roi(roi)
        self._roi_cleared = roi is None
        self.roi_source = "none" if roi is None else "site"
        return res

    def switch_camera(self, index: int) -> dict:
        if self.panel is None:
            raise RuntimeError(self.error or "비전이 꺼져 있습니다")
        if self.fake:
            raise RuntimeError("가상 카메라 모드에서는 카메라를 바꿀 수 없습니다")
        res = self.panel.switch_camera(int(index))
        self.camera = int(index)
        self._tap()
        self._apply_lid_roi()
        self._apply_default_roi()
        return res

    # ── 판별 결과 ────────────────────────────────────────────────────────
    def recognition(self, names: dict[str, dict]) -> dict:
        """vision /cup 12키 + 콘솔 이름. names = {대상 id: 대상}"""
        if self.panel is None:
            return {"ok": False, "error": self.error}
        cup = dict(self.panel.cup_state())
        tid, lid = parse_slot(cup.get("status", ""))
        t = names.get(tid) if tid else None
        status = cup.get("status")
        if not self.panel.clf or not self.panel.clf.keys:
            # 아직 비전에 반영한 기억이 없으면 비전은 모든 물체를 OTHER_TRASH 로 본다 → 오해하지 않게 따로 보여 준다
            label, kind = "등록한 컵이 없습니다", "unknown"
        elif t is not None:
            label = t["name"]
            kind = t["kind"]
        elif status == "OTHER_TRASH":
            label, kind = "기타 쓰레기", "other"
        elif status == "EMPTY":
            label, kind = "비어 있음", "empty"
        elif status == "UNKNOWN" or not status:
            label, kind = "확인 중", "unknown"
        else:
            label, kind = status, ("target" if cup.get("is_cup") else "other")
        with self.panel._state_lock:
            fps = round(self.panel.fps, 1)
            cam_error = self.panel.cam_error
            roi = list(self.panel.roi) if self.panel.roi is not None else None
        last = getattr(self.panel.cam, "last", None)
        frame = [int(last.shape[1]), int(last.shape[0])] if last is not None else [self.panel.width, self.panel.height]
        with self.panel._state_lock:
            lid_roi = list(self.panel.lid_roi) if self.panel.lid_roi is not None else None
            lc = dict(self.panel.check_lid)
            lid_age = time.time() - self.panel._lid_ts
        lid_ok, lid_why = self.lid_ready()
        # 화면 표시용 실시간 판정 (참고). 운전은 hook_clear 직후 lid_verdict 결과만 쓴다
        lid_live = {"result": lid_result(lc) if lid_ok and lid_age < 1.5 and lc.get("stable") else "unknown",
                    "confidence": lc.get("confidence", 0.0)}
        return {"ok": True, "cup": cup, "label": label, "kind": kind, "target_id": tid if t else None,
                "has_lid": cup.get("has_lid") if lid is None else lid,
                "fps": fps, "cam_error": cam_error, "camera": self.camera, "fake": self.fake,
                "frame": frame, "roi": roi, "roi_source": self.roi_source,
                "lid_roi": lid_roi, "lid_ready": lid_ok, "lid_why": lid_why, "lid_live": lid_live}

    # ── 뚜껑 확인 (hook_clear 직후에만, #134) ─────────────────────────────
    def lid_ready(self) -> tuple[bool, str]:
        """뚜껑 확인을 할 수 있는지와 못 하는 까닭"""
        p = self.panel
        if p is None:
            return False, self.error or "비전이 꺼져 있습니다"
        if p.lid_head is None or not p.lid_head.is_ready:
            return False, "뚜껑 확인 학습 파일이 없습니다 (main/console/lid_default, deploy_lid.py)"
        with p._state_lock:
            has_roi = p.lid_roi is not None
        if not has_roi:
            return False, "뚜껑 확인 구역이 없습니다 (main/console/lid_default, deploy_lid.py)"
        return True, ""

    def lid_verdict(self, timeout: float, stop=None, poll: float = 0.1) -> dict:
        """지금(팔이 hook_clear 에 멈춘 뒤)부터 새로 나온 안정 판정만 본다.
        부르기 전의 투표를 비워서, 걸쇠 동작 중에 쌓인 열림·닫힘 판정은 쓰지 않는다.
        → {"result": "open" | "closed" | "no_cup" | "unknown", "status", "confidence", "probs"}
        stop 이 set 되면 바로 "unknown" 으로 돌아온다"""
        p = self.panel
        if p is None:
            return {"result": "unknown", "status": "UNKNOWN", "confidence": 0.0, "probs": {}}
        with p._state_lock:
            p.lid_voter.reset()
            p._prev_lid_small = None
            t0 = time.time()
            p._lid_ts = t0               # 이 시각 이전 판정은 오래된 것으로 본다
        deadline = t0 + max(0.0, timeout)
        last = {}
        while True:
            with p._state_lock:
                c = dict(p.check_lid)
                ts = p._lid_ts
            last = c
            if ts > t0 and c.get("stable") and not c.get("moving"):
                result = lid_result(c)
                if result != "unknown":
                    return {"result": result, "status": c.get("status"), "confidence": c.get("confidence", 0.0),
                            "probs": c.get("probs") or {}}
            if time.time() >= deadline or (stop is not None and stop.is_set()):
                return {"result": "unknown", "status": last.get("status", "UNKNOWN"),
                        "confidence": last.get("confidence", 0.0), "probs": last.get("probs") or {}}
            time.sleep(poll)

    # ── 등록 반영 ────────────────────────────────────────────────────────
    def clear(self) -> None:
        """등록 대상이 없을 때: 기억을 비우고 기억 파일을 지운다 (지운 대상을 계속 알아보지 않게)"""
        self.bank.unlink(missing_ok=True)
        if self.panel is None:
            return
        from vision.cup_classifier import CupClassifierConfig, Stage0CupClassifier
        clf = Stage0CupClassifier(cfg=CupClassifierConfig(enable_bg_free_resonance=True, detect_other_trash=False))
        with self.panel._clf_lock:
            self.panel.clf = clf
        with self.panel._state_lock:
            self.panel.voter.reset()

    def apply(self, targets: list[dict], load_image) -> dict:
        """등록 대상 사진으로 컵 기억을 새로 만들어 저장하고 실행 중인 비전에 바꿔 끼운다.
        load_image(tid, file) → RGB numpy 배열"""
        if self.panel is None:
            raise RuntimeError(self.error or "비전이 꺼져 있습니다")
        from vision.cup_classifier import CupClassifierConfig, Stage0CupClassifier

        groups: dict[str, dict] = {}
        for t in targets:
            for img in t["images"]:
                slot = slot_name(t["id"], t["kind"], img.get("lid"))
                g = groups.setdefault(slot, {"t": t, "lid": img.get("lid"), "files": []})
                g["files"].append(img["file"])
        if not any(g["t"]["kind"] == "target" for g in groups.values()):
            raise RuntimeError("사진이 있는 타겟 컵이 하나 이상 있어야 비전에 반영할 수 있습니다")

        t0 = time.time()
        clf = Stage0CupClassifier(cfg=CupClassifierConfig(enable_bg_free_resonance=True, detect_other_trash=False))
        report, skipped = [], []
        # 컵을 먼저 등록해야 기타 쓰레기 등록 때 '컵으로 잘못 보이는 부분'을 함께 거를 수 있다
        for slot, g in sorted(groups.items(), key=lambda kv: kv[1]["t"]["kind"] != "target"):
            frames = []
            for f in g["files"]:
                try:
                    frames.append(load_image(g["t"]["id"], f))
                except Exception:  # noqa: BLE001 — 읽지 못한 사진은 건너뛴다
                    skipped.append(f)
            if not frames:
                continue
            is_cup = g["t"]["kind"] == "target"
            try:
                info = clf.enroll_class(slot, frames, cup_type="paper_cup" if is_cup else "OTHER_TRASH",
                                        is_cup=is_cup, has_lid=g["lid"] if is_cup else None)
                report.append({"name": g["t"]["name"], "lid": g["lid"], "kind": g["t"]["kind"],
                               "used": int(info.get("num_samples", 0)), "photos": len(frames)})
            except Exception as e:  # noqa: BLE001 — 한 대상이 실패해도 나머지는 반영한다
                report.append({"name": g["t"]["name"], "lid": g["lid"], "kind": g["t"]["kind"],
                               "used": 0, "photos": len(frames), "error": str(e)})
        if not clf.keys:
            raise RuntimeError("사진에서 물체를 찾지 못했습니다. 물체가 화면 가운데에 크게 보이게 다시 찍어 주세요")
        clf.save_bank(self.bank)
        p = self.panel
        with p._clf_lock:
            p.clf = clf
        with p._state_lock:
            p.bank_error = ""
            p.voter.reset()
        return {"slots": len(clf.keys), "report": report, "skipped": skipped, "sec": round(time.time() - t0, 2)}
