"""콘솔 컵 판별 구역 기본값 시험 (#164) — 카메라·비전 없이 가짜 패널로 확인한다.

    .venv/Scripts/python.exe -m pytest main/tests -q
"""
import json
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from main.console import deploy_roi, vision_link  # noqa: E402
from main.console.vision_link import VisionLink  # noqa: E402

DEFAULT = [0.1, 0.2, 0.5, 0.8]


class FakePanel:
    """vision.cam_panel.Panel 중 구역에 쓰는 것만"""
    def __init__(self, roi=None):
        self._state_lock = threading.Lock()
        self.roi = None if roi is None else tuple(roi)
        self.roi_note = ""
        self.bg_gen = 0
        self.bg_free = True
        self.want_bg = False
        self.invalidated = 0
        self.saved = []

    def _invalidate_cup_locked(self, clear_active=False):
        self.invalidated += 1

    def set_roi(self, roi):
        self.saved.append(roi)
        self.roi = None if roi is None else tuple(roi)
        return {"roi": self.roi}


def make_link(panel, fake=False):
    v = VisionLink.__new__(VisionLink)      # 카메라를 열지 않고 필요한 속성만
    v.panel, v.fake, v.camera, v.error = panel, fake, 0, ""
    v.roi_source = "none"
    return v


@pytest.fixture
def default_file(tmp_path, monkeypatch):
    f = tmp_path / "cup_roi.json"
    f.write_text(json.dumps({"roi": DEFAULT, "camera": 2}), encoding="utf-8")
    monkeypatch.setattr(vision_link, "CUP_ROI_DEFAULT", f)
    return f


def test_uses_default_when_no_site_file(default_file):
    p = FakePanel()
    v = make_link(p)
    v._apply_default_roi()
    assert p.roi == pytest.approx(tuple(DEFAULT))
    assert v.roi_source == "default" and p.invalidated == 1
    assert p.saved == []                         # 현장 파일로 저장하지 않는다


def test_kit_default_wins_over_site_file(default_file):
    """키트 기본값이 있으면 현장 구역 파일보다 우선한다 (#176). 현장 파일은 덮어쓰지 않는다"""
    p = FakePanel(roi=[0.0, 0.0, 0.3, 0.7])
    v = make_link(p)
    v._apply_default_roi()
    assert p.roi == pytest.approx(tuple(DEFAULT)) and v.roi_source == "default"
    assert p.saved == []


def test_site_file_used_without_kit_default(tmp_path, monkeypatch):
    monkeypatch.setattr(vision_link, "CUP_ROI_DEFAULT", tmp_path / "없음.json")
    p = FakePanel(roi=[0.0, 0.0, 0.3, 0.7])
    v = make_link(p)
    v._apply_default_roi()
    assert p.roi == (0.0, 0.0, 0.3, 0.7) and v.roi_source == "site"


def test_no_default_file_keeps_full_screen(tmp_path, monkeypatch):
    monkeypatch.setattr(vision_link, "CUP_ROI_DEFAULT", tmp_path / "없음.json")
    p = FakePanel()
    v = make_link(p)
    v._apply_default_roi()
    assert p.roi is None and v.roi_source == "none"


def test_fake_camera_skips(default_file):
    p = FakePanel()
    v = make_link(p, fake=True)
    v._apply_default_roi()
    assert p.roi is None


def test_console_cannot_change_roi():
    """사용자는 콘솔에서 판별 구역을 바꾸거나 풀 수 없다 (#176)"""
    assert not hasattr(VisionLink, "set_roi")
    from main.console import server
    import inspect
    assert "/api/roi" not in inspect.getsource(server)


def test_deploy_copies_site_roi(tmp_path, monkeypatch):
    site = tmp_path / "robot_state" / "roi_cam3.json"
    site.parent.mkdir()
    site.write_text(json.dumps({"roi": [0.05, 0.1, 0.45, 0.9]}), encoding="utf-8")
    monkeypatch.setattr(deploy_roi, "ROOT", tmp_path)
    monkeypatch.setattr(deploy_roi, "DEPLOY_DIR", tmp_path / "out")
    monkeypatch.setattr(deploy_roi, "DEPLOY_ROI", tmp_path / "out" / "cup_roi.json")
    assert deploy_roi.main(["--camera", "3"]) == 0
    d = json.loads((tmp_path / "out" / "cup_roi.json").read_text(encoding="utf-8"))
    assert d["roi"] == [0.05, 0.1, 0.45, 0.9] and d["camera"] == 3
    assert deploy_roi.main(["--camera", "9"]) == 1   # 구역 파일이 없으면 실패
