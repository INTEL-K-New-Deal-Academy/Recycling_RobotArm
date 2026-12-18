"""arm/ 시험 공통 — 무게 보정 학습 파일(data/hook_rls.json)을 실제 것 대신 임시 폴더에서 읽고 쓴다"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import weight_comp  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_weight_comp(tmp_path, monkeypatch):
    monkeypatch.setattr(weight_comp, "HERE", tmp_path)
    weight_comp._SHARED.clear()
    yield
    weight_comp._SHARED.clear()
