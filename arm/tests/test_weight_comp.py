"""컵 무게 보정 (weight_comp.py) 시험 — 가상 팔로 lift_cup·hook_ready 만 보정되는지 확인한다.

    cd arm && python -m pytest tests -q
"""
import copy
import sys
from pathlib import Path

import pytest

ARM_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ARM_DIR))

import soarm.robot as soarm_robot  # noqa: E402
from soarm.fake import FOLDED, FakeBus, FakeSerial  # noqa: E402

import cup_arm  # noqa: E402
import weight_comp  # noqa: E402
from cup_arm import CupArm, load_config  # noqa: E402

pytest.importorskip("numpy")


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["port"] = "fake"
    c["speed"] = {k: 4000 for k in c["speed"]}
    c["wait"] = {k: 0 for k in c["wait"]}
    c["weight_comp"] = {**c["weight_comp"], "enabled": True, "rls_file": str(tmp_path / "hook_rls.json")}
    return c


@pytest.fixture
def make_arm(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(soarm_robot, "POSES_FILE", tmp_path / "poses.json")
    weight_comp._SHARED.clear()

    def _make():
        FakeSerial.bus = FakeBus(present=FOLDED)
        monkeypatch.setattr(cup_arm, "load_config", lambda *_a, **_k: cfg)
        arm = CupArm.from_config(config_path=tmp_path / "config.yaml")
        for i, name in enumerate(cfg["poses"].values()):
            arm.bot.move_all({"base": -10 + 2 * i, "shoulder": -5 + i, "elbow": 5 + i, "wrist_flex": 3 + i})
            arm.bot.wait_until_settled(timeout=2)
            arm.bot.save_pose(name)
        arm.bot.go_pose(cfg["poses"]["home"], timeout=2)
        return arm
    return _make


def taught(arm, key):
    return arm.bot.poses()[arm.cfg["poses"][key]]["angles"]


def assert_at(arm, key, offs=None):
    t, now = taught(arm, key), arm.bot.angles()
    for sid in range(1, 6):
        assert now[sid] == pytest.approx(t[sid] + (offs or {}).get(sid, 0.0), abs=0.3), (key, sid)


def test_try_delta_only_lift_and_hook_ready(make_arm):
    """시험 보정각 +4°: lift_cup·hook_ready 는 관절 2·3·4 에 -2·-2·+4°, 앞뒤 자세는 티칭 그대로"""
    arm = make_arm()
    arm.weight.set_try(4.0)
    offs = {2: -2.0, 3: -2.0, 4: 4.0}
    arm.grip("open")
    arm.go("approach_cup"); assert_at(arm, "approach_cup")
    arm.go("grip_cup"); assert_at(arm, "grip_cup")
    arm.grip("hold")
    arm.go("lift_cup"); assert_at(arm, "lift_cup", offs)
    arm.go("hook_ready"); assert_at(arm, "hook_ready", offs)
    arm.go("hook_engage"); assert_at(arm, "hook_engage")
    arm.go("hook_pull"); assert_at(arm, "hook_pull")
    assert arm.weight.last["applied_deg"] == 4.0 and arm.weight.last["source"] == "시험"


def test_learned_prediction_used(make_arm, monkeypatch):
    """학습값 Δθ = 0 + 3·w, 무게 w = 1 → +3°"""
    arm = make_arm()
    wc = arm.weight
    wc.rls.theta[:] = [0.0, 3.0]
    reading = wc.ah.WeightReading(weight_index=1.0, sag_deg={2: 4.0, 3: 0.0, 4: 0.0},
                                  load_raw={2: 0.0, 3: 0.0, 4: 0.0})
    monkeypatch.setattr(wc.ah, "measure_cup_weight", lambda *a, **k: reading)
    arm.go("lift_cup")
    assert_at(arm, "lift_cup", {2: -1.5, 3: -1.5, 4: 3.0})
    arm.go("hook_ready")
    assert_at(arm, "hook_ready", {2: -1.5, 3: -1.5, 4: 3.0})


def test_untrained_no_correction(make_arm):
    """처음(학습값 0)에는 보정하지 않는다 — 예전과 똑같이 움직임"""
    arm = make_arm()
    arm.go("lift_cup"); assert_at(arm, "lift_cup")
    arm.go("hook_ready"); assert_at(arm, "hook_ready")
    assert arm.weight.last["applied_deg"] == 0.0


def test_release_clears(make_arm):
    arm = make_arm()
    arm.weight.set_try(2.0)
    arm.go("lift_cup")
    assert arm.weight.deltas
    arm.grip("release")
    arm.go("hook_ready"); assert_at(arm, "hook_ready")


def test_feedback_success_learns_and_saves(make_arm, cfg):
    arm = make_arm()
    wc = arm.weight
    wc.set_try(2.0)
    arm.go("lift_cup")
    msg = wc.feedback(True)
    assert "배움" in msg and wc.rls.n_updates == 1
    assert Path(cfg["weight_comp"]["rls_file"]).exists()
    with pytest.raises(RuntimeError):
        wc.feedback(True)                       # 한 컵에 한 번만


def test_feedback_failure_does_not_learn(make_arm):
    arm = make_arm()
    arm.go("lift_cup")
    arm.weight.feedback(False)
    assert arm.weight.rls.n_updates == 0


def test_calibrate_empty_saves_baseline(make_arm, cfg):
    arm = make_arm()
    arm.go("lift_cup")
    arm.weight.calibrate_empty(arm, taught(arm, "lift_cup"))
    import json
    saved = json.loads(Path(cfg["weight_comp"]["rls_file"]).read_text(encoding="utf-8"))
    assert "empty_sag_baseline_deg" in saved and "empty_load_baseline" in saved


def test_disabled_never_touches(make_arm, cfg):
    cfg["weight_comp"]["enabled"] = False
    arm = make_arm()
    assert not arm.weight.active
    arm.weight.try_delta = 4.0
    arm.go("lift_cup"); assert_at(arm, "lift_cup")
    arm.go("hook_ready"); assert_at(arm, "hook_ready")


def test_process_cup_order_unchanged(make_arm, monkeypatch):
    """보정해도 자세 순서는 그대로 — lift_cup 만 한 번 더 (보정값을 더해) 간다"""
    arm = make_arm()
    arm.weight.set_try(3.0)
    seen = []
    real_go, real_move = arm.bot.go_pose, arm.bot.move_all
    monkeypatch.setattr(arm.bot, "go_pose", lambda name, *a, **k: (seen.append(name), real_go(name, *a, **k))[1])
    arm._go_offset = (lambda orig: lambda name, *a, **k: (seen.append(name + "+"), orig(name, *a, **k))[1])(arm._go_offset)
    arm.process_cup()
    assert seen[:6] == ["approach_cup", "grip_cup", "lift_cup", "lift_cup+", "hook_ready+", "hook_engage"]


def test_limit_is_config_max_deg(make_arm, cfg):
    """보정 한도는 config.yaml weight_comp.max_deg (지금 25°). 넘는 시험값은 거절, 학습 예측은 잘림"""
    assert load_config()["weight_comp"]["max_deg"] == 25
    arm = make_arm()
    arm.weight.set_try(12.0)
    arm.go("lift_cup")
    assert_at(arm, "lift_cup", {2: -6.0, 3: -6.0, 4: 12.0})
    with pytest.raises(RuntimeError):
        arm.weight.set_try(26.0)
    arm.weight.set_try(None)
    arm.weight.rls.theta[:] = [30.0, 0.0]
    assert arm.weight.rls.predict(0.0) == 25.0
