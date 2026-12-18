"""run_cup 시험 — 여러 단계 이어서 실행 (--step pick,lid, #73)

    cd arm && python -m pytest tests -q
"""
import argparse

import pytest

import run_cup
from cup_arm import load_config
from run_cup import STEP_POSES, STEPS, needed_poses, parse_steps
from test_cup_arm import cfg, make_arm, poses_file  # noqa: F401  (fixture 재사용)


def test_parse_steps():
    assert parse_steps("lid") == ["lid"]
    assert parse_steps("pick, lid") == ["pick", "lid"]
    for bad in ("", "pick,jump", "all,pick", "board"):   # 판자 단계는 지웠다 (#157)
        with pytest.raises(argparse.ArgumentTypeError):
            parse_steps(bad)


def test_step_poses_cover_config(cfg):  # noqa: F811
    """config.yaml 자세는 모두 어느 단계에서 쓰고, 단계가 쓰는 자세는 모두 config.yaml 에 있다 (안 쓰는 자세를 남기지 않는다)"""
    listed = {k for keys in STEP_POSES.values() if keys for k in keys}
    assert listed == set(cfg["poses"])
    assert set(STEP_POSES) == set(STEPS)


def test_needed_poses():
    assert set(needed_poses(["all"])) == set(load_config()["poses"])
    assert needed_poses(["pick", "lid"]) == ["home", "approach_cup", "approach_grip", "grip_cup", "lift_cup",
                                              "hook_ready", "hook_engage", "hook_pull", "hook_clear"]


def test_missing_poses_only_checks_given_keys(make_arm, cfg):  # noqa: F811
    arm = make_arm(teach_all=False)
    for key in ("home", "pour_ready"):
        arm.bot.save_pose(cfg["poses"][key])
    assert arm.missing_poses(["home", "pour_ready"]) == []
    assert arm.missing_poses(["home", "pour_tilt"]) == ["pour_tilt"]
    assert "hook_ready" in arm.missing_poses()


def test_main_runs_steps_in_a_row(make_arm, monkeypatch):  # noqa: F811
    """pick 다음 lid 를 대기 자세에 들르지 않고 이어서 한다 (컵을 쥔 채로)"""
    make_arm()                                   # 자세 저장 + config 바꿔치기
    visited = []
    real = run_cup.CupArm.go

    def spy(self, key, *a, **k):
        visited.append(key)
        return real(self, key, *a, **k)

    monkeypatch.setattr(run_cup.CupArm, "go", spy)
    assert run_cup.main(["--port", "fake", "--step", "pick,lid"]) == 0
    assert visited == ["approach_cup", "approach_grip", "grip_cup", "lift_cup",
                       "hook_ready", "hook_engage", "hook_pull", "hook_clear",
                       "home"]                   # 마지막 home 은 safe_stop
