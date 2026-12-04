"""run_cup 시험 — 여러 단계 이어서 실행 (--step pick,board, #73)

    cd arm && python -m pytest tests -q
"""
import argparse

import pytest

import run_cup
from cup_arm import load_config
from run_cup import STEP_POSES, STEPS, UNUSED_POSES, needed_poses, parse_steps
from test_cup_arm import cfg, make_arm, poses_file  # noqa: F401  (fixture 재사용)


def test_parse_steps():
    assert parse_steps("board") == ["board"]
    assert parse_steps("pick, board") == ["pick", "board"]
    for bad in ("", "pick,jump", "all,pick"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_steps(bad)


def test_step_poses_cover_config(cfg):  # noqa: F811
    """config.yaml 에 자세를 추가하면 STEP_POSES(쓰는 단계) 나 UNUSED_POSES(아직 안 씀) 에 넣어야 한다"""
    listed = {k for keys in STEP_POSES.values() if keys for k in keys}
    assert listed | set(UNUSED_POSES) == set(cfg["poses"])
    assert not listed & set(UNUSED_POSES)
    assert set(STEP_POSES) == set(STEPS)


def test_needed_poses():
    assert set(needed_poses(["all"])) == set(load_config()["poses"]) - set(UNUSED_POSES)
    no_board = needed_poses(["all"], use_board=False)
    assert "board_start" not in no_board and "pour_tilt" in no_board
    assert "board_start" in needed_poses(["board"], use_board=False)   # 직접 고르면 시험용으로 실행
    assert needed_poses(["pick", "board"]) == ["home", "approach_cup", "grip_cup", "lift_cup",
                                                "board_start", "board_end"]


def test_missing_poses_only_checks_given_keys(make_arm, cfg):  # noqa: F811
    arm = make_arm(teach_all=False)
    for key in ("home", "board_start"):
        arm.bot.save_pose(cfg["poses"][key])
    assert arm.missing_poses(["home", "board_start"]) == []
    assert arm.missing_poses(["home", "board_end"]) == ["board_end"]
    assert "hook_ready" in arm.missing_poses()


def test_main_runs_steps_in_a_row(make_arm, monkeypatch):  # noqa: F811
    """pick 다음 board 를 대기 자세에 들르지 않고 이어서 한다 (컵을 쥔 채로)"""
    make_arm()                                   # 자세 저장 + config 바꿔치기
    visited = []
    real = run_cup.CupArm.go

    def spy(self, key, *a, **k):
        visited.append(key)
        return real(self, key, *a, **k)

    monkeypatch.setattr(run_cup.CupArm, "go", spy)
    assert run_cup.main(["--port", "fake", "--step", "pick,board"]) == 0
    assert visited == ["approach_cup", "grip_cup", "lift_cup", "board_start", "board_end",
                       "home"]                   # 마지막 home 은 safe_stop
