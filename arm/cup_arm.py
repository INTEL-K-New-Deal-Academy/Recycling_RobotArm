"""컵 하나를 분리수거하는 로봇팔 동작 모음.

동작 순서:
    대기 → 컵 중간 잡고 들기 → 고정 고리에 뚜껑 가장자리 걸기 → 내리며 기울여 뚜껑·빨대 벗기기
    → 고정 판자 밑을 직선으로 지나가 뚜껑·빨대 떨어뜨리기 → 배수통에 음료·얼음 붓기 → 종이류함에 빈 컵 버리기 → 대기

쓰레기통(플라스틱함·배수통·종이류함)은 실물 없이 가상 위치다 (2026-12-01 결정). 그 자세로 가서 놓거나 기울이기만 한다.

(2026-11-27 실물 시험에서 「컵 윗부분을 눌러 뚜껑 헐겁게」 방식이 실패해 고리 방식으로 바꿨다)

단계마다 함수를 따로 두어서, 메인 프로그램(C 담당)이 필요한 단계만 부르거나
나중에 팝콘 통처럼 다른 부품 처리를 끼워 넣기 쉽게 했다.

    from cup_arm import CupArm

    with CupArm.from_config() as arm:     # config.yaml 의 port 사용 ("fake" = 가상 팔)
        arm.process_cup()                 # 컵 하나 전체 처리
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import yaml

from board_pass import straight_waypoints
from pick_offset import PickOffset, PickOffsetError
from soarm import Robot, RobotError
from soarm.robot import deg_to_pos, pos_to_deg
from weight_comp import WeightComp

log = logging.getLogger("arm")

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "config.yaml"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


class CupArm:
    """SO-ARM101 로 컵 하나를 분리하는 동작 묶음. 실제 팔과 가상 팔(port="fake")에서 같은 코드가 돈다."""

    def __init__(self, robot: Robot, config: dict, *, slow: bool = False):
        self.bot = robot
        self.cfg = config
        sp = config["speed"]
        # --slow: 처음 시험하는 동작은 모두 느리게 (CLAUDE.md 4.3)
        self.speed_normal = sp["test"] if slow else sp["normal"]
        self.speed_carry = sp["test"] if slow else sp["slow"]
        self.speed_hook = min(sp["test"], sp["hook"]) if slow else sp["hook"]
        self.speed_board = min(sp["test"], sp["board"]) if slow else sp["board"]
        self.timeout = float(config.get("pose_timeout_sec", 10.0))
        # 판자 통과를 할지 (config.yaml board.enabled, 12/4 회의로 일단 끔). 없으면 예전처럼 한다
        self.use_board = bool(config.get("board", {}).get("enabled", True))
        # 자세 사이 이동 (#120). config.yaml motion 이 없으면(예전 설정 파일) 아래 기본값
        motion = config.get("motion") or {}
        self.sync = bool(motion.get("sync_joints", True))       # 모든 관절이 같은 때 도착
        # 이 자세로 갈 때만 예전 방식(관절마다 같은 속도). 뚜껑 열기는 예전 방식으로 티칭·시험했다
        self.no_sync = set(motion.get("no_sync_poses", ["hook_ready", "hook_engage", "hook_pull", "hook_clear"]) or [])
        fold = motion.get("home_fold") or {}
        self.fold_home = bool(fold.get("enabled", True))        # 대기 자세: 팔 먼저 접고 베이스는 나중에
        self.fold_joints = [int(j) for j in fold.get("joints", [2, 3, 4, 5])]
        self.fold_min_base_deg = float(fold.get("min_base_deg", 10.0))
        # 컵 무게 보정: lift_cup·hook_ready 만 (config.yaml weight_comp). 학습값은 실행이 바뀌어도 남는다
        self.weight = WeightComp.shared(config)
        # 팔캠 위치 차이만큼 집기 자세 보정 (#111, config.yaml pick_offset). locate_cup() 이 dx 를 정하면 pick 자세에 쓴다
        self.pick_off = PickOffset(config)
        self.pick_dx: Optional[float] = None

    @classmethod
    def from_config(cls, port: Optional[str] = None, *, slow: bool = False,
                    config_path: Path = CONFIG_PATH) -> "CupArm":
        cfg = load_config(config_path)
        robot = Robot(port or cfg["port"], speed=cfg["speed"]["normal"])
        arm = cls(robot, cfg, slow=slow)
        robot.torque(True)            # 지금 자세 그대로 잠근다 (튀지 않음)
        return arm

    # ── 기본 도구 ────────────────────────────────────────────────────────
    @property
    def is_fake(self) -> bool:
        return not self.bot.real

    def missing_poses(self, keys: Optional[list[str]] = None) -> list[str]:
        """config.yaml 에 적힌 자세 중 아직 teach.py 로 저장하지 않은 것. keys 를 주면 그 자세들만 본다"""
        saved = self.bot.poses()
        poses = self.cfg["poses"]
        names = poses.values() if keys is None else [poses[k] for k in keys]
        return [name for name in names if name not in saved]

    def go(self, key: str, speed: Optional[int] = None) -> None:
        """config.yaml poses 의 key 에 해당하는 자세로 이동 (그리퍼는 그대로)"""
        name = self.cfg["poses"][key]
        speed = speed or self.speed_normal
        log.info("자세 이동: %s", name)
        saved = self.bot.poses()
        if self.is_fake and name not in saved:
            # 가상 팔: 아직 저장 안 한 자세는 건너뛰고 흐름만 확인한다
            log.warning("[가상 팔] 자세 '%s' 가 아직 없어 건너뜁니다", name)
            return
        target = saved.get(name, {}).get("angles", {})
        shifted = False
        if target and self.pick_dx is not None and key in self.pick_off.poses:
            target = self._shift_for_cup(name, target, saved)    # 컵이 어긋난 만큼 ±2 cm 자세 쪽으로 (#111)
            shifted = True
        if key == "home" and target:
            self._fold_before_home(name, target, speed)
        sync = self.sync and key not in self.no_sync and name not in self.no_sync
        if key == self.weight.measure_pose:
            self.weight.clear()                   # 무게를 재는 자세는 먼저 티칭값 그대로 간다
        offs = self.weight.offsets(key)
        if (offs or shifted) and target:
            self._go_offset(name, target, offs, speed, sync)
        else:
            timeout = self._move_timeout(target, speed)
            self.bot.go_pose(name, speed=speed, wait=False, sync=sync)    # 자세가 없으면 RobotError
            self._wait_arrived(name, timeout)
        if target and self.weight.holds(key):     # 무거운 컵: 도착한 뒤 처진 만큼 더 보내 목표 자세에 맞춘다 (hook_ready)
            self._hold_pose(name, target, offs, speed)
        if key == self.weight.measure_pose and target:
            offs = self.weight.measure(self, key, target)
            if offs:                              # 처진 만큼 올려 다시 맞춘다
                self._go_offset(name, target, offs, speed, sync)

    def _hold_pose(self, name: str, target: dict, offs: dict, speed: int) -> None:
        """무거운 컵으로 도착한 뒤 실제 각도를 재서, 목표(티칭값+보정)보다 처진 관절만 그만큼 더 보낸다.
        관절마다 목표 각도에 맞추는 것이라 컵 높이·기울기 모두 목표 그대로가 된다. 몇 번 되풀이한다"""
        goal = {sid: a + offs.get(sid, 0.0) for sid, a in target.items() if sid != 6 and a is not None}
        cmd: dict[int, float] = {}                # 관절별로 지금까지 더한 양 (도)
        for _ in range(self.weight.hold_iters):
            extra = self.weight.hold_extra(goal, self.bot.angles(), cmd)
            if not extra:
                break
            for sid, d in extra.items():
                cmd[sid] = cmd.get(sid, 0.0) + d
            log.info("  └ %s 처짐 맞추기: %s", name,
                     ", ".join(f"{sid}번 {cmd[sid]:+.2f}°" for sid in sorted(cmd)))
            send = {sid: goal[sid] + cmd[sid] for sid in cmd}
            self.bot.move_all(send, speed=speed, sync=False)
            self._wait_arrived(name, self._move_timeout(send, speed))
        self.weight.note_hold(cmd)

    def _go_offset(self, name: str, target: dict, offs: dict, speed: int, sync: bool) -> None:
        """티칭한 자세에 관절 보정값(도)을 더해 간다 (컵 무게 보정). 그리퍼(6)는 그대로"""
        goal = {sid: a + offs.get(sid, 0.0) for sid, a in target.items() if sid != 6 and a is not None}
        if offs:
            log.info("  └ %s 무게 보정: %s", name,
                     ", ".join(f"{sid}번 {d:+.2f}°" for sid, d in sorted(offs.items())))
        timeout = self._move_timeout(goal, speed)
        self.bot.move_all(goal, speed=speed, sync=sync)
        self._wait_arrived(name, timeout)

    def _shift_for_cup(self, name: str, target: dict, saved: dict) -> dict:
        """기준 자세와 ±2 cm 자세 사이를 dx 비율로 보간한 각도 (#111). 그리퍼 값은 기준 자세 그대로 둔다"""
        dx = self.pick_dx
        side = self.pick_off.side_pose(name, dx)
        side_angles = saved.get(side, {}).get("angles")
        if not side_angles:
            raise RobotError(f"위치 보정 자세 '{side}' 를 아직 저장하지 않았습니다 (팔 시험 패널 1-1)")
        out = self.pick_off.blend(target, side_angles, dx)
        if target.get(6) is not None:
            out[6] = target[6]
        log.info("  └ %s 위치 보정: 컵 %+.2f cm → %s 쪽으로 %.0f%%", name, dx, side,
                 abs(dx) / self.pick_off.step_cm * 100)
        return out

    def _fold_before_home(self, name: str, target: dict, speed: int) -> None:
        """대기 자세 1단계 (#120): 베이스는 그대로 두고 어깨·팔꿈치·손목을 대기 자세 값으로 먼저 접는다.

        한 번에 가면 베이스가 도는 동안 팔이 펴진 채(또는 처진 채) 벨트 위를 지나간다.
        접은 뒤 go() 가 베이스만 돌린다 (나머지 관절은 이미 도착해 있음). 베이스가 조금만 돌면 건너뛴다.
        """
        if not self.fold_home:
            return
        now = self.bot.angles()
        if target.get(1) is None or now.get(1) is None or abs(target[1] - now[1]) < self.fold_min_base_deg:
            return
        fold = {sid: target[sid] for sid in self.fold_joints if sid != 1 and target.get(sid) is not None}
        if not fold:
            return
        log.info("자세 이동: %s 1단계 — 팔 먼저 접기 (베이스 %.0f° 는 다음에)", name, target[1] - now[1])
        timeout = self._move_timeout(fold, speed)
        self.bot.move_all(fold, speed=speed, sync=self.sync)
        self._wait_arrived(f"{name} (팔 접기)", timeout)

    def _wait_arrived(self, label: str, timeout: float) -> None:
        if not self.bot.wait_until_settled(timeout=timeout):
            # 도착 전에 다음 자세로 넘어가면 팔이 엉뚱한 경로로 지름길을 간다 — 그 자리에서 멈춘다
            self.bot.stop()
            raise RobotError(f"자세 '{label}' 에 {timeout:.0f}초 안에 도착하지 못해 멈췄습니다 "
                             "(무언가에 걸렸거나 토크가 약함)")

    def _move_timeout(self, target_deg: dict, speed: int) -> float:
        """가장 많이 도는 관절 기준 예상 시간의 1.5배 + 2초 (최소 pose_timeout_sec).
        느리게(60틱/s)로 90° 돌면 약 17초 — 고정 10초로는 도착 전에 다음 자세로 넘어갔다 (2026-12-03 실기)"""
        now = self.bot.angles()
        far = max((abs(target_deg[s] - now[s]) for s in target_deg
                   if s != 6 and target_deg.get(s) is not None and now.get(s) is not None), default=0.0)
        ticks = far / 360 * 4095
        return max(self.timeout, ticks / max(1, speed) * 1.5 + 2.0)

    def grip(self, key: str) -> None:
        """config.yaml gripper 의 key 값(%)으로 그리퍼 열기·닫기"""
        pct = float(self.cfg["gripper"][key])
        if key in ("open", "release"):
            self.weight.clear()                   # 컵을 놓으면 무게 보정도 끝
        log.info("그리퍼 %s: %.0f%%", key, pct)
        self.bot.gripper(pct)
        self.bot.wait_until_settled(timeout=3.0)
        time.sleep(self.cfg["wait"]["grip_settle_sec"])

    # ── 분리 단계 ────────────────────────────────────────────────────────
    def home(self) -> None:
        self.go("home")

    def locate_cup(self) -> None:
        """팔캠으로 컵이 티칭 위치에서 얼마나 어긋났는지 본다 (#111). pick_offset 을 끄면 아무것도 안 한다.

        look_cup 으로 가서 잠깐 멈춘 뒤 팔캠 /offset 의 dx_cm 을 읽어 pick_dx 에 둔다.
        결과가 없거나 범위를 넘으면 RobotError 로 멈춘다 — 컵을 잡으러 가지 않는다 (작업자 확인)
        """
        self.pick_dx = None
        if not self.pick_off.enabled:
            return
        self.go(self.pick_off.look_pose)
        time.sleep(self.pick_off.settle_sec)
        try:
            dx = self.pick_off.read_dx()
        except PickOffsetError as e:
            raise RobotError(str(e)) from e
        if abs(dx) < self.pick_off.min_cm:
            log.info("팔캠: 컵 위치 차이 %+.2f cm — 기준 자세 그대로 잡습니다", dx)
            return
        log.info("팔캠: 컵 위치 차이 %+.2f cm (벨트 진행 방향 +) — 집기 자세를 그만큼 옮깁니다", dx)
        self.pick_dx = dx

    def pick_cup(self) -> None:
        """컵에 다가가 중간~아래를 잡고 들어 올린다 (위쪽은 고리가 들어갈 자리로 비워 둔다)"""
        self.locate_cup()
        try:
            self.grip("open")
            self.go("approach_cup")
            self.go("grip_cup")
            self.grip("hold")
            self.go("lift_cup", speed=self.speed_carry)
        finally:
            self.pick_dx = None                   # 다음 컵은 다시 본다

    def remove_lid(self) -> None:
        """고정 고리에 뚜껑 가장자리를 걸고, 컵을 내리며 기울여 뚜껑·빨대를 벗겨 (가상) 플라스틱함으로 떨어뜨린다.

        병따개처럼 한쪽부터 들어 올리므로 적은 힘으로 벗겨진다.
        걸고 당기는 구간은 느리게 — 빠르면 뚜껑이 튀고 음료가 출렁인다.
        """
        self.go("hook_ready", speed=self.speed_carry)
        self.go("hook_engage", speed=self.speed_hook)
        self.go("hook_pull", speed=self.speed_hook)
        self.go("hook_clear", speed=self.speed_hook)
        time.sleep(self.cfg["wait"]["lid_drop_sec"])

    def pass_board(self) -> None:
        """컵을 세운 채 고정 판자 밑을 직선으로 지나가, 판자에 열린 뚜껑·빨대가 걸려 (가상) 플라스틱함으로 떨어지게 한다 (#60).

        뚜껑이 없던 컵도 항상 지나간다 (빨대만 꽂혀 있을 수 있음).
        판자 아래 구간은 IK 경유점으로 높이·기울기를 일정하게 유지한 채 느리게 간다 (arm/README.md).
        경로를 못 만들면 움직이기 전에 PathError — 메인 프로그램이 safe_stop 한다.
        """
        self.go("board_start", speed=self.speed_carry)
        self._straight_to("board_end", speed=self.speed_board)
        time.sleep(self.cfg["wait"]["board_drop_sec"])

    def _straight_to(self, key: str, speed: int) -> None:
        """지금 자세 → key 자세를 손끝 직선으로. 가상 팔에서 자세가 없으면 go() 처럼 건너뛴다"""
        name = self.cfg["poses"][key]
        saved = self.bot.poses()
        if self.is_fake and name not in saved:
            self.go(key, speed=speed)
            return
        if name not in saved:
            raise RobotError(f"자세 '{name}' 이 없습니다. teach.py 로 먼저 저장하세요")
        end = {sid: deg_to_pos(a) for sid, a in saved[name]["angles"].items()}
        path = straight_waypoints(self.bot.positions(), end, step_m=self.cfg["board"]["step_mm"] / 1000)
        log.info("판자 밑 직선 통과: 경유점 %d개 → %s", len(path), name)
        for wp in path[:-1]:
            self.bot.move_all({sid: pos_to_deg(p) for sid, p in wp.items()}, speed=speed)
            self.bot.wait_until_settled(tolerance_deg=self.cfg["board"]["waypoint_tol_deg"],
                                        timeout=self.timeout)
        self.go(key, speed=speed)                 # 마지막은 티칭한 자세 그대로

    def pour(self) -> None:
        """(가상) 배수통 위에서 기울여 음료와 얼음을 한꺼번에 버린다"""
        self.go("pour_ready", speed=self.speed_carry)
        self.go("pour_tilt", speed=self.speed_carry)
        time.sleep(self.cfg["wait"]["pour_sec"])
        self.go("pour_ready")

    def drop_cup(self) -> None:
        """(가상) 종이류함 위치에서 빈 컵을 놓는다"""
        self.go("paper_bin")
        self.grip("release")

    def process_cup(self) -> None:
        """컵 하나 전체 처리. 끝나면 대기 자세. board.enabled 가 false 면 판자 통과를 건너뛴다"""
        self.pick_cup()
        self.remove_lid()
        if self.use_board:
            self.pass_board()
        else:
            log.info("판자 통과 건너뜀 (config.yaml board.enabled: false)")
        self.pour()
        self.drop_cup()
        self.home()

    # ── 안전 정지 ────────────────────────────────────────────────────────
    def safe_stop(self) -> None:
        """대기 자세로 돌아간 뒤 토크를 끈다 (CLAUDE.md 4.3). 돌아가다 실패해도 토크는 끈다"""
        try:
            self.bot.stop()
            self.go("home")
        except Exception as e:     # 정지 중에는 어떤 오류여도 토크 끄기까지 간다
            log.error("대기 자세 복귀 실패: %s", e)
        finally:
            self.bot.torque(False)
            log.info("토크 끔")

    def close(self) -> None:
        self.bot.close()

    def __enter__(self) -> "CupArm":
        return self

    def __exit__(self, *_exc) -> None:
        self.safe_stop()
        self.close()
