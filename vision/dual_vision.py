"""CAM 1(벨트 고정 웹캠 :8765) + 암캠(로봇팔 부착 카메라 :8766) 듀얼 비전 통합 모듈 (`vision/dual_vision.py`).

담당: D (승준, @5Color). `main/`·`arm/`을 수정하지 않고 표준 HTTP 계약으로 시점별 역할을 분리한다:
  - CAM 1 주 ROI (`GET /cup`, 12키): 벨트 위 컵 도착·등록 컵·뚜껑 유무 판별
  - 암캠 (`GET /cup`, 12키): 초근접 손목 카메라로 **컵 존재 유무(파지 성공 vs 빈손)** 전용 판별
  - CAM 1 보조 ROI (`GET /check-lid`): 걸쇠 해제 후 **뚜껑 닫힘 vs 해제됨** 전용 판별 (초근접 암캠 FoV 한계 해결)

※ 지금은 시연 흐름에 연결되어 있지 않다. 사용자 콘솔은 `vision.cam_panel.Panel`을 같은 프로세스에서 띄워 쓰고,
  Pi 팔 시험 패널(`arm/arm_ui.py`)은 CAM 1 `GET /cup`을 직접 읽는다. 아래는 연동할 때의 사용 예다.

메인 콘솔(C) · 제어(A) 연동 예:
    from vision.dual_vision import DualVisionClient

    dv = DualVisionClient.from_config()
    arr = dv.poll_belt_arrival(last_seq=0)       # CAM 1 주 ROI: 등록 컵 도착 + 뚜껑 O/X
    if arr["action"] in ("PICK_WITH_LID", "PICK_NO_LID"):
        # ... 로봇팔 pick 실행 ...
        grasp = dv.verify_grasp(cam1_has_lid=arr["has_lid"], timeout_sec=1.5)  # 암캠: 컵 존재(파지) 확인
        if not grasp["grasped"]:
            # 재시도 (최대 3회)
            ...
        if grasp["has_lid"] is not False:
            # ... 걸쇠로 뚜껑 열기 ...
            lid = dv.verify_lid_removed(timeout_sec=1.5)  # CAM 1 보조 ROI(/check-lid): 뚜껑 해제 확인

CLI 실시간 듀얼 모니터:
    python -m vision.dual_vision --watch
    python -m vision.dual_vision --json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from vision.vision_client import VISION_CONFIG, VisionClient, VisionError


def _raw_field(snap: Mapping[str, Any], key: str, default: Any = None) -> Any:
    raw = snap.get("raw")
    if isinstance(raw, Mapping) and key in raw:
        return raw[key]
    return snap.get(key, default)


def decide_belt_action(cam1_snap: Mapping[str, Any]) -> str:
    """CAM 1 단일 스냅샷(`poll_cup`)에서 벨트·집기 단계 행동을 결정한다.

    반환값:
      - `WAIT`: 미확정(`stable=False`) 또는 오래된 프레임 또는 빈 벨트(`EMPTY`)
      - `PASS_TRASH`: 확정된 기타 쓰레기(`OTHER_TRASH`) → 벨트 통과
      - `PICK_WITH_LID`: 확정된 등록 컵 + 뚜껑 있음(`has_lid=True` 또는 미지정 `None`) → 집기 후 걸쇠 단계 수행
      - `PICK_NO_LID`: 확정된 등록 컵 + 뚜껑 없음(`has_lid=False`) → 집기 후 걸쇠 생략, 바로 쏟기
    """
    if not bool(cam1_snap.get("fresh_stable", False)):
        return "WAIT"
    if bool(cam1_snap.get("is_cup", False)):
        if cam1_snap.get("has_lid") is False:
            return "PICK_NO_LID"
        return "PICK_WITH_LID"
    if bool(cam1_snap.get("is_other_trash", False)) or str(_raw_field(cam1_snap, "status", "")) == "OTHER_TRASH":
        return "PASS_TRASH"
    return "WAIT"


def evaluate_grasp_snapshot(arm_snap: Mapping[str, Any], cam1_has_lid: Optional[bool] = None) -> Dict[str, Any]:
    """집기 직후 암캠(`arm_cam`) 스냅샷으로 파지 성공 여부 및 뚜껑 유무를 판정한다."""
    fresh_stable = bool(arm_snap.get("fresh_stable", False))
    is_cup = bool(arm_snap.get("is_cup", False))
    arm_lid = arm_snap.get("has_lid")
    # 암캠이 뚜껑 유무(True/False)를 명시 판별했으면 우선 신뢰, `cup_present`(None)이면 CAM 1 결과로 보완
    fused_lid = arm_lid if arm_lid is not None else cam1_has_lid
    status = str(_raw_field(arm_snap, "status", "UNKNOWN"))
    conf = float(_raw_field(arm_snap, "confidence", 0.0) or 0.0)

    if not fresh_stable:
        return {
            "ready": False,
            "grasped": False,
            "has_lid": fused_lid,
            "action": "WAIT_ARM_CAM",
            "status": status,
            "confidence": conf,
            "offset_norm": arm_snap.get("offset"),
            "offset_ok": bool(arm_snap.get("offset_ok", False)),
        }
    if not is_cup:
        return {
            "ready": True,
            "grasped": False,
            "has_lid": None,
            "action": "RETRY_PICK",
            "status": status,
            "confidence": conf,
            "offset_norm": arm_snap.get("offset"),
            "offset_ok": False,
        }
    next_act = "PROCEED_POUR" if fused_lid is False else "PROCEED_LID"
    return {
        "ready": True,
        "grasped": True,
        "has_lid": fused_lid,
        "action": next_act,
        "status": status,
        "confidence": conf,
        "offset_norm": arm_snap.get("offset"),
        "offset_ok": bool(arm_snap.get("offset_ok", False)),
    }


def evaluate_lid_removed_snapshot(arm_snap: Mapping[str, Any]) -> Dict[str, Any]:
    """걸쇠 해제/거름망 쏟기 직후 암캠(`arm_cam`) 스냅샷으로 뚜껑 제거 성공 여부를 판정한다."""
    fresh_stable = bool(arm_snap.get("fresh_stable", False))
    is_cup = bool(arm_snap.get("is_cup", False))
    has_lid = arm_snap.get("has_lid")
    status = str(_raw_field(arm_snap, "status", "UNKNOWN"))
    conf = float(_raw_field(arm_snap, "confidence", 0.0) or 0.0)

    if not fresh_stable:
        return {
            "ready": False,
            "removed": False,
            "dropped": False,
            "has_lid": has_lid,
            "action": "WAIT_ARM_CAM",
            "status": status,
            "confidence": conf,
        }
    if not is_cup:
        # 컵 자체가 사라짐 -> 파지 탈락(컵 놓침) 경보
        return {
            "ready": True,
            "removed": False,
            "dropped": True,
            "has_lid": None,
            "action": "CUP_DROPPED",
            "status": status,
            "confidence": conf,
        }
    if has_lid is False:
        return {
            "ready": True,
            "removed": True,
            "dropped": False,
            "has_lid": False,
            "action": "PROCEED_POUR",
            "status": status,
            "confidence": conf,
        }
    if has_lid is True:
        return {
            "ready": True,
            "removed": False,
            "dropped": False,
            "has_lid": True,
            "action": "RETRY_LID",
            "status": status,
            "confidence": conf,
        }
    # 암캠이 뚜껑 무관 `cup_present`(has_lid=None)만 등록된 경우 -> 뚜껑 제거 판별 불가 안내
    return {
        "ready": True,
        "removed": False,
        "dropped": False,
        "has_lid": None,
        "action": "LID_UNKNOWN",
        "status": status,
        "confidence": conf,
    }


def evaluate_cam1_check_lid(
    check_lid: Mapping[str, Any],
    max_age_sec: float = 0.6,
) -> Dict[str, Any]:
    """CAM 1 보조 `check_lid` ROI(`GET /check-lid`) 응답으로 뚜껑 해제 여부를 판정한다."""
    has_roi = bool(check_lid.get("has_roi", False))
    status = str(check_lid.get("status", "UNKNOWN"))
    conf = float(check_lid.get("confidence", 0.0) or 0.0)
    has_lid = check_lid.get("has_lid")
    is_cup = bool(check_lid.get("is_cup", False))
    age = check_lid.get("age_sec")
    fresh = (age is not None) and (float(age) <= float(max_age_sec))
    stable = bool(check_lid.get("stable", False))

    if not has_roi:
        return {
            "ready": False,
            "removed": False,
            "dropped": False,
            "has_lid": None,
            "action": "NO_CHECK_LID_ROI",
            "status": status,
            "confidence": conf,
            "source": "cam1_check_lid",
        }
    if not (fresh and stable):
        return {
            "ready": False,
            "removed": False,
            "dropped": False,
            "has_lid": has_lid,
            "action": "WAIT_CHECK_LID",
            "status": status,
            "confidence": conf,
            "source": "cam1_check_lid",
        }
    if not is_cup:
        return {
            "ready": True,
            "removed": False,
            "dropped": True,
            "has_lid": None,
            "action": "NO_CUP_IN_LID_ROI",
            "status": status,
            "confidence": conf,
            "source": "cam1_check_lid",
        }
    if bool(check_lid.get("lid_removed", False)) or has_lid is False:
        return {
            "ready": True,
            "removed": True,
            "dropped": False,
            "has_lid": False,
            "action": "PROCEED_POUR",
            "status": status,
            "confidence": conf,
            "source": "cam1_check_lid",
        }
    if has_lid is True:
        return {
            "ready": True,
            "removed": False,
            "dropped": False,
            "has_lid": True,
            "action": "RETRY_LID",
            "status": status,
            "confidence": conf,
            "source": "cam1_check_lid",
        }
    return {
        "ready": True,
        "removed": False,
        "dropped": False,
        "has_lid": None,
        "action": "LID_UNKNOWN",
        "status": status,
        "confidence": conf,
        "source": "cam1_check_lid",
    }


class DualVisionClient:
    """`cam1`(:8765) + `arm_cam`(:8766) 듀얼 비전 표준 통합 클라이언트 (PyTorch 0)."""

    def __init__(
        self,
        cam1: VisionClient,
        arm_cam: VisionClient,
        max_arm_age_sec: float = 0.6,
    ) -> None:
        self.cam1 = cam1
        self.arm_cam = arm_cam
        self.max_arm_age_sec = float(max_arm_age_sec)

    @classmethod
    def from_config(
        cls,
        config_path: Path = VISION_CONFIG,
        cam1_host: Optional[str] = None,
        arm_cam_host: Optional[str] = None,
    ) -> "DualVisionClient":
        c1 = VisionClient.from_config("cam1", config_path=config_path)
        ac = VisionClient.from_config("arm_cam", config_path=config_path)
        if cam1_host:
            c1.host = cam1_host
            c1.base = f"http://{c1.host}:{c1.port}"
        if arm_cam_host:
            ac.host = arm_cam_host
            ac.base = f"http://{ac.host}:{ac.port}"
        return cls(c1, ac)

    def poll_belt_arrival(self, last_seq: int = 0) -> Dict[str, Any]:
        """CAM 1 현재 상태를 1회 폴링해 도착 행동·새 물체 여부·(지원 시) 픽업 오차를 반환한다."""
        snap = self.cam1.poll_cup()
        action = decide_belt_action(snap)
        seq = int(snap.get("seq", 0))
        is_new_cup = action in ("PICK_WITH_LID", "PICK_NO_LID") and seq != int(last_seq)

        offset_info = None
        get_off = getattr(self.cam1, "get_offset", None)
        if callable(get_off):
            try:
                offset_info = get_off()
            except Exception:  # noqa: BLE001 — 구형 서버(/offset 미지원) 호환
                offset_info = None

        return {
            "action": action,
            "is_new_cup": bool(is_new_cup),
            "seq": seq,
            "status": str(_raw_field(snap, "status", "UNKNOWN")),
            "is_cup": bool(snap["is_cup"]),
            "has_lid": snap["has_lid"],
            "stable": bool(_raw_field(snap, "stable", False)),
            "confidence": float(_raw_field(snap, "confidence", 0.0) or 0.0),
            "center_norm": _raw_field(snap, "center_norm"),
            "offset_norm": offset_info.get("offset_norm") if isinstance(offset_info, dict) else snap.get("offset"),
            "suggested_delta_deg": offset_info.get("suggested_delta_deg") if isinstance(offset_info, dict) else None,
        }

    def _poll_fresh_arm(self) -> Dict[str, Any]:
        snap = self.arm_cam.poll_cup()
        age = _raw_field(snap, "age_sec")
        if age is None or float(age) > self.max_arm_age_sec:
            snap = dict(snap)
            snap["fresh_stable"] = False
        return snap

    def verify_grasp(
        self,
        cam1_has_lid: Optional[bool] = None,
        timeout_sec: float = 1.5,
        poll_sec: float = 0.08,
    ) -> Dict[str, Any]:
        """집기 완료 후 암캠이 신선한 확정 프레임(`age_sec <= 0.6`, `stable=True`)을 낼 때까지 폴링해 파지 판정."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        last_res: Dict[str, Any] = {
            "ready": False,
            "grasped": False,
            "has_lid": cam1_has_lid,
            "action": "WAIT_ARM_CAM",
            "status": "UNKNOWN",
            "confidence": 0.0,
            "offset_norm": None,
            "offset_ok": False,
        }
        while True:
            try:
                snap = self._poll_fresh_arm()
                last_res = evaluate_grasp_snapshot(snap, cam1_has_lid=cam1_has_lid)
                if last_res["ready"]:
                    return last_res
            except VisionError:
                pass
            if time.monotonic() >= deadline:
                return last_res
            time.sleep(max(0.01, float(poll_sec)))

    def verify_lid_removed(
        self,
        timeout_sec: float = 1.5,
        poll_sec: float = 0.08,
        source: str = "cam1_check_lid",
    ) -> Dict[str, Any]:
        """걸쇠 해제 직후 뚜껑 제거/해제 여부를 확정 판정한다.

        - `source="cam1_check_lid"` (기본값): CAM 1 보조 뚜껑 확인 구역(`GET /check-lid`)으로 판정.
          초근접 손목 암캠의 FoV 한계를 피하고 고정 광각 구도에서 뚜껑 닫힘/해제를 안정적으로 구분한다.
        - `source="arm_cam"`: 레거시 호환용으로 암캠 `GET /cup`에서 판정.
        """
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        use_cam1 = str(source or "cam1_check_lid").strip().lower() != "arm_cam"
        last_res: Dict[str, Any] = {
            "ready": False,
            "removed": False,
            "dropped": False,
            "has_lid": None,
            "action": "WAIT_CHECK_LID" if use_cam1 else "WAIT_ARM_CAM",
            "status": "UNKNOWN",
            "confidence": 0.0,
            "source": "cam1_check_lid" if use_cam1 else "arm_cam",
        }
        while True:
            try:
                if use_cam1:
                    raw = self.cam1.get_check_lid()
                    last_res = evaluate_cam1_check_lid(raw, max_age_sec=self.max_arm_age_sec)
                else:
                    snap = self._poll_fresh_arm()
                    last_res = evaluate_lid_removed_snapshot(snap)
                    last_res["source"] = "arm_cam"
                if last_res["ready"]:
                    return last_res
            except VisionError:
                pass
            if time.monotonic() >= deadline:
                return last_res
            time.sleep(max(0.01, float(poll_sec)))

    def summary(self) -> Dict[str, Any]:
        """두 카메라(`cam1` 주/보조 ROI, `arm_cam` 파지 확인) 실시간 상태 및 융합 판단 요약을 반환한다."""
        c1_ok, ac_ok = False, False
        c1_snap: Dict[str, Any] = {}
        c1_lid_raw: Optional[Dict[str, Any]] = None
        ac_snap: Dict[str, Any] = {}
        c1_err, ac_err = "", ""
        try:
            c1_snap = self.cam1.poll_cup()
            c1_ok = True
            get_cl = getattr(self.cam1, "get_check_lid", None)
            if callable(get_cl):
                try:
                    c1_lid_raw = get_cl()
                except VisionError:
                    c1_lid_raw = None
        except VisionError as e:
            c1_err = str(e)
        try:
            ac_snap = self._poll_fresh_arm()
            ac_ok = True
        except VisionError as e:
            ac_err = str(e)

        belt_action = decide_belt_action(c1_snap) if c1_ok else "CAM1_OFFLINE"
        cam1_lid_eval = (
            evaluate_cam1_check_lid(c1_lid_raw, max_age_sec=self.max_arm_age_sec)
            if isinstance(c1_lid_raw, Mapping)
            else None
        )
        grasp_eval = evaluate_grasp_snapshot(ac_snap, cam1_has_lid=c1_snap.get("has_lid")) if ac_ok else None
        lid_eval = cam1_lid_eval if (cam1_lid_eval is not None and c1_lid_raw and c1_lid_raw.get("has_roi")) else (
            evaluate_lid_removed_snapshot(ac_snap) if ac_ok else None
        )
        return {
            "cam1": {
                "online": c1_ok,
                "error": c1_err,
                "snap": c1_snap,
                "belt_action": belt_action,
                "check_lid": cam1_lid_eval,
            },
            "arm_cam": {"online": ac_ok, "error": ac_err, "snap": ac_snap, "grasp": grasp_eval, "lid_check": lid_eval},
        }


def _fmt_dual_line(s: Dict[str, Any]) -> str:
    c1 = s["cam1"]
    ac = s["arm_cam"]
    c1_s = (
        "OFFLINE"
        if not c1["online"]
        else f"{_raw_field(c1['snap'], 'status')} lid={c1['snap'].get('has_lid')} seq={c1['snap'].get('seq')} -> {c1['belt_action']}"
    )
    cl = c1.get("check_lid")
    cl_s = "-" if not cl else f"{cl.get('action')} (lid={cl.get('has_lid')})"
    ac_s = (
        "OFFLINE"
        if not ac["online"]
        else f"{_raw_field(ac['snap'], 'status')} -> grasp={ac['grasp']['action']}"
    )
    return f"[CAM1] {c1_s:44s} | [CAM1_LID] {cl_s:26s} | [ARM_CAM] {ac_s}"


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="CAM 1 + 암캠 듀얼 비전 실시간 상태 모니터")
    ap.add_argument("--cam1-host", default=None)
    ap.add_argument("--arm-cam-host", default=None)
    ap.add_argument("--watch", action="store_true", help="0.5초마다 듀얼 상태 실시간 출력")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)

    dv = DualVisionClient.from_config(cam1_host=args.cam1_host, arm_cam_host=args.arm_cam_host)
    try:
        while True:
            s = dv.summary()
            print(json.dumps(s, ensure_ascii=False, indent=2) if args.as_json else _fmt_dual_line(s))
            if not args.watch:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
