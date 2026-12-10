"""비전 HTTP 표준 클라이언트 (메인 프로그램 · 팀원 · 상태 확인 공용).

`vision/cam_panel.py` 가 제공하는 평탄 12키 `GET /cup` API 를 외부 패키지 없이
표준 라이브러리(`urllib`)만으로 읽는다 (`interfaces/pi_http.py` 와 동일한 패턴).

팀원(메인 프로그램) 사용 예:
    from vision.vision_client import VisionClient, FakeVisionClient

    cam1 = VisionClient.from_config("cam1")       # CAM 1 (도착·등록 컵 판별, :8765)
    arm_cam = VisionClient.from_config("arm_cam") # 암캠 (뚜껑·위치 오차, :8766)

    if cam1.is_registered_cup():
        # 벨트 정지 후 암캠으로 뚜껑·위치 확인
        lid = arm_cam.has_lid()
        offset, ok = arm_cam.cup_offset()

CLI 상태 확인 (저장소 루트에서):
    python -m vision.vision_client                 # CAM 1 현재 1회 읽기
    python -m vision.vision_client --watch         # 0.5초마다 실시간 표시 (Ctrl+C 종료)
    python -m vision.vision_client --role arm_cam  # 암캠(:8766) 확인
    python -m vision.vision_client --reset-bg      # 원격으로 빈 화면 다시 기억 요청
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

VISION_CONFIG = Path(__file__).resolve().parent / "config.yaml"
DEFAULT_HOST = os.environ.get("VISION_HOST", "127.0.0.1")
DEFAULT_PORT = int(os.environ.get("VISION_PORT", "8765"))
DEFAULT_TIMEOUT = 2.0

CUP_KEYS = (
    "status",
    "is_cup",
    "has_lid",
    "stable",
    "confidence",
    "bbox",
    "center_px",
    "center_norm",
    "width",
    "height",
    "age_sec",
    "seq",
)


def load_runtime_config(path: Path = VISION_CONFIG) -> Dict[str, Any]:
    """`vision/config.yaml` 의 `vision_runtime` 섹션을 읽는다 (yaml 미설치 시 기본값 반환, 중첩 딕셔너리 딥머지)."""
    defaults: Dict[str, Any] = {
        "host": DEFAULT_HOST,
        "shots": 4,
        "cam1": {
            "camera": 2,
            "port": 8765,
            "width": 640,
            "height": 480,
            "fps": 15,
            "bg_free": True,
            "bank": "robot_state/memory/cup_bank.npz",
        },
        "arm_cam": {
            "camera": 3,
            "port": 8766,
            "width": 320,
            "height": 240,
            "fps": 15,
            "bg_free": True,
            "bank": "robot_state/memory/arm_bank.npz",
            "ref_center_norm": [0.5, 0.5],
            "max_offset_norm": 0.15,
        },
    }
    if not path.exists():
        return defaults
    try:
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        rt = raw.get("vision_runtime")
        if isinstance(rt, dict):
            merged: Dict[str, Any] = {}
            for k, v in defaults.items():
                merged[k] = dict(v) if isinstance(v, dict) else v
            for k, v in rt.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k].update(v)
                else:
                    merged[k] = v
            return merged
    except Exception:  # noqa: BLE001 — yaml 없어도 기본값으로 동작
        pass
    return defaults


class VisionError(RuntimeError):
    """비전 패널(cam_panel.py) 연결 실패 또는 응답 오류."""


class VisionClient:
    """`GET /cup` 평탄 12키 HTTP 클라이언트."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        timeout: float = DEFAULT_TIMEOUT,
        ref_center_norm: Tuple[float, float] = (0.5, 0.5),
        max_offset_norm: float = 0.15,
        max_age_sec: float = 1.5,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.base = f"http://{self.host}:{self.port}"
        self.timeout = float(timeout)
        self.ref_center_norm = (float(ref_center_norm[0]), float(ref_center_norm[1]))
        self.max_offset_norm = float(max_offset_norm)
        self.max_age_sec = float(max_age_sec)

    @classmethod
    def from_config(cls, role: str = "cam1", config_path: Path = VISION_CONFIG) -> "VisionClient":
        rt = load_runtime_config(config_path)
        if role not in ("cam1", "arm_cam"):
            raise ValueError(f"role 은 'cam1' 또는 'arm_cam' 이어야 합니다: {role!r}")
        sec = rt.get(role) or {}
        ref = sec.get("ref_center_norm") or [0.5, 0.5]
        raw_host = os.environ.get("VISION_HOST") or str(rt.get("host", DEFAULT_HOST))
        connect_host = "127.0.0.1" if raw_host in ("0.0.0.0", "") else raw_host
        return cls(
            host=connect_host,
            port=int(sec.get("port", 8765 if role == "cam1" else 8766)),
            ref_center_norm=(float(ref[0]), float(ref[1])),
            max_offset_norm=float(sec.get("max_offset_norm", 0.15)),
        )

    def _request(self, path: str, method: str = "GET", body: Optional[dict] = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        attempts = 2 if method == "GET" else 1
        last_err: Optional[Exception] = None
        for i in range(attempts):
            req = urllib.request.Request(self.base + path, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    raw = r.read()
                    if not raw:
                        return {}
                    return json.loads(raw.decode("utf-8"))
            except urllib.error.HTTPError as e:
                raise VisionError(f"{self.base}{path} HTTP 오류 ({e.code}): {e.reason}") from e
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                last_err = e
                if i + 1 < attempts:
                    time.sleep(0.08)
        raise VisionError(
            f"{self.base}{path} 연결 실패: {last_err}. 비전 패널(python -m vision.launch panel --role cam1/arm_cam)이 켜져 있는지 확인하세요."
        ) from last_err

    # ── 원시 12키 읽기 ──────────────────────────────────────────────────
    def get_cup(self) -> Dict[str, Any]:
        """`GET /cup` 평탄 12키 딕셔너리를 반환한다."""
        return self._request("/cup", method="GET")

    def reset_bg(self) -> None:
        """`POST /bg` — 빈 화면을 다시 기억하도록 패널에 요청한다 (컵을 치운 상태에서 호출)."""
        self._request("/bg", method="POST")

    def get_check_lid(self) -> Dict[str, Any]:
        """CAM 1 보조 뚜껑 확인 구역(`GET /check-lid`) 판별 결과를 조회한다."""
        return self._request("/check-lid")

    def set_check_lid_roi(self, roi: Optional[Tuple[float, float, float, float]]) -> Dict[str, Any]:
        """CAM 1 보조 뚜껑 확인 구역(`POST /check-lid-roi`)을 설정하거나 해제한다 (`None`=해제)."""
        payload = {"roi": None if roi is None else [float(v) for v in roi]}
        return self._request("/check-lid-roi", method="POST", body=payload)

    # ── 제어기용 간편 헬퍼 ──────────────────────────────────────────────
    def _is_fresh_stable(self, d: Dict[str, Any]) -> bool:
        age = d.get("age_sec")
        if age is None:
            return False
        return bool(d.get("stable")) and float(age) <= self.max_age_sec

    def poll_cup(self, ref_center_norm: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
        """단일 `GET /cup` 스냅샷으로 컵 여부·뚜껑·위치 오차·seq를 원자적으로 파싱해 TOCTOU를 방지한다."""
        d = self.get_cup()
        fresh = self._is_fresh_stable(d)
        is_cup = fresh and bool(d.get("is_cup"))
        lid_val = d.get("has_lid")
        has_lid = None if (not is_cup or lid_val is None) else bool(lid_val)
        c = d.get("center_norm")
        offset: Optional[Tuple[float, float]] = None
        offset_ok = False
        if is_cup and isinstance(c, (list, tuple)) and len(c) == 2:
            rx, ry = self.ref_center_norm if ref_center_norm is None else ref_center_norm
            dx = round(float(c[0]) - float(rx), 4)
            dy = round(float(c[1]) - float(ry), 4)
            offset = (dx, dy)
            offset_ok = math.hypot(dx, dy) <= self.max_offset_norm
        return {
            "raw": d,
            "fresh_stable": fresh,
            "is_cup": is_cup,
            "is_other_trash": fresh and d.get("status") == "OTHER_TRASH",
            "has_lid": has_lid,
            "offset": offset,
            "offset_ok": offset_ok,
            "seq": int(d.get("seq", 0) or 0),
        }

    def is_registered_cup(self, data: Optional[Dict[str, Any]] = None) -> bool:
        """연속 3회 확정된 등록 음료 컵이면 True (CAM 1 → 벨트 정지 조건)."""
        d = self.get_cup() if data is None else data
        return self._is_fresh_stable(d) and bool(d.get("is_cup"))

    def is_other_trash(self, data: Optional[Dict[str, Any]] = None) -> bool:
        """연속 3회 확정된 기타 쓰레기면 True (벨트 통과)."""
        d = self.get_cup() if data is None else data
        return self._is_fresh_stable(d) and d.get("status") == "OTHER_TRASH"

    def has_lid(self, data: Optional[Dict[str, Any]] = None) -> Optional[bool]:
        """확정된 등록 컵의 뚜껑 유무(True/False). 미확정·빈 화면이면 None."""
        d = self.get_cup() if data is None else data
        if not (self._is_fresh_stable(d) and bool(d.get("is_cup"))):
            return None
        val = d.get("has_lid")
        return None if val is None else bool(val)

    def cup_offset(
        self,
        ref_center_norm: Optional[Tuple[float, float]] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[Tuple[float, float]], bool]:
        """티칭 기준점 대비 정규화 오차 `(dx, dy)` 와 허용 범위 내 여부(`ok`)를 반환한다."""
        d = self.get_cup() if data is None else data
        c = d.get("center_norm")
        if not (self._is_fresh_stable(d) and bool(d.get("is_cup")) and isinstance(c, (list, tuple)) and len(c) == 2):
            return None, False
        rx, ry = self.ref_center_norm if ref_center_norm is None else ref_center_norm
        dx = round(float(c[0]) - float(rx), 4)
        dy = round(float(c[1]) - float(ry), 4)
        ok = math.hypot(dx, dy) <= self.max_offset_norm
        return (dx, dy), ok

    def get_offset(self) -> Dict[str, Any]:
        """`GET /offset` — 기준점 대비 컵 위치 차이(cm, #110)·정규화 오차 및 온라인 RLS 권장 보정각을 읽는다."""
        return self._request("/offset", method="GET")

    def calibrate_pickup_scale(
        self,
        *,
        known_dx_cm: float = 0.0,
        known_dy_cm: float = 0.0,
        px_per_cm_x: Optional[float] = None,
        px_per_cm_y: Optional[float] = None,
        sign_x: Optional[int] = None,
        sign_y: Optional[int] = None,
        swap_xy: Optional[bool] = None,
        max_offset_cm: Optional[float] = None,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """`POST /pickup-scale` — 실측 cm 이동 또는 명시 비율로 px->cm 스케일을 보정한다 (#110)."""
        body: Dict[str, Any] = {
            "known_dx_cm": float(known_dx_cm),
            "known_dy_cm": float(known_dy_cm),
            "reset": bool(reset),
        }
        if px_per_cm_x is not None:
            body["px_per_cm_x"] = float(px_per_cm_x)
        if px_per_cm_y is not None:
            body["px_per_cm_y"] = float(px_per_cm_y)
        if sign_x is not None:
            body["sign_x"] = int(sign_x)
        if sign_y is not None:
            body["sign_y"] = int(sign_y)
        if swap_xy is not None:
            body["swap_xy"] = bool(swap_xy)
        if max_offset_cm is not None:
            body["max_offset_cm"] = float(max_offset_cm)
        return self._request("/pickup-scale", method="POST", body=body)

    def set_pickup_ref(
        self,
        ref_center_norm: Optional[Tuple[float, float]] = None,
        clear: bool = False,
        max_offset_norm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """`POST /pickup-ref` — 현재 감지 컵 또는 지정 좌표를 픽업 기준점으로 저장/해제한다."""
        body: Dict[str, Any] = {"clear": bool(clear)}
        if ref_center_norm is not None:
            body["ref_center_norm"] = [float(ref_center_norm[0]), float(ref_center_norm[1])]
        if max_offset_norm is not None:
            body["max_offset_norm"] = float(max_offset_norm)
        return self._request("/pickup-ref", method="POST", body=body)

    def report_pickup_feedback(
        self,
        offset_norm: Optional[Tuple[float, float]],
        delta_deg: Optional[Dict[Any, float]] = None,
        succeeded: bool = True,
        attempt: int = 0,
        reset: bool = False,
    ) -> Dict[str, Any]:
        """`POST /pickup-feedback` — 파지 성공 시 RLS 학습 갱신, 실패 시 다음 재시도 탐색 보정각을 요청한다."""
        body: Dict[str, Any] = {
            "succeeded": bool(succeeded),
            "attempt": int(attempt),
            "reset": bool(reset),
        }
        if offset_norm is not None:
            body["offset_norm"] = [float(offset_norm[0]), float(offset_norm[1])]
        if delta_deg is not None:
            body["delta_deg"] = {str(k): float(v) for k, v in delta_deg.items()}
        return self._request("/pickup-feedback", method="POST", body=body)


class FakeVisionClient(VisionClient):
    """카메라·패널 없이 메인 프로그램(#42) 흐름을 테스트하는 가짜 비전 클라이언트."""

    def __init__(self, initial: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._state: Dict[str, Any] = {
            "status": "EMPTY",
            "is_cup": False,
            "has_lid": None,
            "stable": True,
            "confidence": 1.0,
            "bbox": None,
            "center_px": None,
            "center_norm": None,
            "width": 0,
            "height": 0,
            "age_sec": 0.05,
            "seq": 0,
        }
        if initial:
            self._state.update(initial)
        self._check_lid: Dict[str, Any] = {
            "has_roi": False,
            "roi": None,
            "status": "UNKNOWN",
            "is_cup": False,
            "has_lid": None,
            "lid_removed": False,
            "stable": False,
            "confidence": 0.0,
            "seq": 0,
            "age_sec": 0.05,
            "using_dedicated_bank": False,
        }

    def set(self, **fields: Any) -> None:
        self._state.update(fields)

    def set_check_lid(self, **fields: Any) -> None:
        self._check_lid.update(fields)

    def get_cup(self) -> Dict[str, Any]:
        return dict(self._state)

    def get_check_lid(self) -> Dict[str, Any]:
        return dict(self._check_lid)

    def set_check_lid_roi(self, roi: Optional[Tuple[float, float, float, float]]) -> Dict[str, Any]:
        r = None if roi is None else [float(v) for v in roi]
        self._check_lid["has_roi"] = r is not None
        self._check_lid["roi"] = r
        return {"ok": True, "roi": r}

    def reset_bg(self) -> None:
        self.set(status="EMPTY", is_cup=False, has_lid=None, stable=False, bbox=None, center_px=None, center_norm=None)

    def get_offset(self) -> Dict[str, Any]:
        from vision.pickup_offset import CmScaleConfig, PickupRef, compute_offset_payload

        ref = PickupRef(ref_center_norm=self.ref_center_norm, max_offset_norm=self.max_offset_norm)
        scale = CmScaleConfig(px_per_cm_x=24.0, px_per_cm_y=24.0, max_offset_cm=3.0, calibrated=True)
        return compute_offset_payload(self._state, ref, cm_scale=scale, frame_wh=(320, 240))


def _format_line(d: Dict[str, Any]) -> str:
    lid = "-" if d.get("has_lid") is None else ("뚜껑 O" if d["has_lid"] else "뚜껑 X")
    st = "확정" if d.get("stable") else "대기"
    cn = d.get("center_norm")
    pos = f"({cn[0]:.2f},{cn[1]:.2f})" if isinstance(cn, (list, tuple)) and len(cn) == 2 else "-"
    return (
        f"[{st}] {str(d.get('status', '?')):20s} seq={int(d.get('seq', 0))} cup={str(bool(d.get('is_cup'))):5s} "
        f"{lid:5s} conf={float(d.get('confidence', 0.0)):.2f} pos={pos:11s} age={float(d.get('age_sec', 0.0)):.2f}s"
    )


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="비전 HTTP(GET /cup) 표준 클라이언트 확인 도구")
    ap.add_argument("--role", choices=("cam1", "arm_cam"), default="cam1", help="config.yaml 설정 이름")
    ap.add_argument("--host", default=None, help="호스트 덮어쓰기")
    ap.add_argument("--port", type=int, default=None, help="포트 덮어쓰기")
    ap.add_argument("--watch", action="store_true", help="0.5초마다 실시간 출력 (Ctrl+C 종료)")
    ap.add_argument("--reset-bg", action="store_true", help="패널에 빈 화면 다시 기억 요청")
    ap.add_argument("--json", action="store_true", dest="as_json", help="원본 12키 JSON 그대로 출력")
    args = ap.parse_args(argv)

    client = VisionClient.from_config(args.role)
    if args.host:
        client.host = args.host
    if args.port:
        client.port = args.port
    client.base = f"http://{client.host}:{client.port}"

    try:
        if args.reset_bg:
            client.reset_bg()
            print(f"빈 화면 다시 기억 요청 완료: {client.base}/bg")
            return 0
        if args.watch:
            print(f"연결: {client.base}/cup  (끝내려면 Ctrl+C)")
            while True:
                d = client.get_cup()
                print(json.dumps(d, ensure_ascii=False) if args.as_json else _format_line(d))
                time.sleep(0.5)
        d = client.get_cup()
        print(json.dumps(d, ensure_ascii=False, indent=2) if args.as_json else f"{client.base}/cup → {_format_line(d)}")
        return 0
    except KeyboardInterrupt:
        print("\n종료")
        return 0
    except VisionError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
