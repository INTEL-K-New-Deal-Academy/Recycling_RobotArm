"""컨베이어 조기·지연 정지 오차 측정 + 온라인 RLS 보정(`vision/pickup_offset.py` + `cam_panel` HTTP) 단위 시험."""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision.cam_panel import Panel, make_handler
from vision.pickup_offset import (
    PICKUP_JOINTS,
    CmScaleConfig,
    PickupOffsetRLS,
    PickupRef,
    PickupRLSConfig,
    calibrate_scale_from_shift,
    compute_offset_payload,
    load_cm_scale,
    load_pickup_ref,
    save_cm_scale,
    save_pickup_ref,
)
from vision.vision_client import CUP_KEYS, FakeVisionClient, VisionClient


class TestPickupOffsetAndRLS(unittest.TestCase):
    def test_pickup_ref_atomic_save_load_and_clear(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pickup_ref_cam1.json"
            self.assertIsNone(load_pickup_ref(p))
            ref = PickupRef(ref_center_norm=(0.52, 0.48), max_offset_norm=0.14, mm_per_norm_x=300.0)
            save_pickup_ref(p, ref)
            loaded = load_pickup_ref(p)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.ref_center_norm, (0.52, 0.48))
            self.assertAlmostEqual(loaded.max_offset_norm, 0.14, places=3)
            self.assertAlmostEqual(loaded.mm_per_norm_x, 300.0, places=1)
            save_pickup_ref(p, None)
            self.assertIsNone(load_pickup_ref(p))

    def test_pickup_rls_learns_early_stop_interpolates_clamps_and_never_touches_gripper(self) -> None:
        rls = PickupOffsetRLS(PickupRLSConfig(max_corr_deg=8.0))
        # 물리 법칙: 베이스(J1) = 40 * dx, 어깨(J2) = -10 * dy
        rls.update((-0.10, 0.0), {1: -4.0, 2: 0.0, 3: 0.0, 4: 0.0})
        rls.update((-0.10, 0.0), {1: -4.0, 2: 0.0, 3: 0.0, 4: 0.0})
        rls.update((+0.08, 0.0), {1: +3.2, 2: 0.0, 3: 0.0, 4: 0.0})

        # 1) 정위치(0, 0)는 오염되지 않고 0° 근처 유지
        p0 = rls.predict((0.0, 0.0))
        self.assertEqual(tuple(p0.keys()), PICKUP_JOINTS)
        self.assertNotIn(6, p0)
        self.assertLess(abs(p0[1]), 0.4)

        # 2) 한 번도 안 본 중간 조기 정지(dx=-0.05 -> 정답 -2.0°) 선형 보간
        pmid = rls.predict((-0.05, 0.0))
        self.assertAlmostEqual(pmid[1], -2.0, delta=0.5)

        # 3) 안전 클램프(±8°) & 파일 저장/손상 복구 & 스냅백(0.0)
        p_far = rls.predict((-0.90, 0.0))
        self.assertLessEqual(abs(p_far[1]), 8.0)

        with tempfile.TemporaryDirectory() as td:
            f_ok = Path(td) / "pickup_rls.json"
            rls.save(f_ok)
            restored = PickupOffsetRLS.load(f_ok)
            self.assertEqual(restored.n_updates, 3)
            self.assertAlmostEqual(restored.predict((-0.05, 0.0))[1], pmid[1], places=2)

            f_bad = Path(td) / "bad.json"
            f_bad.write_text("{broken", encoding="utf-8")
            self.assertEqual(PickupOffsetRLS.load(f_bad).n_updates, 0)

        self.assertEqual(rls.reset(), 0.0)
        self.assertEqual(rls.predict((-0.10, 0.0))[1], 0.0)

    def test_http_offset_ref_and_closed_loop_feedback_keeps_12key_cup_contract(self) -> None:
        p = Panel(cam_index=2, fake=True, width=640, height=480, bank=Path("nonexistent.npz"), follow=True, role="cam1")
        # 1) 티칭 정위치 컵 확정 -> 1클릭 기준점 저장
        for _ in range(3):
            p._update_cup("paper_cup_with_lid", True, 0.92, True, bbox128=(44, 30, 84, 100), center128=(64.0, 65.0))

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(p))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cli = VisionClient(host="127.0.0.1", port=port)
            # GET /cup 평탄 12키 계약 무변경 확인
            cup_d = cli.get_cup()
            self.assertEqual(set(cup_d.keys()), set(CUP_KEYS))

            # 1클릭 기준점 저장 (POST /pickup-ref)
            r_ref = cli.set_pickup_ref()
            self.assertTrue(r_ref["has_ref"])
            ref_xy = r_ref["ref"]["ref_center_norm"]
            self.assertAlmostEqual(ref_xy[0], 0.5, places=2)

            # 벨트가 일찍 멈춤(x=51.2/128 = 0.40 -> dx = -0.10)
            for _ in range(3):
                p._update_cup("paper_cup_with_lid", True, 0.91, True, bbox128=(31, 30, 71, 100), center128=(51.2, 65.0))

            off0 = cli.get_offset()
            self.assertTrue(off0["has_ref"])
            self.assertTrue(off0["in_range"])
            self.assertAlmostEqual(off0["offset_norm"][0], -0.10, places=2)
            self.assertEqual(off0["rls_updates"], 0)

            # 1차 시도 실패 피드백 -> RLS 오염 없이 다음 재시도 탐색각(음수 방향 -2.5°) 제안
            fb_fail = cli.report_pickup_feedback(off0["offset_norm"], succeeded=False, attempt=0)
            self.assertFalse(fb_fail["updated"])
            self.assertEqual(fb_fail["n_updates"], 0)
            self.assertLess(fb_fail["next_delta_deg"]["1"], 0.0)

            # 재시도 성공 피드백 -> RLS 즉시 갱신 & GET /offset 권장각 반영
            fb_ok = cli.report_pickup_feedback(off0["offset_norm"], delta_deg={"1": -4.0, "2": 0.0, "3": 0.0, "4": 0.0}, succeeded=True)
            self.assertTrue(fb_ok["updated"])
            self.assertEqual(fb_ok["n_updates"], 1)

            off1 = cli.get_offset()
            self.assertEqual(off1["rls_updates"], 1)
            self.assertLess(off1["suggested_delta_deg"]["1"], -2.5)

            # 리셋 스냅백
            fb_rst = cli.report_pickup_feedback(None, reset=True)
            self.assertTrue(fb_rst["reset"])
            self.assertEqual(cli.get_offset()["suggested_delta_deg"]["1"], 0.0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_issue110_cm_scale_calibration_range_and_arm_cam_http_contract(self) -> None:
        """이슈 #110: 팔캠 컵 위치 차이(cm) 산출, 2cm 1클릭 보정, ±3cm 초과 차단, config.yaml 로드, HTTP 계약 검증."""
        import json
        import urllib.request

        # 1) vision/config.yaml 에서 arm_cam / cam1 offset_cm 설정 로드 검증
        arm_cfg = load_cm_scale("arm_cam", use_override=False)
        cam1_cfg = load_cm_scale("cam1", use_override=False)
        self.assertGreater(arm_cfg.px_per_cm_x, 5.0)
        self.assertAlmostEqual(arm_cfg.max_offset_cm, 3.0, places=2)
        self.assertGreater(cam1_cfg.px_per_cm_x, 5.0)

        # 2) 픽셀 이동으로 px_per_cm + 축 부호 + swap_xy 자동 보정 검증
        sc_norm = calibrate_scale_from_shift((160.0, 120.0), (208.0, 121.0), known_dx_cm=2.0)
        self.assertAlmostEqual(sc_norm.px_per_cm_x, 24.0, places=2)
        self.assertEqual(sc_norm.sign_x, 1)
        self.assertFalse(sc_norm.swap_xy)
        self.assertTrue(sc_norm.calibrated)
        self.assertEqual(sc_norm.pixels_to_cm(24.0, -12.0), (1.0, -0.5))

        # 세로축 이동(swap_xy=True) 및 음수 부호 자동 판별
        sc_swap = calibrate_scale_from_shift((160.0, 120.0), (161.0, 80.0), known_dx_cm=2.0)
        self.assertTrue(sc_swap.swap_xy)
        self.assertEqual(sc_swap.sign_x, -1)
        self.assertAlmostEqual(sc_swap.px_per_cm_x, 20.0, places=2)
        self.assertEqual(sc_swap.pixels_to_cm(0.0, -20.0), (1.0, 0.0))

        # 너무 작은 픽셀 변화(<2px) 거부
        with self.assertRaises(ValueError):
            calibrate_scale_from_shift((160.0, 120.0), (160.5, 120.0), known_dx_cm=2.0)

        # 저장/로드 원자성
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "cm_scale_arm_cam.json"
            save_cm_scale(sp, sc_norm)
            loaded = load_cm_scale("arm_cam", override_path=sp, use_override=True)
            self.assertAlmostEqual(loaded.px_per_cm_x, 24.0, places=2)
            self.assertTrue(loaded.calibrated)

        # 3) arm_cam Panel(:8766 역할, 320x240) HTTP 실동작 검증:
        #    기준점 저장 -> +2cm 보정 -> ±1/±2cm(뚜껑 O/X) 판별 -> +3.5cm 초과 시 ok=False -> /cup 12키 불변
        p = Panel(cam_index=3, fake=True, width=320, height=240, bank=Path("nonexistent.npz"), follow=True, role="arm_cam")
        # 정위치(center_px=(160, 120), center128=(64, 64))
        for _ in range(3):
            p._update_cup("paper_cup_with_lid", True, 0.94, True, bbox128=(44, 30, 84, 98), center128=(64.0, 64.0), frame_wh=(320, 240))

        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(p))
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cli = VisionClient(host="127.0.0.1", port=port)
            # 기준점 저장 전에는 ok=False
            self.assertFalse(cli.get_offset()["ok"])

            # 기준점 저장
            ref_res = cli.set_pickup_ref()
            self.assertTrue(ref_res["has_ref"])
            self.assertEqual(ref_res["ref"]["ref_center_px"], [160.0, 120.0])

            # 컵을 +2.0cm(= +40px -> x=200px -> u=80.0/128) 옮기고 1클릭 보정 -> 20 px/cm 학습
            for _ in range(3):
                p._update_cup("paper_cup_with_lid", True, 0.93, True, bbox128=(60, 30, 100, 98), center128=(80.0, 64.0), frame_wh=(320, 240))
            cal = cli.calibrate_pickup_scale(known_dx_cm=2.0)
            self.assertTrue(cal["ok"])
            self.assertAlmostEqual(cal["scale"]["px_per_cm_x"], 20.0, places=1)
            self.assertTrue(cal["scale"]["calibrated"])

            # ±1cm, ±2cm (뚜껑 O / 뚜껑 X 모두) 정확 판별 확인
            for true_dx, true_dy, status, lid in [
                (+1.0, 0.0, "paper_cup_with_lid", True),
                (-1.0, +0.5, "paper_cup_no_lid", False),
                (+2.0, -0.5, "paper_cup_no_lid", False),
                (-2.0, 0.0, "cup_present", None),
            ]:
                cx_px = 160.0 + true_dx * 20.0
                cy_px = 120.0 + true_dy * 20.0
                u = cx_px / 320.0 * 128.0
                v = cy_px / 240.0 * 128.0
                for _ in range(3):
                    p._update_cup(status, lid, 0.93, True, bbox128=(int(u - 16), int(v - 25), int(u + 16), int(v + 25)), center128=(u, v), frame_wh=(320, 240))
                off = cli.get_offset()
                for req_key in ("ok", "dx_cm", "dy_cm", "confidence", "stable", "seq", "time"):
                    self.assertIn(req_key, off)
                self.assertTrue(off["ok"], f"expected ok=True for {(true_dx, true_dy)}, got {off}")
                self.assertAlmostEqual(off["dx_cm"], true_dx, delta=0.1)
                self.assertAlmostEqual(off["dy_cm"], true_dy, delta=0.1)
                self.assertTrue(off["stable"])

            # /cup-offset 별칭 엔드포인트도 동일 계약 반환
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/cup-offset", timeout=3.0) as r:
                alias_d = json.loads(r.read().decode("utf-8"))
            self.assertTrue(alias_d["ok"])
            self.assertAlmostEqual(alias_d["dx_cm"], -2.0, delta=0.1)

            # 허용 범위(3.0cm) 초과(+3.5cm = +70px -> x=230px) -> ok=False + 이유 안내
            u_far = 230.0 / 320.0 * 128.0
            for _ in range(3):
                p._update_cup("paper_cup_with_lid", True, 0.92, True, bbox128=(int(u_far - 16), 30, int(u_far + 16), 98), center128=(u_far, 64.0), frame_wh=(320, 240))
            off_far = cli.get_offset()
            self.assertFalse(off_far["ok"])
            self.assertFalse(off_far["in_range_cm"])
            self.assertAlmostEqual(off_far["dx_cm"], 3.5, delta=0.1)
            self.assertIn("허용 범위 초과", off_far["reason"])

            # 오래된 프레임(age_sec > 0.6) -> ok=False
            stale_out = compute_offset_payload(
                {"is_cup": True, "stable": True, "confidence": 0.93, "seq": 5, "age_sec": 1.2, "center_norm": [0.5, 0.5], "center_px": [160.0, 120.0]},
                PickupRef(ref_center_norm=(0.5, 0.5), ref_center_px=(160.0, 120.0)),
                cm_scale=CmScaleConfig(px_per_cm_x=20.0, px_per_cm_y=20.0, max_offset_cm=3.0, max_age_sec=0.6),
            )
            self.assertFalse(stale_out["ok"])

            # GET /cup 12키 계약 100% 불변
            self.assertEqual(set(cli.get_cup().keys()), set(CUP_KEYS))

            # FakeVisionClient 도 #110 키 반환 (이슈 #111 C쪽 fake 테스트용)
            fc = FakeVisionClient()
            fc.set(status="cup_present", is_cup=True, stable=True, confidence=0.91, seq=7, age_sec=0.05, center_norm=[0.575, 0.5], center_px=[184.0, 120.0])
            foff = fc.get_offset()
            self.assertTrue(foff["ok"])
            self.assertAlmostEqual(foff["dx_cm"], 1.0, delta=0.05)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
