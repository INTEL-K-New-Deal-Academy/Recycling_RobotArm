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
    PickupOffsetRLS,
    PickupRef,
    PickupRLSConfig,
    load_pickup_ref,
    save_pickup_ref,
)
from vision.vision_client import CUP_KEYS, VisionClient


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


if __name__ == "__main__":
    unittest.main()
