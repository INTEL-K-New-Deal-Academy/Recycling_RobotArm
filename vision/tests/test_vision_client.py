"""표준 비전 HTTP 클라이언트(`vision/vision_client.py`) 및 런처(`vision/launch.py`) 단위 시험."""
from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision.launch import build_enroll_cmds, build_panel_cmd
from vision.vision_client import CUP_KEYS, FakeVisionClient, VisionClient, VisionError


class TestVisionClientAndLauncher(unittest.TestCase):
    def test_http_client_reads_11key_cup_and_resets_bg(self) -> None:
        state = {
            "cup": {
                "status": "paper_cup_with_lid",
                "is_cup": True,
                "has_lid": True,
                "stable": True,
                "confidence": 0.91,
                "bbox": [100, 80, 220, 260],
                "center_px": [160.0, 170.0],
                "center_norm": [0.55, 0.45],
                "width": 120,
                "height": 180,
                "age_sec": 0.1,
                "seq": 1,
            },
            "bg_resets": 0,
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path == "/cup":
                    body = json.dumps(state["cup"]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_error(404)

            def do_POST(self):
                if self.path == "/bg":
                    state["bg_resets"] += 1
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_error(404)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            cli = VisionClient(host="127.0.0.1", port=port, ref_center_norm=(0.5, 0.5), max_offset_norm=0.15)
            d = cli.get_cup()
            self.assertEqual(set(d.keys()), set(CUP_KEYS))
            self.assertTrue(cli.is_registered_cup())
            self.assertFalse(cli.is_other_trash())
            self.assertTrue(cli.has_lid())
            offset, ok = cli.cup_offset()
            self.assertEqual(offset, (0.05, -0.05))
            self.assertTrue(ok)

            # 허용 오차 초과
            state["cup"]["center_norm"] = [0.85, 0.5]
            offset2, ok2 = cli.cup_offset()
            self.assertEqual(offset2, (0.35, 0.0))
            self.assertFalse(ok2)

            # 오래된 스냅샷(age_sec > 1.5) 은 미확정으로 거절
            state["cup"]["age_sec"] = 2.0
            self.assertFalse(cli.is_registered_cup())
            self.assertIsNone(cli.has_lid())

            # POST /bg (204)
            cli.reset_bg()
            self.assertEqual(state["bg_resets"], 1)
        finally:
            srv.shutdown()
            srv.server_close()

        # 닫힌 포트 연결 시 VisionError
        with self.assertRaises(VisionError):
            cli.get_cup()

    def test_fake_client_and_launcher_commands(self) -> None:
        fake = FakeVisionClient()
        self.assertFalse(fake.is_registered_cup())
        fake.set(status="paper_cup_no_lid", is_cup=True, has_lid=False, stable=True, center_norm=[0.52, 0.49])
        self.assertTrue(fake.is_registered_cup())
        self.assertFalse(fake.has_lid())
        off, ok = fake.cup_offset((0.5, 0.5))
        self.assertEqual(off, (0.02, -0.01))
        self.assertTrue(ok)

        c1 = VisionClient.from_config("cam1")
        self.assertEqual(c1.port, 8765)
        c2 = VisionClient.from_config("arm_cam")
        self.assertEqual(c2.port, 8766)

        panel_cmd = build_panel_cmd("cam1")
        self.assertIn("vision.cam_panel", panel_cmd)
        self.assertIn("8765", panel_cmd)
        paper_cmds = build_enroll_cmds("cam1", "paper")
        self.assertEqual(len(paper_cmds), 2)
        self.assertIn("paper_cup_with_lid", paper_cmds[0])
        self.assertIn("paper_cup_no_lid", paper_cmds[1])
        self.assertIn("--negative", build_enroll_cmds("cam1", "negative")[0])

    def test_cam_panel_switch_camera_guards(self) -> None:
        from vision.cam_panel import Panel

        p = Panel(cam_index=0, fake=True, width=160, height=120, bank=Path("robot_state/memory/nonexistent.npz"))
        self.assertEqual(p.state()["cam_index"], 0)
        with self.assertRaises(ValueError):
            p.switch_camera(1)  # fake 모드에서는 전환 거부
        p.fake = False
        with self.assertRaises(ValueError):
            p.switch_camera(99)  # 0~15 범위 초과 거부
        if p.cam is not None:
            p.cam.release()

    def test_auto_bg_guard_recovers_camera_bump_but_protects_cup_and_trash(self) -> None:
        import numpy as np
        from vision.cam_panel import AutoBgGuard

        g = AutoBgGuard(hold_sec=2.0)
        bg = np.full((128, 128, 3), 80, dtype=np.uint8)

        # 1) 카메라가 크게 들려서 ROI 테두리 전체가 바뀌고 정지 유지 -> 2.0초 후 자동 BG 재기억 발동
        bumped = np.full((128, 128, 3), 160, dtype=np.uint8)
        self.assertFalse(g.observe(bumped, bg, is_cup=False, status="OTHER_TRASH", now=0.0))
        self.assertFalse(g.observe(bumped, bg, is_cup=False, status="OTHER_TRASH", now=1.0))
        self.assertFalse(g.observe(bumped, bg, is_cup=False, status="OTHER_TRASH", now=2.5))
        self.assertTrue(g.observe(bumped, bg, is_cup=False, status="OTHER_TRASH", now=3.1))

        # 2) 중앙에 팝콘통(큰 이물질)이 정지해 있어도 테두리 배경은 그대로 -> 절대 BG로 흡수 안 함
        popcorn = bg.copy()
        popcorn[28:124, 24:104] = 220
        for t in (0.0, 1.0, 2.5, 4.0, 6.0):
            self.assertFalse(g.observe(popcorn, bg, is_cup=False, status="OTHER_TRASH", now=t))

        # 3) 등록 컵(is_cup=True)이면 테두리가 어긋나도 절대 리셋 안 함
        for t in (0.0, 1.0, 3.0, 5.0):
            self.assertFalse(g.observe(bumped, bg, is_cup=True, status="paper_cup_with_lid", now=t))

        # 4) 손이 흔들리는 중(프레임 간 motion >= 6.0)이면 리셋 안 함
        bumped_alt = np.full((128, 128, 3), 185, dtype=np.uint8)
        for i in range(8):
            frame = bumped if i % 2 == 0 else bumped_alt
            self.assertFalse(g.observe(frame, bg, is_cup=False, status="OTHER_TRASH", now=float(i)))

    def test_optional_10fps_recording_throttles_and_saves_mp4(self) -> None:
        import tempfile
        import numpy as np
        from vision.cam_panel import Panel

        p = Panel(cam_index=2, fake=True, width=160, height=120, bank=Path("robot_state/memory/nonexistent.npz"))
        try:
            with tempfile.TemporaryDirectory() as td:
                r_start = p.set_recording(True, fps=10.0, out_dir=Path(td))
                self.assertTrue(r_start["recording"])
                frame = np.full((120, 160, 3), 120, dtype=np.uint8)
                # 30fps(0.033s 간격)으로 0.5초 동안 15프레임 공급 -> 드리프트 없이 정확히 10fps(5프레임) 기록
                for i in range(15):
                    p._maybe_record_frame(frame, now=100.0 + i * 0.033)
                r_stop = p.set_recording(False)
                self.assertFalse(r_stop["recording"])
                self.assertEqual(r_stop["frames"], 5)
                saved = Path(r_stop["path"])
                annot = Path(r_stop["annot_path"])
                jsonl = Path(r_stop["jsonl_path"])
                self.assertTrue(saved.exists() and saved.stat().st_size > 0)
                self.assertTrue(annot.exists() and annot.stat().st_size > 0)
                lines = [json.loads(x) for x in jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
                self.assertEqual(len(lines), 5)
                self.assertEqual(set(lines[0]["cup"].keys()), set(CUP_KEYS))
        finally:
            if p.cam is not None:
                p.cam.release()

    def test_seq_increments_only_for_new_objects(self) -> None:
        from vision.cam_panel import Panel

        p = Panel(cam_index=0, fake=True, width=640, height=480, bank=Path("nonexistent.npz"), follow=True)
        self.assertEqual(p.cup_state()["seq"], 0)

        # 1) 컵 A 도착 (3연속 확정) -> seq=1
        for _ in range(3):
            p._update_cup("paper_cup_with_lid", True, 0.90, True, bbox128=(40, 30, 88, 100), center128=(64.0, 65.0))
        st1 = p.cup_state()
        self.assertTrue(st1["stable"] and st1["is_cup"])
        self.assertEqual(st1["seq"], 1)

        # 2) 벨트 정지 상태(컵 A 그대로 머무름) -> 몇 번 폴링해도 seq=1 유지
        for _ in range(5):
            p._update_cup("paper_cup_with_lid", True, 0.89, True, bbox128=(41, 30, 89, 100), center128=(65.0, 65.0))
        self.assertEqual(p.cup_state()["seq"], 1)

        # 3) 1프레임 깜빡임 후 재확정 -> 여전히 같은 컵(seq=1)
        p._update_cup("OTHER_TRASH", None, 0.40, False, bbox128=(41, 30, 89, 100), center128=(65.0, 65.0))
        for _ in range(3):
            p._update_cup("paper_cup_with_lid", True, 0.91, True, bbox128=(40, 30, 88, 100), center128=(64.0, 65.0))
        self.assertEqual(p.cup_state()["seq"], 1)

        # 4) 빈 벨트 확정 -> seq는 1 유지, 다음 물체 대기 상태
        for _ in range(3):
            p._update_cup("EMPTY", None, 1.0, False, bbox128=(0, 0, 0, 0))
        st_e = p.cup_state()
        self.assertEqual(st_e["status"], "EMPTY")
        self.assertEqual(st_e["seq"], 1)

        # 5) 컵 B 도착 -> seq=2
        for _ in range(3):
            p._update_cup("paper_cup_no_lid", False, 0.88, True, bbox128=(80, 30, 120, 100), center128=(100.0, 65.0))
        self.assertEqual(p.cup_state()["seq"], 2)

        # 6) EMPTY 없이 반대편에서 컵 C 바로 진입(중심 크게 점프) -> seq=3
        for _ in range(3):
            p._update_cup("paper_cup_no_lid", False, 0.87, True, bbox128=(8, 30, 48, 100), center128=(28.0, 65.0))
        self.assertEqual(p.cup_state()["seq"], 3)

        # 7) EMPTY 없이 쓰레기 통과 직후 컵 D 진입 -> seq=4
        for _ in range(3):
            p._update_cup("OTHER_TRASH", None, 0.70, False, bbox128=(10, 30, 48, 100), center128=(29.0, 65.0))
        for _ in range(3):
            p._update_cup("paper_cup_with_lid", True, 0.92, True, bbox128=(12, 30, 50, 100), center128=(31.0, 65.0))
        self.assertEqual(p.cup_state()["seq"], 4)

        # 8) /bg 리셋·오래된 만료에도 seq는 절대 0으로 초기화되지 않고 유지
        p.request_bg_reset()
        self.assertEqual(p.cup_state()["seq"], 4)

    def test_live_1click_enroll_cup_and_negative_saves_bank(self) -> None:
        import tempfile
        import numpy as np
        from vision.cam_panel import Panel

        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "live_cup_bank.npz"
            p = Panel(cam_index=2, fake=True, width=160, height=120, bank=bank_path)
            try:
                bg = np.full((120, 160, 3), (220, 222, 224), dtype=np.uint8)
                bg[86:120, :] = (42, 76, 64)
                p.clf.reset_background([bg, bg, bg])

                # 1) 뚜껑O 종이컵 1클릭 실시간 등록 -> 즉시 파일 저장 + 판별 통과
                cup = bg.copy()
                cup[40:108, 56:104] = (205, 28, 32)
                cup[30:42, 54:106] = (242, 242, 245)
                cup[8:30, 78:82] = (18, 18, 22)
                for _ in range(4):
                    p._recent_rgb.append(cup.copy())
                r_cup = p.enroll_live("paper_cup_with_lid", replace=True)
                self.assertTrue(r_cup["ok"])
                self.assertTrue(r_cup["is_cup"])
                self.assertTrue(bank_path.exists())
                self.assertEqual(p.clf.predict(cup).status, "paper_cup_with_lid")

                # 2) 오답 물체 1클릭 [✕ 컵 아님] 학습 -> 즉시 OTHER_TRASH 차단, 기존 컵 유지
                can = bg.copy()
                can[44:108, 58:102] = (195, 24, 28)
                can[44:108, 70:78] = (248, 248, 250)
                can[36:45, 58:102] = (175, 178, 182)
                p._recent_rgb.clear()
                for _ in range(4):
                    p._recent_rgb.append(can.copy())
                r_neg = p.enroll_live("not_cup", replace=False)
                self.assertTrue(r_neg["ok"])
                self.assertFalse(r_neg["is_cup"])
                self.assertEqual(p.clf.predict(can).status, "OTHER_TRASH")
                self.assertEqual(p.clf.predict(cup).status, "paper_cup_with_lid")
            finally:
                if p.cam is not None:
                    p.cam.release()

    def test_bg_free_panel_mode_enroll_and_launch_cmd(self) -> None:
        import tempfile
        import numpy as np
        from vision.cam_panel import Panel

        # 1) config.yaml 기반 런처: cam1·arm_cam 모두 배경 무관 공명(--bg-free) + role 분리 + arm_cam만 팔 이동 정지
        cam1_cmd = build_panel_cmd("cam1")
        arm_cmd = build_panel_cmd("arm_cam")
        self.assertIn("--bg-free", cam1_cmd)
        self.assertIn("--bg-free", arm_cmd)
        self.assertIn("--role", cam1_cmd)
        self.assertIn("cam1", cam1_cmd)
        self.assertNotIn("--pause-on-arm-move", cam1_cmd)
        self.assertIn("--pause-on-arm-move", arm_cmd)

        # 2) bg_free=True 패널: reset_background() 없이 1클릭 등록 -> rect_260 저장 -> 이질적 배경에서 바로 판별
        with tempfile.TemporaryDirectory() as td:
            bank_path = Path(td) / "arm_bg_free_bank.npz"
            p = Panel(cam_index=3, fake=True, width=160, height=120, bank=bank_path, bg_free=True)
            try:
                self.assertFalse(p.want_bg)
                self.assertTrue(p.state()["bg_free"])
                self.assertIsNone(p.clf.bg_side)

                bg_a = np.full((120, 160, 3), (175, 178, 180), dtype=np.uint8)
                bg_a[86:120, :] = (40, 78, 62)
                cup_a = bg_a.copy()
                cup_a[40:106, 56:104] = (205, 28, 32)
                cup_a[30:42, 54:106] = (242, 242, 245)
                cup_a[10:30, 78:82] = (18, 18, 22)
                p._recent_rgb.append(cup_a.copy())

                r_en = p.enroll_live("paper_cup_with_lid", replace=True)
                self.assertTrue(r_en["ok"])
                self.assertTrue(bank_path.exists())
                self.assertEqual(len(p.clf.rect_queries), 1)
                self.assertEqual(p.clf.rect_queries[0].shape[1], 260)

                # 완전히 다른 배경 B에서 컵 즉시 공명 탐지 & 빈 배경 B는 비타깃(OTHER_TRASH, is_cup=False)
                bg_b = np.full((120, 160, 3), (62, 96, 152), dtype=np.uint8)
                bg_b[80:120, :] = (128, 98, 72)
                cup_b = bg_b.copy()
                cup_b[40:106, 70:118] = (205, 28, 32)
                cup_b[30:42, 68:120] = (242, 242, 245)
                cup_b[10:30, 92:96] = (18, 18, 22)
                p_bg_b = p.clf.predict_bg_free(bg_b)[0]
                self.assertFalse(p_bg_b.is_cup)
                self.assertEqual(p_bg_b.status, "OTHER_TRASH")
                self.assertEqual(p.clf.predict_bg_free(cup_b)[0].status, "paper_cup_with_lid")

                # 실시간 모드 토글(Option A <-> Option B)
                r_off = p.set_bg_free(False)
                self.assertFalse(r_off["bg_free"])
                self.assertTrue(p.want_bg)
                r_on = p.set_bg_free(True)
                self.assertTrue(r_on["bg_free"])
                self.assertFalse(p.want_bg)
            finally:
                if p.cam is not None:
                    p.cam.release()

    def test_audit_regressions_roi_400_utf8_narrow_roi_seq_15fps_and_poll_cup(self) -> None:
        """감사 회귀 검증: POST /roi 한글 400 JSON, 좁은 ROI 내 seq 점프, 15fps 드리프트 무결성, poll_cup 원자성."""
        import tempfile
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        import numpy as np
        from vision.cam_panel import Panel, make_handler

        # 1) 좁은 ROI(폭 0.28) 안에서 컵 A -> 컵 B 이동 시 seq 정상 증가 + 역할명 녹화 15fps 정확도
        p = Panel(cam_index=2, fake=True, width=640, height=480, bank=Path("nonexistent.npz"), follow=True, role="cam1")
        p.roi = (0.0, 0.0, 0.28, 0.72)
        for _ in range(3):
            p._update_cup(
                "paper_cup_with_lid", True, 0.90, True,
                bbox128=(10, 20, 45, 95), center128=(28.0, 60.0),
                frame_wh=(640, 480), roi_box=(0, 0, 180, 345),
            )
        self.assertEqual(p.cup_state()["seq"], 1)
        # ROI 폭(0.28) 내에서 좌->우 50% 이동(전체화면 거리는 0.14 < 0.30이지만 ROI 상대 거리는 0.50 >= 0.30)
        for _ in range(3):
            p._update_cup(
                "paper_cup_with_lid", True, 0.91, True,
                bbox128=(75, 20, 110, 95), center128=(92.0, 60.0),
                frame_wh=(640, 480), roi_box=(0, 0, 180, 345),
            )
        self.assertEqual(p.cup_state()["seq"], 2)

        with tempfile.TemporaryDirectory() as td:
            r_start = p.set_recording(True, fps=15.0, out_dir=Path(td))
            self.assertIn("cam1_", Path(r_start["path"]).name)
            frame = np.full((120, 160, 3), 100, dtype=np.uint8)
            for i in range(30):
                p._maybe_record_frame(frame, now=200.0 + i * (1.0 / 30.0))
            r_stop = p.set_recording(False)
            self.assertEqual(r_stop["frames"], 15)

        # 2) POST /roi 너무 작은 구역 -> latin-1 크래시 없이 HTTP 400 UTF-8 JSON 반환
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(p))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/roi",
                data=json.dumps({"roi": [0.1, 0.1, 0.12, 0.12]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=2.0)
            self.assertEqual(ctx.exception.code, 400)
            err_body = json.loads(ctx.exception.read().decode("utf-8"))
            self.assertFalse(err_body["ok"])
            self.assertIn("작습니다", err_body["error"])
        finally:
            srv.shutdown()
            srv.server_close()

        # 3) VisionClient.poll_cup() 단일 스냅샷 & age_sec=None 방어
        fc = FakeVisionClient()
        fc.set(status="paper_cup_with_lid", is_cup=True, has_lid=True, stable=True, center_norm=[0.52, 0.48], seq=7, age_sec=0.05)
        snap = fc.poll_cup()
        self.assertTrue(snap["is_cup"])
        self.assertTrue(snap["has_lid"])
        self.assertEqual(snap["seq"], 7)
        self.assertTrue(snap["offset_ok"])
        fc.set(age_sec=None)
        self.assertFalse(fc.is_registered_cup())

    def test_retina_quad_and_http_endpoint(self) -> None:
        import urllib.request
        import numpy as np
        from vision.cam_panel import Panel, make_handler
        from vision.cup_classifier import render_retina_quad

        p = Panel(cam_index=2, fake=True, width=160, height=120, bank=Path("robot_state/memory/nonexistent.npz"))
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(p))
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # 1) 추론 전에는 204 No Content
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/retina.jpg?t=1", timeout=2.0) as resp:
                self.assertEqual(resp.status, 204)

            # 2) Stage 0 1회 실행 후 last_stage0_e 캐시 -> render_retina_quad 360x360x3 & HTTP 200 JPEG
            frame_rgb = np.full((128, 128, 3), (40, 120, 60), dtype=np.uint8)
            frame_rgb[30:100, 40:88] = (220, 30, 30)  # 빨간 물체 -> R-G+ 활성화
            p.clf._run_stage0_pair(frame_rgb)
            self.assertIsNotNone(p.clf.last_stage0_e)
            self.assertEqual(p.clf.last_stage0_e.shape, (20, 64, 64))

            quad = render_retina_quad(p.clf.last_stage0_e, tile_size=180)
            self.assertEqual(quad.shape, (360, 360, 3))
            self.assertEqual(quad.dtype, np.uint8)
            # 좌하단 색대립 타일의 빨간 물체 영역이 실제로 빨강(R > B)으로 렌더링됨
            col_tile = quad[180:, :180]
            self.assertGreater(float(col_tile[..., 2].mean()), float(col_tile[..., 0].mean()))

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/retina.jpg?t=2", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.headers.get("Content-Type"), "image/jpeg")
                data = resp.read()
                self.assertTrue(data.startswith(b"\xff\xd8\xff"))
                self.assertGreater(len(data), 1000)
        finally:
            srv.shutdown()
            srv.server_close()
            if p.cam is not None:
                p.cam.release()


if __name__ == "__main__":
    unittest.main()
