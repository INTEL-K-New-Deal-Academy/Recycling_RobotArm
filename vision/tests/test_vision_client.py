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
                # 30fps(0.033s 간격)으로 0.5초 동안 15프레임 공급 -> 10fps(0.1s) 간격으로 ~5프레임만 기록돼야 함
                for i in range(15):
                    p._maybe_record_frame(frame, now=100.0 + i * 0.033)
                r_stop = p.set_recording(False)
                self.assertFalse(r_stop["recording"])
                self.assertEqual(r_stop["frames"], 4)
                saved = Path(r_stop["path"])
                annot = Path(r_stop["annot_path"])
                jsonl = Path(r_stop["jsonl_path"])
                self.assertTrue(saved.exists() and saved.stat().st_size > 0)
                self.assertTrue(annot.exists() and annot.stat().st_size > 0)
                lines = [json.loads(x) for x in jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
                self.assertEqual(len(lines), 4)
                self.assertEqual(set(lines[0]["cup"].keys()), set(CUP_KEYS))
        finally:
            if p.cam is not None:
                p.cam.release()


if __name__ == "__main__":
    unittest.main()
