"""MarkerlessHandEyeCalibrator 기하 원시 함수 + 시뮬 보정 검증 (재투영 오차, SVD 조건수)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision.handeye_calib import (  # noqa: E402
    CameraProjection,
    decompose_projection,
    dlt_projection,
    load_projections,
    project,
    ransac_dlt,
    ray_plane,
    reprojection_errors,
    save_projections,
    triangulate_dlt,
    wiggle_centroid,
)


def _cam(c, target, f=150.0, hw=128):
    c = np.asarray(c, float)
    z = np.asarray(target, float) - c
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0, 0])
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return np.array([[f, 0, hw / 2], [0, f, hw / 2], [0, 0, 1]]) @ np.c_[r, -r @ c]


class TestProjectiveGeometry(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)
        self.P = _cam([0.0, 0.07, 0.88], [0.03, 0.27, 0.2])
        self.X = np.c_[self.rng.uniform(-0.1, 0.12, 15), self.rng.uniform(0.15, 0.36, 15), self.rng.uniform(0.12, 0.30, 15)]

    def test_dlt_exact_and_condition_number(self):
        p, cond = dlt_projection(self.X, project(self.P, self.X))
        self.assertLess(float(reprojection_errors(p, self.X, project(self.P, self.X)).max()), 1e-6)
        self.assertTrue(np.isfinite(cond) and cond < 1e3, f"cond {cond}")
        np.testing.assert_allclose(decompose_projection(p)["C"], [0.0, 0.07, 0.88], atol=1e-6)

    def test_ransac_rejects_outliers_with_noise(self):
        x = project(self.P, self.X) + self.rng.normal(0, 0.3, (15, 2))
        x[[2, 9]] += np.array([[25.0, -14.0], [-30.0, 8.0]])  # two gross wiggle-blob failures
        p, inl, cond = ransac_dlt(self.X, x, thresh_px=1.5, seed=0)
        self.assertFalse(inl[2] or inl[9])
        self.assertGreaterEqual(int(inl.sum()), 12)
        e = reprojection_errors(p, self.X[inl], x[inl])
        self.assertLess(float(e.mean()), 0.6)  # sub-pixel reprojection on inliers
        self.assertLess(cond, 1e3)
        g = np.c_[self.rng.uniform(-0.05, 0.1, 50), self.rng.uniform(0.2, 0.34, 50), self.rng.uniform(0.1, 0.3, 50)]
        self.assertLess(float(np.linalg.norm(project(p, g) - project(self.P, g), axis=1).mean()), 1.0)

    def test_degenerate_coplanar_points_have_large_condition_number(self):
        Xp = self.X.copy()
        Xp[:, 2] = 0.2  # coplanar -> P not identifiable
        _, cond = dlt_projection(Xp, project(self.P, Xp))
        _, cond_ok = dlt_projection(self.X, project(self.P, self.X))
        self.assertGreater(cond, 100.0 * cond_ok)

    def test_triangulation_and_ray_plane(self):
        P2 = _cam([0.05, 0.52, 0.34], [0.045, 0.34, 0.15])
        Xt = np.array([0.06, 0.33, 0.255])
        np.testing.assert_allclose(triangulate_dlt([self.P, P2], [project(self.P, Xt)[0], project(P2, Xt)[0]]), Xt, atol=1e-9)
        np.testing.assert_allclose(ray_plane(self.P, project(self.P, Xt)[0], Xt[2]), Xt, atol=1e-9)

    def test_wiggle_centroid_and_border_rejection(self):
        a = np.zeros((64, 64, 3), np.uint8)
        b = a.copy()
        b[20:26, 30:34] = 200
        uv, _ = wiggle_centroid(a, b, min_area_px=4)
        np.testing.assert_allclose(uv, [32.0, 23.0], atol=1e-6)
        c = a.copy()
        c[0:6, 30:34] = 200
        uv2, info = wiggle_centroid(a, c, min_area_px=4)
        self.assertIsNone(uv2)
        self.assertEqual(info.get("touches_border"), 1.0)

    def test_save_load_roundtrip(self):
        cp = CameraProjection("cam1_top", self.P / np.linalg.norm(self.P), (128, 128), 0.3, 0.8, 12.0, 14, 15, "jaw")
        with tempfile.TemporaryDirectory() as td:
            path = save_projections(Path(td) / "p.json", [cp])
            back = load_projections(path)["cam1_top"]
            np.testing.assert_allclose(back.P, cp.P, atol=1e-12)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["format"], "markerless_handeye_v1")


class TestGripperVariants(unittest.TestCase):
    """그리퍼 선택: 전용(cupclaw_v6, 기본값) / SO-101 기본 조(stock, 고무줄 사용 가능)."""

    def test_variants_and_default(self):
        from vision.handeye_calib import MarkerlessHandEyeCalibrator, WiggleConfig, so101_gripper_cad
        from vision.so101_kinematics_np import MOVING_JAW_PAD_CENTROID, SO101Kinematics

        cup = so101_gripper_cad("assets", "cupclaw_v6")
        stock = so101_gripper_cad("assets", "stock")
        self.assertTrue(cup["cad_stl_path"].endswith("SO101_CupClaw_v6_Moving_Jaw.stl"))
        self.assertEqual(cup["cad_stl_scale"], 0.001)  # mm STL
        self.assertIsNone(cup["jaw_point_local"])
        self.assertTrue(stock["cad_stl_path"].endswith("moving_jaw_so101_v1.stl"))
        self.assertEqual(stock["cad_stl_scale"], 1.0)  # metre STL
        self.assertEqual(len(stock["jaw_point_local"]), 3)
        self.assertTrue(stock["cad_occluders"][0][0].endswith("wrist_roll_follower_so101_v1.stl"))
        with self.assertRaises(ValueError):
            so101_gripper_cad("assets", "unknown")
        kin = SO101Kinematics()
        self.assertEqual(MarkerlessHandEyeCalibrator(kin, ["c"])._jaw_point, MOVING_JAW_PAD_CENTROID)  # default unchanged
        cal = MarkerlessHandEyeCalibrator(kin, ["c"], WiggleConfig(jaw_point_local=stock["jaw_point_local"]))
        self.assertEqual(cal._jaw_point, tuple(stock["jaw_point_local"]))


if __name__ == "__main__":
    unittest.main()
