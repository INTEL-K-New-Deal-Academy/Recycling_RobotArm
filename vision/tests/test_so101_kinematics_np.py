"""SO-101 NumPy FK/Jacobian parity vs MuJoCo + batch DLS reach (design doc G5-FK)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from vision.so101_kinematics_np import JOINT_RANGES, SO101Kinematics  # noqa: E402

try:
    import mujoco

    from vision.sim.cinema_recycling_env import CinemaRecyclingSimEnv

    _HAS_MJ = True
except Exception:  # pragma: no cover
    _HAS_MJ = False


class TestSO101KinematicsGolden(unittest.TestCase):
    """시뮬레이터 없이 도는 시험: MuJoCo(`cinema_recycling_env`)로 미리 계산한 손끝 위치와 비교."""

    # (관절 6개 [rad], cupclaw_center_site 월드 위치 [m]) — base (0,0,0.085), yaw 150°
    GOLDEN = [
        ([0.0, 0.0, 0.0, 0.0, 0.0, 0.5], [-0.339586, 0.198288, 0.355327]),
        ([0.89153, 0.36559, 1.00229, -1.36872, -1.5708, 1.74], [-0.042923, 0.311685, 0.16402]),
        ([-0.8, -0.9, 1.2, 0.6, 1.0, 0.2], [-0.224393, -0.064976, 0.145409]),
        ([1.5, 0.7, -0.9, -1.2, 2.0, 1.0], [0.065998, 0.300196, 0.45804]),
    ]

    def test_fk_matches_mujoco_golden_values(self) -> None:
        kin = SO101Kinematics()
        q = np.array([g[0] for g in self.GOLDEN])
        ref = np.array([g[1] for g in self.GOLDEN])
        self.assertLess(float(np.abs(kin.claw_pos(q) - ref).max()), 2e-6)  # 반올림(1e-6 m) 수준

    def test_dls_reach_translation_without_sim(self) -> None:
        kin = SO101Kinematics()
        q0 = np.array(self.GOLDEN[1][0])  # 컨베이어 픽업 대기 자세
        p0 = kin.claw_pos(q0[None])[0]
        shifts = np.array([[0.03, 0.0, 0.0], [-0.03, 0.02, 0.0], [0.0, -0.03, 0.0]])
        q_new, res = kin.dls_reach(np.repeat(q0[None], 3, 0), p0[None] + shifts, iters=6)
        self.assertLess(float(res.max()), 1e-3)
        self.assertTrue(np.all(q_new[:, :4] >= JOINT_RANGES[:4, 0] - 1e-9))
        self.assertTrue(np.all(q_new[:, :4] <= JOINT_RANGES[:4, 1] + 1e-9))


@unittest.skipUnless(_HAS_MJ, "mujoco not available")
class TestSO101KinematicsParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.env = CinemaRecyclingSimEnv(enable_renderer=False)
        cls.kin = SO101Kinematics.from_sim_config(cls.env.cfg)

    def test_fk_and_jacobian_match_mujoco(self) -> None:
        env, kin = self.env, self.kin
        m, d = env.model, env.data
        rng = np.random.default_rng(7)
        q = rng.uniform(JOINT_RANGES[:, 0], JOINT_RANGES[:, 1], size=(500, 6))
        dof = [int(m.jnt_dofadr[j]) for j in env.arm_jnt_ids[:4]]
        jp = np.zeros((3, m.nv))
        jr = np.zeros((3, m.nv))
        p_ref = np.zeros((500, 3))
        j_ref = np.zeros((500, 3, 4))
        for i in range(500):
            env.set_arm_qpos(q[i])
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p_ref[i] = d.site_xpos[env.claw_site_id]
            mujoco.mj_jacSite(m, d, jp, jr, env.claw_site_id)
            j_ref[i] = jp[:, dof]
        claw, jac = kin.jacobian_pos(q)
        self.assertLess(float(np.abs(claw - p_ref).max()), 1e-4)  # < 0.1 mm
        self.assertLess(float(np.abs(jac - j_ref).max()), 1e-5)

    def test_dls_reach_translation(self) -> None:
        q0 = self.env.get_ready_qpos().astype(np.float64)
        p0 = self.kin.claw_pos(q0[None])[0]
        shifts = np.array([[0.03, 0.0, 0.0], [-0.03, 0.02, 0.0], [0.0, -0.03, 0.0], [0.04, 0.03, 0.0]])
        q_new, res = self.kin.dls_reach(np.repeat(q0[None], len(shifts), 0), p0[None] + shifts, iters=4)
        self.assertLess(float(res.max()), 1e-3)  # IK residual <= 1 mm
        self.assertTrue(np.all(q_new[:, :4] >= JOINT_RANGES[:4, 0] - 1e-9))
        self.assertTrue(np.all(q_new[:, :4] <= JOINT_RANGES[:4, 1] + 1e-9))
        np.testing.assert_allclose(q_new[:, 4:], np.repeat(q0[None, 4:], len(shifts), 0))


if __name__ == "__main__":
    unittest.main()
