"""MarkerlessHandEyeCalibrator — 무자·무마커 그리퍼 개폐(Gripper Wiggle) 기반 고정 카메라 투영 행렬 자동 추정.

담당: D (승준, @5Color). 설계 문서 `docs/experiments/2026-11-30-babyvisualcortex-t3-adapter-design.md` 7.6절.

원리
  1. 작업공간 안의 후보 포즈(12~15개 유효 관측이 모일 때까지 적응형)로 팔을 옮기고 q1..q5를 고정한다.
  2. 그리퍼(q6)만 열고 닫아 I_open, I_close를 찍는다. 정지 장면에서 변하는 것은 가동 조(jaw)뿐이다.
  3. 차분 |I_open - I_close|의 가장 큰 연결 성분 가중 무게중심(2D)과, `SO101Kinematics`로 계산한
     조 점 3D 좌표(열림·닫힘 평균; `point_mode="tcp"`이면 claw TCP)를 대응점으로 쓴다.
     차분 블롭 무게중심과 조 기준점 사이의 고정 편향은 조 좌표계 오프셋 p(3)으로 P와 교대 추정한다.
  4. 순수 NumPy RANSAC(MSAC) + Hartley 정규화 DLT(SVD)로 카메라마다 P (3x4)를 추정한다.
     재투영 오차(px)와 정규화 DLT 행렬의 SVD 조건수 sigma_1 / sigma_11을 함께 보고한다.

자·마커·수동 대응점이 없다. 결과는 `save_projections/load_projections`(JSON)로 분리 저장·교체한다.
런타임 의존성: NumPy(+ 선택적 cv2 연결성분). 로봇·카메라 I/O는 `WiggleRig` 프로토콜로 주입(시뮬/실기 공용).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from vision.so101_kinematics_np import JOINT_RANGES, MOVING_JAW_PAD_CENTROID, SO101Kinematics

# ---------------------------------------------------------------------------
# Projective geometry primitives (pure NumPy)
# ---------------------------------------------------------------------------


def _normalize_2d(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = x.mean(axis=0)
    s = np.sqrt(2.0) / max(float(np.mean(np.linalg.norm(x - c, axis=1))), 1e-12)
    t = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]], dtype=np.float64)
    return (np.c_[x, np.ones(len(x))] @ t.T), t


def _normalize_3d(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = x.mean(axis=0)
    s = np.sqrt(3.0) / max(float(np.mean(np.linalg.norm(x - c, axis=1))), 1e-12)
    u = np.eye(4)
    u[:3, :3] *= s
    u[:3, 3] = -s * c
    return (np.c_[x, np.ones(len(x))] @ u.T), u


def dlt_projection(X: np.ndarray, x: np.ndarray) -> Tuple[np.ndarray, float]:
    """Hartley-normalised DLT: X (N>=6,3) world, x (N,2) pixels -> (P (3,4) with ||P||_F=1, cond)."""
    X = np.asarray(X, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(X) < 6:
        raise ValueError("DLT needs >= 6 correspondences")
    xn, t = _normalize_2d(x)
    Xn, u = _normalize_3d(X)
    rows = []
    for (xi, yi, _), Xi in zip(xn, Xn):
        rows.append(np.r_[np.zeros(4), -Xi, yi * Xi])
        rows.append(np.r_[Xi, np.zeros(4), -xi * Xi])
    a = np.asarray(rows)
    _, sv, vt = np.linalg.svd(a)
    pn = vt[-1].reshape(3, 4)
    p = np.linalg.inv(t) @ pn @ u
    p /= np.linalg.norm(p)
    if np.linalg.det(p[:, :3]) < 0:  # points in front of the camera have positive depth
        p = -p
    cond = float(sv[0] / max(sv[-2], 1e-300))  # sigma_1 / sigma_11 (rank-11 solution space)
    return p, cond


def project(P: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xa = np.atleast_2d(X)
    h = np.c_[Xa, np.ones(len(Xa))] @ np.asarray(P).T
    return h[:, :2] / h[:, 2:3]


def reprojection_errors(P: np.ndarray, X: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(project(P, X) - np.asarray(x, dtype=np.float64), axis=1)


def ransac_dlt(
    X: np.ndarray,
    x: np.ndarray,
    thresh_px: float = 1.5,
    iters: int = 400,
    min_inliers: int = 8,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """MSAC over 6-point minimal DLT, refit on the best consensus set -> (P, inlier_mask, cond)."""
    X = np.asarray(X, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n = len(X)
    rng = np.random.default_rng(seed)
    best = np.zeros(n, dtype=bool)
    best_cost = np.inf
    for _ in range(int(iters)):
        idx = rng.choice(n, 6, replace=False)
        try:
            p, _ = dlt_projection(X[idx], x[idx])
        except (np.linalg.LinAlgError, ValueError):
            continue
        e = reprojection_errors(p, X, x)
        cost = float(np.sum(np.minimum(e, thresh_px) ** 2))
        if cost < best_cost:
            best, best_cost = e < thresh_px, cost
    if best.sum() < max(6, min_inliers):
        best = np.ones(n, dtype=bool)
    p, cond = dlt_projection(X[best], x[best])
    inl = reprojection_errors(p, X, x) < thresh_px
    if inl.sum() >= max(6, min_inliers):
        p, cond = dlt_projection(X[inl], x[inl])
        best = inl
    return p, best, cond


def decompose_projection(P: np.ndarray) -> Dict[str, np.ndarray]:
    """P = K [R | -R C] -> {K (upper-tri, K[2,2]=1), R, C (camera centre)}."""
    m = np.asarray(P)[:, :3]
    c = -np.linalg.solve(m, np.asarray(P)[:, 3])
    flip = np.flipud(np.eye(3))
    q, r = np.linalg.qr((flip @ m).T)
    k = flip @ r.T @ flip
    rot = flip @ q.T
    sgn = np.diag(np.sign(np.diag(k)))
    k, rot = k @ sgn, sgn @ rot
    return {"K": k / k[2, 2], "R": rot, "C": c}


def rescale_projection(P: np.ndarray, sx: float, sy: Optional[float] = None) -> np.ndarray:
    """P for an image resized by (sx, sy) (continuous pixel-centre coordinates scale linearly)."""
    sy = sx if sy is None else sy
    return np.diag([float(sx), float(sy), 1.0]) @ np.asarray(P, dtype=np.float64)


def triangulate_dlt(Ps: Sequence[np.ndarray], xs: Sequence[Sequence[float]]) -> np.ndarray:
    """Linear multi-view triangulation of one point -> X (3,)."""
    rows = []
    for p, (u, v) in zip(Ps, xs):
        rows.append(u * p[2] - p[0])
        rows.append(v * p[2] - p[1])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1]
    return h[:3] / h[3]


def ray_plane(P: np.ndarray, x: Sequence[float], z_plane: float) -> np.ndarray:
    """Back-project pixel x through P and intersect with the world plane Z = z_plane -> (3,)."""
    m, p4 = P[:, :3], P[:, 3]
    c = -np.linalg.solve(m, p4)
    d = np.linalg.solve(m, np.array([x[0], x[1], 1.0]))
    return c + ((float(z_plane) - c[2]) / d[2]) * d


# ---------------------------------------------------------------------------
# Wiggle observation
# ---------------------------------------------------------------------------


def _largest_component(mask: np.ndarray) -> np.ndarray:
    try:
        import cv2  # optional (present on the Pi 5 vision stack)

        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if n <= 1:
            return mask
        return lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    except ImportError:  # pragma: no cover
        return mask


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return mask
    pad = np.pad(mask, r)
    out = np.zeros_like(mask)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= pad[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out


def wiggle_centroid(
    img_open: np.ndarray,
    img_close: np.ndarray,
    thresh: float = 18.0,
    min_area_px: int = 12,
    border_px: int = 1,
    rel_thresh: float = 0.30,
    dilate_px: int = 2,
    weighted: bool = True,
    shadow_filter: bool = False,
) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
    """Weighted centroid (u, v) of |I_open - I_close| (pixel-centre convention: index + 0.5).

    Threshold = max(thresh, rel_thresh * peak); the largest 8-connected component (after a small
    dilation that merges the open / closed jaw silhouettes) is kept, rejecting aliasing speckle on the
    servo-held arm. Observations whose blob touches the image border are rejected (truncated blob).
    """
    a = img_open.astype(np.float32)
    b = img_close.astype(np.float32)
    d = np.abs(a - b).max(axis=-1)
    peak = float(d.max())
    m = d >= max(float(thresh), float(rel_thresh) * peak)
    info: Dict[str, float] = {"area_px": float(m.sum()), "peak": peak}
    if shadow_filter:
        # cast-shadow change: same chromaticity, pure intensity scaling (0.2..0.92) -> not the jaw itself
        sa, sb = a.sum(-1) + 3.0, b.sum(-1) + 3.0
        ratio = np.minimum(sa, sb) / np.maximum(sa, sb)
        dchr = np.linalg.norm(a / sa[..., None] - b / sb[..., None], axis=-1)
        shadow = (ratio > 0.2) & (ratio < 0.92) & (dchr < 0.04)
        info["shadow_px"] = float((m & shadow).sum())
        m &= ~shadow
    if m.sum() < int(min_area_px):
        return None, info
    comp = _largest_component(_dilate(m, dilate_px)) & m
    info["comp_area_px"] = float(comp.sum())
    if comp.sum() < int(min_area_px):
        return None, info
    vs, us = np.nonzero(comp)
    h, w = d.shape
    if border_px > 0 and (us.min() < border_px or vs.min() < border_px or us.max() >= w - border_px or vs.max() >= h - border_px):
        info["touches_border"] = 1.0
        return None, info
    wts = d[vs, us] if weighted else np.ones(len(us), dtype=np.float32)
    return np.array([np.sum(wts * (us + 0.5)) / wts.sum(), np.sum(wts * (vs + 0.5)) / wts.sum()]), info


# ---------------------------------------------------------------------------
# CAD silhouette model of the moving jaw (analysis-by-synthesis bias correction)
# ---------------------------------------------------------------------------


def load_binary_stl(path: str | Path, scale: float = 0.001) -> np.ndarray:
    """Binary STL -> triangles (N, 3, 3) in metres."""
    import struct

    raw = Path(path).read_bytes()
    n = struct.unpack("<I", raw[80:84])[0]
    rec = np.frombuffer(raw[84 : 84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n)
    return rec["v"].astype(np.float64) * float(scale)


class JawSilhouetteModel:
    """Predicts the |I_open - I_close| blob centroid from the jaw CAD for a given P (no rendering engine).

    The moving jaw (label 1) and gripper-body occluders (fixed claw + gripper servo, label 2) are
    rasterised with `cv2.fillPoly` in far-to-near depth layers (painter's algorithm); the visible jaw
    region at the open and closed angles is XOR-ed to predict the change blob. Occluder CAD is optional
    (`occluders=[]` reproduces the plain-silhouette model).
    """

    def __init__(
        self,
        kin: SO101Kinematics,
        stl_path: str | Path,
        mesh_offset: Sequence[float] = (0.0, 0.0, 0.0189),
        max_tris: int = 12000,
        occluders: Optional[Sequence[Tuple[str | Path, float, Sequence[float], Sequence[float]]]] = None,
        depth_layers: int = 48,
        stl_scale: float = 0.001,
    ) -> None:
        from vision.so101_kinematics_np import quat_to_mat

        tris = load_binary_stl(stl_path, scale=float(stl_scale)) + np.asarray(mesh_offset, dtype=np.float64)[None, None, :]
        if len(tris) > max_tris:  # uniform subsample keeps the silhouette of the dense mesh
            tris = tris[np.linspace(0, len(tris) - 1, max_tris).astype(int)]
        self.tris = tris
        self.kin = kin
        self.depth_layers = int(depth_layers)
        occ: List[np.ndarray] = []
        for path, scale, pos, quat in occluders or []:
            t = load_binary_stl(path, scale=float(scale))
            if len(t) > max_tris // 2:
                t = t[np.linspace(0, len(t) - 1, max_tris // 2).astype(int)]
            occ.append(t @ quat_to_mat(quat).T + np.asarray(pos, dtype=np.float64)[None, None, :])
        self.occ_tris = np.concatenate(occ) if occ else np.zeros((0, 3, 3))

    def _project(self, w: np.ndarray, P: np.ndarray) -> Tuple[Optional[np.ndarray], np.ndarray]:
        h = np.c_[w.reshape(-1, 3), np.ones(w.shape[0] * 3)] @ np.asarray(P).T
        if np.any(h[:, 2] <= 1e-6):
            return None, h[:, 2]
        uv = (h[:, :2] / h[:, 2:3] - 0.5) * 16.0  # pixel-centre -> OpenCV integer grid, 4-bit subpixel
        return np.round(uv).astype(np.int32).reshape(-1, 3, 1, 2), h[:, 2].reshape(-1, 3).mean(axis=1)

    def mask(self, P: np.ndarray, q: np.ndarray, hw: Tuple[int, int]) -> Optional[np.ndarray]:
        import cv2

        q2 = np.asarray(q, dtype=np.float64)[None]
        p, r = self.kin.moving_jaw_frame(q2)
        w_jaw = p[0][None, None, :] + self.tris @ r[0].T
        poly_j, depth_j = self._project(w_jaw, P)
        if poly_j is None:
            return None
        if len(self.occ_tris) == 0:
            m = np.zeros(hw, dtype=np.uint8)
            cv2.fillPoly(m, list(poly_j), 1, lineType=cv2.LINE_8, shift=4)
            return m.astype(bool)
        claw, rg, _, _ = self.kin.forward(q2)
        p_grip = claw[0] - rg[0] @ np.asarray(self.kin._site)
        w_occ = p_grip[None, None, :] + self.occ_tris @ rg[0].T
        poly_o, depth_o = self._project(w_occ, P)
        if poly_o is None:
            return None
        polys = np.concatenate([poly_j, poly_o])
        depth = np.concatenate([depth_j, depth_o])
        label = np.r_[np.ones(len(poly_j), np.uint8), np.full(len(poly_o), 2, np.uint8)]
        order = np.argsort(-depth)  # far -> near
        img = np.zeros(hw, dtype=np.uint8)
        for chunk in np.array_split(order, self.depth_layers):
            for lab in (1, 2):
                sel = chunk[label[chunk] == lab]
                if len(sel):
                    cv2.fillPoly(img, list(polys[sel]), int(lab), lineType=cv2.LINE_8, shift=4)
        return img == 1

    def predicted_centroid(self, P: np.ndarray, q_open: np.ndarray, q_close: np.ndarray, hw: Tuple[int, int]) -> Optional[np.ndarray]:
        mo, mc = self.mask(P, q_open, hw), self.mask(P, q_close, hw)
        if mo is None or mc is None:
            return None
        x = mo ^ mc
        vs, us = np.nonzero(x)
        if len(us) < 4 or us.min() == 0 or vs.min() == 0 or us.max() == hw[1] - 1 or vs.max() == hw[0] - 1:
            return None
        return np.array([us.mean() + 0.5, vs.mean() + 0.5])


class WiggleRig(Protocol):
    """Robot + camera I/O used by the calibrator (sim: `vision/sim/handeye_sim.py`, real: Pi 5 driver)."""

    def move_and_settle(self, q6: np.ndarray) -> np.ndarray: ...  # returns measured q6

    def grab(self, camera: str) -> np.ndarray: ...  # (H, W, 3) uint8


@dataclass
class CameraProjection:
    camera: str
    P: np.ndarray
    image_hw: Tuple[int, int]
    reproj_px_mean: float
    reproj_px_max: float
    svd_cond: float
    n_inliers: int
    n_obs: int
    point_mode: str
    meta: Dict[str, object] = field(default_factory=dict)

    def scaled_to(self, hw: Tuple[int, int]) -> "CameraProjection":
        sy, sx = hw[0] / float(self.image_hw[0]), hw[1] / float(self.image_hw[1])
        return CameraProjection(
            self.camera, rescale_projection(self.P, sx, sy), tuple(hw), self.reproj_px_mean * sx,
            self.reproj_px_max * sx, self.svd_cond, self.n_inliers, self.n_obs, self.point_mode,
            dict(self.meta, rescaled_from=list(self.image_hw)),
        )

    def to_dict(self) -> Dict[str, object]:
        dec = decompose_projection(self.P)
        return {
            "camera": self.camera,
            "P": np.asarray(self.P).round(12).tolist(),
            "image_hw": list(self.image_hw),
            "reproj_px_mean": round(self.reproj_px_mean, 4),
            "reproj_px_max": round(self.reproj_px_max, 4),
            "svd_cond": float(f"{self.svd_cond:.6g}"),
            "n_inliers": self.n_inliers,
            "n_obs": self.n_obs,
            "point_mode": self.point_mode,
            "K": dec["K"].round(6).tolist(),
            "camera_center_m": dec["C"].round(6).tolist(),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, object]) -> "CameraProjection":
        return cls(
            camera=str(d["camera"]),
            P=np.asarray(d["P"], dtype=np.float64),
            image_hw=tuple(d["image_hw"]),  # type: ignore[arg-type]
            reproj_px_mean=float(d["reproj_px_mean"]),  # type: ignore[arg-type]
            reproj_px_max=float(d["reproj_px_max"]),  # type: ignore[arg-type]
            svd_cond=float(d["svd_cond"]),  # type: ignore[arg-type]
            n_inliers=int(d["n_inliers"]),  # type: ignore[arg-type]
            n_obs=int(d["n_obs"]),  # type: ignore[arg-type]
            point_mode=str(d["point_mode"]),
            meta=dict(d.get("meta", {})),  # type: ignore[arg-type]
        )


def save_projections(path: str | Path, projs: Sequence[CameraProjection], extra: Optional[Dict[str, object]] = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, object] = {"format": "markerless_handeye_v1", "cameras": {c.camera: c.to_dict() for c in projs}}
    if extra:
        payload["extra"] = extra
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def load_projections(path: str | Path) -> Dict[str, CameraProjection]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: CameraProjection.from_dict(v) for k, v in d["cameras"].items()}


# ---------------------------------------------------------------------------
# Calibrator
# ---------------------------------------------------------------------------


@dataclass
class WiggleConfig:
    n_poses: int = 45  # candidate poses planned; collection stops early (adaptive)
    g_open: float = 1.60
    g_close: float = 0.25
    tcp_box_min: Tuple[float, float, float] = (-0.10, 0.15, 0.12)
    tcp_box_max: Tuple[float, float, float] = (0.12, 0.36, 0.30)
    ransac_thresh_px: float = 1.5  # in 128-px-equivalent units (scaled by image width / 128)
    max_reproj_px128: float = 1.0  # quality gate: cameras above this are flagged unusable
    min_inlier_ratio: float = 0.5
    diff_thresh: float = 18.0
    min_area_px: int = 12
    point_mode: str = "jaw"  # "jaw" (moving-jaw point, open/close mean) | "tcp"
    wrist_roll_jitter: float = 0.8  # rad around the seed roll -> jaw orientation diversity
    min_valid_per_camera: int = 15
    max_poses: int = 45
    refine_point_offset: bool = True  # jointly estimate the blob-centroid offset in the jaw frame
    offset_prior_sigma_m: float = 0.02
    cad_stl_path: Optional[str] = None  # moving-jaw CAD -> analysis-by-synthesis bias correction
    cad_occluders: Optional[List[Tuple[str, float, Tuple[float, float, float], Tuple[float, float, float, float]]]] = None
    jaw_point_local: Optional[Tuple[float, float, float]] = None  # tracked point prior in the moving-jaw frame (None = CupClaw pad centroid)
    cad_stl_scale: float = 0.001  # 0.001 for mm STLs (CupClaw_v6), 1.0 for the stock SO-101 metre STLs
    cad_iters: int = 8
    shadow_filter: bool = True


class MarkerlessHandEyeCalibrator:
    """Gripper-wiggle self-calibration of static cameras -> per-camera P (3x4)."""

    def __init__(self, kin: SO101Kinematics, cameras: Sequence[str], cfg: Optional[WiggleConfig] = None) -> None:
        self.kin = kin
        self.cameras = list(cameras)
        self.cfg = cfg or WiggleConfig()
        self._jaw_point = tuple(self.cfg.jaw_point_local) if self.cfg.jaw_point_local is not None else MOVING_JAW_PAD_CENTROID
        self.obs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {c: [] for c in self.cameras}
        self.qobs: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {c: [] for c in self.cameras}
        self.pose_log: List[Dict[str, object]] = []
        self.image_hw: Dict[str, Tuple[int, int]] = {}
        self._cad_model = (
            JawSilhouetteModel(kin, self.cfg.cad_stl_path, occluders=self.cfg.cad_occluders, stl_scale=self.cfg.cad_stl_scale)
            if self.cfg.cad_stl_path
            else None
        )

    def plan_poses(self, q_seed: np.ndarray, rng: np.random.Generator, n: Optional[int] = None) -> np.ndarray:
        """Stratified TCP targets (3 height layers) reached by DLS from q_seed with wrist-roll jitter."""
        n = int(n or self.cfg.n_poses)
        lo, hi = np.asarray(self.cfg.tcp_box_min), np.asarray(self.cfg.tcp_box_max)
        per = int(np.ceil(n / 3))
        tgts = []
        for lz in np.linspace(0.0, 1.0, 3):
            xy = rng.uniform(0.0, 1.0, size=(per, 2))
            z = np.clip(lz + rng.uniform(-0.12, 0.12, size=(per, 1)), 0.0, 1.0)
            tgts.append(np.c_[xy, z])
        tg = np.concatenate(tgts)
        tg = lo + tg[rng.permutation(len(tg))][:n] * (hi - lo)  # interleave layers for adaptive stop
        q0 = np.asarray(q_seed, dtype=np.float64).copy()
        q0[5] = self.cfg.g_open
        q_seeds = np.repeat(q0[None], n, 0)
        q_seeds[:, 4] = np.clip(
            q0[4] + rng.uniform(-self.cfg.wrist_roll_jitter, self.cfg.wrist_roll_jitter, n), JOINT_RANGES[4, 0], JOINT_RANGES[4, 1]
        )
        qs, res = self.kin.dls_reach(q_seeds, tg, iters=25, damping=0.03)
        return qs[res < 0.01]

    def _point3d(self, q_open: np.ndarray, q_close: np.ndarray, p_local: Optional[np.ndarray] = None) -> np.ndarray:
        if self.cfg.point_mode == "tcp":
            return self.kin.claw_pos(q_open[None])[0]
        pl = self._jaw_point if p_local is None else p_local
        return 0.5 * (self.kin.moving_jaw_point(q_open[None], pl)[0] + self.kin.moving_jaw_point(q_close[None], pl)[0])

    def collect(self, rig: WiggleRig, poses: np.ndarray, adaptive: bool = True) -> None:
        """Wiggle at each pose; with `adaptive`, stop once every camera has `min_valid_per_camera` obs."""
        for i, q in enumerate(poses[: self.cfg.max_poses]):
            if adaptive and all(len(self.obs[c]) >= self.cfg.min_valid_per_camera for c in self.cameras):
                break
            q_open = np.asarray(q, dtype=np.float64).copy()
            q_open[5] = self.cfg.g_open
            q_close = q_open.copy()
            q_close[5] = self.cfg.g_close
            qm_open = rig.move_and_settle(q_open)
            imgs_open = {c: rig.grab(c) for c in self.cameras}
            qm_close = rig.move_and_settle(q_close)
            imgs_close = {c: rig.grab(c) for c in self.cameras}
            X = self._point3d(qm_open, qm_close)
            entry: Dict[str, object] = {"pose": i, "q_open_meas": np.round(qm_open, 5).tolist(), "X": np.round(X, 6).tolist()}
            for c in self.cameras:
                self.image_hw[c] = tuple(imgs_open[c].shape[:2])  # type: ignore[assignment]
                uv, info = wiggle_centroid(
                    imgs_open[c],
                    imgs_close[c],
                    self.cfg.diff_thresh,
                    self.cfg.min_area_px,
                    rel_thresh=0.15 if self.cfg.cad_stl_path else 0.30,
                    weighted=self.cfg.cad_stl_path is None,
                    shadow_filter=self.cfg.shadow_filter,
                )
                entry[c] = None if uv is None else np.round(uv, 4).tolist()
                entry[f"{c}_info"] = info
                if uv is not None:
                    self.obs[c].append((X, uv))
                    self.qobs[c].append((qm_open, qm_close))
            self.pose_log.append(entry)

    def _refine_offset(self, c: str, P: np.ndarray, inl: np.ndarray, p0: np.ndarray) -> np.ndarray:
        """Gauss-Newton on the jaw-frame offset p (3,) minimising inlier reprojection + Gaussian prior."""
        ids = np.nonzero(inl)[0]
        qo = [self.qobs[c][i] for i in ids]
        x = np.stack([self.obs[c][i][1] for i in ids])
        prior = np.asarray(self._jaw_point, dtype=np.float64)
        w_prior = 1.0 / max(self.cfg.offset_prior_sigma_m, 1e-6)  # 1 px per sigma

        def resid(pp: np.ndarray) -> np.ndarray:
            Xs = np.stack([self._point3d(a, b, pp) for a, b in qo])
            return np.r_[(project(P, Xs) - x).reshape(-1), w_prior * (pp - prior)]

        p = p0.copy()
        for _ in range(8):
            r0 = resid(p)
            j = np.empty((len(r0), 3))
            for k in range(3):
                dp = np.zeros(3)
                dp[k] = 1e-4
                j[:, k] = (resid(p + dp) - r0) / 1e-4
            step = np.linalg.lstsq(j, -r0, rcond=None)[0]
            p = p + np.clip(step, -0.01, 0.01)
            if np.linalg.norm(step) < 1e-7:
                break
        return p

    def _cad_refine(self, c: str, p0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, Dict[str, object]]:
        """Fixed-point analysis-by-synthesis.

        x_corr = x_obs - (c_pred(P) - proj(P, X_anchor)),  P <- RANSAC-DLT(X_anchor, x_corr), repeated.
        The anchor is the nominal jaw point; the CAD silhouette model supplies the view-dependent bias.
        """
        model = self._cad_model
        assert model is not None
        hw = self.image_hw[c]
        scale = float(hw[1]) / 128.0
        X = np.stack([self._point3d(a, b) for a, b in self.qobs[c]])
        x_obs = np.stack([o[1] for o in self.obs[c]])
        p = p0
        hist: List[float] = []
        inl = np.ones(len(X), dtype=bool)
        cond = float("nan")
        x_corr = x_obs.copy()
        for _ in range(int(self.cfg.cad_iters)):
            valid = np.ones(len(X), dtype=bool)
            bias = np.zeros_like(x_obs)
            for i, (qa, qb) in enumerate(self.qobs[c]):
                cp = model.predicted_centroid(p, qa, qb, hw)
                if cp is None:
                    valid[i] = False
                    continue
                bias[i] = cp - project(p, X[i][None])[0]
            if valid.sum() < 6:
                break
            x_corr = x_obs - bias
            idx = np.nonzero(valid)[0]
            p_new, inl_v, cond = ransac_dlt(X[idx], x_corr[idx], thresh_px=self.cfg.ransac_thresh_px * scale)
            inl = np.zeros(len(X), dtype=bool)
            inl[idx[inl_v]] = True
            step = float(np.mean(np.linalg.norm(project(p_new, X[idx]) - project(p, X[idx]), axis=1)))
            hist.append(round(step / scale, 4))
            p = p_new
            if step / scale < 0.01:
                break
        return p, inl, cond, x_corr, {"iters": len(hist), "step_px128": hist, "n_valid_pred": int(inl.size)}

    def fit(self, seed: int = 0) -> Dict[str, CameraProjection]:
        out: Dict[str, CameraProjection] = {}
        for c in self.cameras:
            if len(self.obs[c]) < 6:
                continue
            x = np.stack([o[1] for o in self.obs[c]])
            X = np.stack([o[0] for o in self.obs[c]])
            p_local = np.asarray(self._jaw_point, dtype=np.float64)
            n_alt = 5 if (self.cfg.refine_point_offset and self.cfg.point_mode == "jaw") else 1
            scale = float(self.image_hw.get(c, (128, 128))[1]) / 128.0
            for it in range(n_alt):
                p, inl, cond = ransac_dlt(X, x, thresh_px=self.cfg.ransac_thresh_px * scale, seed=seed)
                if it == n_alt - 1:
                    break
                p_local = self._refine_offset(c, p, inl, p_local)
                X = np.stack([self._point3d(a, b, p_local) for a, b in self.qobs[c]])
            cad_meta: Dict[str, object] = {}
            if self._cad_model is not None:
                p, inl, cond, x, cad_meta = self._cad_refine(c, p)
                X = np.stack([self._point3d(a, b) for a, b in self.qobs[c]])
                p_local = np.asarray(self._jaw_point, dtype=np.float64)
            e = reprojection_errors(p, X[inl], x[inl])
            out[c] = CameraProjection(
                camera=c,
                P=p,
                image_hw=self.image_hw.get(c, (0, 0)),
                reproj_px_mean=float(e.mean()),
                reproj_px_max=float(e.max()),
                svd_cond=cond,
                n_inliers=int(inl.sum()),
                n_obs=int(len(X)),
                point_mode=self.cfg.point_mode,
                meta={
                    "jaw_point_local_m": np.round(p_local, 5).tolist(),
                    "cad": cad_meta,
                    "n_poses_used": len(self.pose_log),
                    "usable": bool(
                        float(e.mean()) / scale <= self.cfg.max_reproj_px128
                        and inl.sum() >= self.cfg.min_inlier_ratio * len(X)
                    ),
                },
            )
        return out


# Gripper variants share the same frames (fixed jaw in the gripper body, moving jaw in its own body).
# "stock" = SO-ARM101 default jaws (a rubber band may be added for grip; the band is ignored in the CAD).
GRIPPER_VARIANTS: Dict[str, Dict[str, Tuple[str, float]]] = {
    "cupclaw_v6": {"fixed": ("gripper/SO101_CupClaw_v6_Fixed.stl", 0.001), "moving": ("gripper/SO101_CupClaw_v6_Moving_Jaw.stl", 0.001)},
    "stock": {"fixed": ("so101/wrist_roll_follower_so101_v1.stl", 1.0), "moving": ("so101/moving_jaw_so101_v1.stl", 1.0)},
}
# tracked-point prior in the moving-jaw frame (None = CupClaw pad centroid from so101_kinematics_np)
GRIPPER_JAW_POINT: Dict[str, Optional[Tuple[float, float, float]]] = {"cupclaw_v6": None, "stock": (-0.0014, -0.0262, 0.0190)}
FIXED_JAW_POSE = ((0.0, -0.000218214, 0.000949706), (0.0, 1.0, 0.0, 0.0))
MOVING_JAW_POSE = ((0.0, 0.0, 0.0189), (1.0, 0.0, 0.0, 0.0))


def so101_gripper_cad(assets_dir: str | Path, variant: str = "cupclaw_v6") -> Dict[str, object]:
    """WiggleConfig CAD fields (cad_stl_path / cad_stl_scale / cad_occluders) for a gripper variant."""
    if variant not in GRIPPER_VARIANTS:
        raise ValueError(f"unknown gripper variant {variant!r}; choose from {sorted(GRIPPER_VARIANTS)}")
    a = Path(assets_dir)
    g = GRIPPER_VARIANTS[variant]
    return {
        "cad_stl_path": str(a / g["moving"][0]),
        "cad_stl_scale": g["moving"][1],
        "jaw_point_local": GRIPPER_JAW_POINT[variant],
        "cad_occluders": [
            (str(a / g["fixed"][0]), g["fixed"][1], FIXED_JAW_POSE[0], FIXED_JAW_POSE[1]),
            (str(a / "so101" / "sts3215_03a_v1.stl"), 1.0, (0.0077, 0.0001, -0.0234), (0.707107, -0.707107, 0.0, 0.0)),
        ],
    }


def so101_cupclaw_v6_cad(assets_dir: str | Path) -> Tuple[str, List[Tuple[str, float, Tuple[float, float, float], Tuple[float, float, float, float]]]]:
    """CAD paths + poses (gripper frame, same as the MJCF) of the moving jaw and gripper-body occluders."""
    c = so101_gripper_cad(assets_dir, "cupclaw_v6")
    return c["cad_stl_path"], c["cad_occluders"]  # type: ignore[return-value]


def default_pose_seed() -> np.ndarray:
    """Mid-range seed configuration (used when no ready pose is supplied)."""
    return np.clip(np.array([0.9, 0.3, 1.0, -1.3, -1.5708, 1.6]), JOINT_RANGES[:, 0], JOINT_RANGES[:, 1])
