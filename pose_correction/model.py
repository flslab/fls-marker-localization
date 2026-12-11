"""Correction model shared with the native localizer (src/pose_solver.cpp).

Frames: G marker grid (localizer tracking frame), W published world (Vicon),
O drone/Vicon object, C OpenCV camera. The mount (R_OC, p_OC) is the
configured design mount and is never changed.

* ``A = T_W_G`` (world_from_grid) is shared by both techniques.
* PnP: published ``T_W_O = A * T_G_O^pnp * B`` with body correction ``B``.
* SA: the controller attitude ``R_W_fc`` gives the grid camera rotation
  ``R_G_C = A_R^T R_W_fc C R_OC``; translation is solved from the image and the
  drone origin uses lever arm ``p_OC + t_sa``. Published: ``p_W = A p_G_O``,
  attitude ``R_W_fc`` unchanged.

A pure output transform cannot correct SA: a rotation error of the camera
moves the solved position by about height x angle, so ``C`` must act on the
attitude used inside the translation solve.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from joint_camera_calibration.pose_estimates import normalized, pnp_noise

__all__ = ['Correction', 'normalized', 'pnp_noise', 'drone_pnp', 'drone_rays', 'drone_sa_translation', 'grid_pnp',
           'publish_pnp', 'grid_sa', 'publish_sa', 'rotation', 'quaternion', 'PNP_SOLVERS']


def rotation(quaternion_xyzw):
    return Rotation.from_quat(quaternion_xyzw).as_matrix()


def quaternion(matrix):
    return Rotation.from_matrix(matrix).as_quat()


def _eye():
    return np.eye(3)


@dataclass
class Correction:
    world_rotation: np.ndarray = field(default_factory=_eye)
    world_translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pnp_body_rotation: np.ndarray = field(default_factory=_eye)
    pnp_body_translation: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sa_attitude_rotation: np.ndarray = field(default_factory=_eye)
    sa_lever_correction: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def to_profile(self):
        return {'world_from_grid': {'rotation': np.asarray(self.world_rotation).tolist(),
                                    'translation_m': np.asarray(self.world_translation).tolist()},
                'pnp': {'body_rotation': np.asarray(self.pnp_body_rotation).tolist(),
                        'body_translation_m': np.asarray(self.pnp_body_translation).tolist()},
                'shared_attitude': {'attitude_body_rotation': np.asarray(self.sa_attitude_rotation).tolist(),
                                    'lever_arm_correction_m': np.asarray(self.sa_lever_correction).tolist()}}

    @classmethod
    def from_profile(cls, profile):
        return cls(np.asarray(profile['world_from_grid']['rotation'], float),
                   np.asarray(profile['world_from_grid']['translation_m'], float),
                   np.asarray(profile['pnp']['body_rotation'], float),
                   np.asarray(profile['pnp']['body_translation_m'], float),
                   np.asarray(profile['shared_attitude']['attitude_body_rotation'], float),
                   np.asarray(profile['shared_attitude']['lever_arm_correction_m'], float))


# OpenCV methods and correspondence limits of src/pose_solver.cpp definitionFor().
PNP_SOLVERS = {'ippe': (cv2.SOLVEPNP_IPPE, 4, 0), 'sqpnp': (cv2.SOLVEPNP_SQPNP, 3, 0),
               'iterative': (cv2.SOLVEPNP_ITERATIVE, 4, 0), 'epnp': (cv2.SOLVEPNP_EPNP, 4, 0),
               'ap3p': (cv2.SOLVEPNP_AP3P, 4, 4)}


def _f32(values, columns):
    return np.ascontiguousarray(np.asarray(values, float).reshape(-1, columns), dtype=np.float32)


def reprojection_rms(world, image, r_cg, t_cg, k, d):
    """PoseSolver::reprojectionRms on the float32 correspondences."""
    projected = cv2.projectPoints(_f32(world, 3), cv2.Rodrigues(np.asarray(r_cg, float))[0],
                                  np.asarray(t_cg, float), k, d)[0].reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum((projected - _f32(image, 2))**2, axis=1))))


def drone_pnp(world, image, k, d, solver='ippe', expected_distance=-1.):
    """PoseSolver::selectPnpCandidate: configured initializer, LM refinement,
    above-plane and positive-depth checks, lowest cost (RMS, plus the height
    prior only at bootstrap). Returns (R_CG, t_CG, rms) or None."""
    method, minimum, maximum = PNP_SOLVERS[solver]
    world, image = _f32(world, 3), _f32(image, 2)
    if len(world) < minimum or (maximum and len(world) != maximum) or len(world) != len(image):
        return None
    try:
        count, rvecs, tvecs, *_ = cv2.solvePnPGeneric(world, image, k, d, flags=method)
    except cv2.error:
        return None
    best = None
    for rvec, tvec in list(zip(rvecs, tvecs))[:max(count, 0)]:
        try:
            rvec, tvec = cv2.solvePnPRefineLM(world, image, k, d, rvec.astype(float), tvec.astype(float))
        except cv2.error:
            continue
        r = cv2.Rodrigues(rvec)[0]
        t = tvec.reshape(3)
        camera = -r.T @ t
        if not np.isfinite(camera[2]) or camera[2] <= float(world[0, 2]):
            continue
        if not np.all((world.astype(float) @ r.T + t)[:, 2] > 1e-6):
            continue
        rms = reprojection_rms(world, image, r, t, k, d)
        cost = rms + (10*abs((camera[2]-float(world[0, 2]))-expected_distance)/expected_distance
                      if expected_distance > 0 else 0.)
        if best is None or cost < best[3]:
            best = (r, t, rms, cost)
    return None if best is None else best[:3]


def grid_pnp(world, image, k, d, mount_rotation, mount_position, solver='ippe'):
    """Unconstrained PnP drone pose in the grid frame, exactly as the localizer computes it."""
    solved = drone_pnp(world, image, k, d, solver)
    if solved is None:
        return None
    r_cg, t_cg, rms = solved
    r_gc = r_cg.T
    p_gc = -r_gc @ t_cg
    r_go = r_gc @ np.asarray(mount_rotation).T
    return {'rms_px': rms, 'r_gc': r_gc, 'p_gc': p_gc, 'r_go': r_go,
            'p_go': p_gc - r_go @ np.asarray(mount_position)}


def publish_pnp(r_go, p_go, c):
    r = c.world_rotation @ r_go @ c.pnp_body_rotation
    p = c.world_rotation @ (p_go + r_go @ c.pnp_body_translation) + c.world_translation
    return r, p


def drone_rays(image, k, d):
    """cv::undistortPoints with its default criteria, as translationForRotation uses it."""
    return cv2.undistortPoints(_f32(image, 2).reshape(-1, 1, 2), k, d).reshape(-1, 2).astype(float)


def drone_sa_translation(world, rays, r_cg):
    """PoseSolver::translationForRotation: linear SVD least squares only."""
    world = _f32(world, 3).astype(float)
    if len(world) < 2:
        return None
    a = world @ np.asarray(r_cg).T
    xi, eta = rays[:, 0], rays[:, 1]
    zeros, ones = np.zeros(len(a)), np.ones(len(a))
    matrix = np.empty((2*len(a), 3))
    matrix[0::2] = np.c_[ones, zeros, -xi]
    matrix[1::2] = np.c_[zeros, ones, -eta]
    target = np.empty(2*len(a))
    target[0::2] = xi*a[:, 2] - a[:, 0]
    target[1::2] = eta*a[:, 2] - a[:, 1]
    t, *_ = np.linalg.lstsq(matrix, target, rcond=None)
    return t if np.all(np.isfinite(t)) else None


def grid_sa(world, rays, r_w_fc, c, mount_rotation, mount_position, *, image=None, k=None, d=None):
    """SA grid-frame drone position exactly as solveWithAttitude computes it
    (attitude correction applied before the linear translation solve)."""
    r_go = c.world_rotation.T @ r_w_fc @ c.sa_attitude_rotation
    r_cg = (r_go @ np.asarray(mount_rotation)).T
    t = drone_sa_translation(world, rays, r_cg)
    if t is None:
        return None
    p_gc = -r_cg.T @ t
    out = {'p_gc': p_gc, 'p_go': p_gc - r_go @ (np.asarray(mount_position) + c.sa_lever_correction), 'r_go': r_go}
    if image is not None:
        out['rms_px'] = reprojection_rms(world, image, r_cg, t, k, d)
    return out


def publish_sa(p_go, c):
    return c.world_rotation @ p_go + c.world_translation
