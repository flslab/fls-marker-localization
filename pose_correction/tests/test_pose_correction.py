import copy
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from joint_camera_calibration.data import PoseSeries
from pose_correction import fit as fitting
from pose_correction.deploy import check_reference
from pose_correction.model import Correction, drone_rays, grid_sa, publish_pnp, publish_sa

K = np.array([[478., 0, 320.], [0, 478., 200.], [0, 0, 1.]])
D = np.zeros(5)
DESIGN_R = np.array([[0., -1, 0], [-1., 0, 0], [0, 0, -1.]])
DESIGN_P = np.zeros(3)
TRUE_R = DESIGN_R @ Rotation.from_euler('xyz', [1.2, -.8, .6], degrees=True).as_matrix()
TRUE_P = np.array([.041, .002, -.016])
A_R = Rotation.from_euler('xyz', [.15, -.1, 1.5], degrees=True).as_matrix()
A_T = np.array([.012, -.009, .004])
FC_BIAS = Rotation.from_euler('xyz', [.4, -.3, 0], degrees=True).as_matrix()
GRID = np.array([[x, y, 0.] for x in np.arange(-2, 2.01, .155) for y in np.arange(-2, 2.01, .155)])


def synthetic(*, points=40, sa_points=4, noise_px=.05, offset=.006, seed=3, frames=260):
    rng = np.random.default_rng(seed)
    dense = np.arange(0, 60.001, .01)

    def motion(t):
        angles = np.c_[.12*np.sin(.9*t), .1*np.sin(1.3*t+.5), .8*np.sin(.21*t)]
        pos = np.c_[.25*np.sin(.5*t), .2*np.sin(.7*t+.3), 1.+.25*np.sin(.33*t)]
        return Rotation.from_euler('xyz', angles).as_matrix(), pos
    r, p = motion(dense)
    series = PoseSeries([{'t': float(t), 'position_m': pi.tolist(), 'quaternion_xyzw': q.tolist(), 'valid': True, 'epoch': 0}
                         for t, pi, q in zip(dense, p, Rotation.from_matrix(r).as_quat())])
    out = {'train': [], 'validation': []}
    for i, t in enumerate(np.linspace(1., 58., frames)):
        r_vo, p_vo = motion(np.array([t+offset]))
        r_vo, p_vo = r_vo[0], p_vo[0]
        r_gc = A_R.T @ r_vo @ TRUE_R
        p_gc = A_R.T @ (p_vo + r_vo @ TRUE_P - A_T)
        r_cg = r_gc.T
        uv, _ = cv2.projectPoints(GRID, cv2.Rodrigues(r_cg)[0], -r_cg @ p_gc, K, D)
        uv = uv.reshape(-1, 2)
        depth = (GRID - p_gc) @ r_gc[:, 2]
        inside = (depth > 0) & (uv[:, 0] > 5) & (uv[:, 0] < 635) & (uv[:, 1] > 5) & (uv[:, 1] < 395)
        index = np.flatnonzero(inside)
        index = index[np.argsort(np.linalg.norm(uv[index]-[320, 200], axis=1))][:points]
        image = uv[index] + rng.normal(0, noise_px, (len(index), 2))
        out['train' if i % 4 else 'validation'].append({
            'index': i, 'frame_id': i, 't': float(t), 'world': GRID[index], 'image': image,
            # The localizer's default SA subset: four center-nearest markers.
            'sa_world': GRID[index[:sa_points]], 'sa_image': image[:sa_points],
            'attitude_xyzw': Rotation.from_matrix(r_vo @ FC_BIAS).as_quat()})
    reference = {'calibration': {'camera_matrix': K.tolist(), 'distortion_coefficients': D.tolist()},
                 'camera_mount': {'camera_to_drone_rotation': DESIGN_R.tolist(), 'position_drone_flu_m': DESIGN_P.tolist()},
                 'image_size': [640, 400], 'drone_calibration_applied': False, 'pnp_solver': 'ippe'}
    return {'reference': reference, 'series': series, 'frames': out, 'counts': {}, 'inputs': {}, 'vicon': {}}


SETTINGS = {'time_offset_bounds_s': [-.02, .02], 'time_search_resolution_s': .002, 'maximum_fit_frames': 200}


class ModelTests(unittest.TestCase):
    def test_exact_corrections_reproduce_vicon(self):
        """Same construction as the native localizer test: B and C from the mount error."""
        c = Correction(A_R, A_T, DESIGN_R @ TRUE_R.T, DESIGN_P - DESIGN_R @ TRUE_R.T @ TRUE_P,
                       FC_BIAS.T @ TRUE_R @ DESIGN_R.T, None)
        c.sa_lever_correction = c.sa_attitude_rotation.T @ FC_BIAS.T @ TRUE_P - DESIGN_P
        data = synthetic(noise_px=0.)
        f = data['frames']['train'][5]
        r_vo, p_vo, _ = data['series'].interpolate([f['t']+.006], .05)
        r_fc = Rotation.from_quat(f['attitude_xyzw']).as_matrix()
        solved = grid_sa(f['sa_world'], drone_rays(f['sa_image'], K, D), r_fc, c, DESIGN_R, DESIGN_P)
        np.testing.assert_allclose(publish_sa(solved['p_go'], c), p_vo[0], atol=1e-5)
        from pose_correction.model import grid_pnp
        pnp = grid_pnp(f['world'], f['image'], K, D, DESIGN_R, DESIGN_P, 'ippe')
        r, p = publish_pnp(pnp['r_go'], pnp['p_go'], c)
        np.testing.assert_allclose(p, p_vo[0], atol=1e-5)
        np.testing.assert_allclose(r, r_vo[0], atol=1e-5)

    def test_profile_round_trip_and_reference_check(self):
        c = Correction(A_R, A_T)
        self.assertTrue(np.allclose(Correction.from_profile(c.to_profile()).world_rotation, A_R))
        profile = {'reference': synthetic(frames=8)['reference'], 'image_size': [640, 400]}
        live = {'calibration': copy.deepcopy(profile['reference']['calibration']),
                'camera_mount': copy.deepcopy(profile['reference']['camera_mount']),
                'camera': {'width': 640, 'height': 400}}
        check_reference(profile, live)
        live['camera_mount']['position_drone_flu_m'] = [.04, 0, 0]
        with self.assertRaises(ValueError):
            check_reference(profile, live)


class FitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = synthetic()

    def scored(self, correction, diagnostics):
        records = fitting.evaluate(self.data, SETTINGS, correction, diagnostics['time_offset_s'], 'validation')
        return fitting.summarize(records)

    def test_tile_world_gives_closed_form_pnp_and_sa_corrections(self):
        correction, diagnostics = fitting.fit(self.data, SETTINGS, tile_world=(A_R, A_T))
        self.assertEqual(diagnostics['world_from_grid_source'], 'tile_vicon')
        self.assertAlmostEqual(diagnostics['time_offset_s'], .006, delta=.0006)
        np.testing.assert_allclose(correction.pnp_body_rotation, DESIGN_R @ TRUE_R.T, atol=2e-4)
        summary = self.scored(correction, diagnostics)
        self.assertLess(summary['pnp_gated']['position_rmse_m'], .001)
        self.assertLess(summary['sa']['position_rmse_m'], .001)
        self.assertGreater(summary['sa_uncorrected']['position_rmse_m'], .02)
        self.assertTrue(fitting.accept(summary, diagnostics, SETTINGS)['passed'])

    def test_without_tile_world_and_body_are_solved_from_pnp(self):
        correction, diagnostics = fitting.fit(self.data, SETTINGS)
        self.assertEqual(diagnostics['world_from_grid_source'], 'pnp_hand_eye')
        summary = self.scored(correction, diagnostics)
        self.assertLess(summary['pnp_gated']['position_rmse_m'], .002)
        self.assertLess(summary['sa']['position_rmse_m'], .002)
        self.assertLess(summary['pnp_gated_rotation_rmse_deg'], .05)

    def test_pnp_with_too_few_features_is_not_used(self):
        data = synthetic(points=16, frames=120)
        with self.assertRaises(ValueError):
            fitting.fit(data, SETTINGS)
        correction, diagnostics = fitting.fit(data, SETTINGS, tile_world=(A_R, A_T))
        self.assertFalse(diagnostics['pnp_correction_fitted'])
        self.assertEqual(diagnostics['training']['pnp_gated'], 0)
        records = fitting.evaluate(data, SETTINGS, correction, diagnostics['time_offset_s'], 'validation')
        summary = fitting.summarize(records)
        self.assertLess(summary['sa']['position_rmse_m'], .002)
        self.assertIn('pnp_correction_not_fitted:too_few_gated_pnp_frames',
                      fitting.accept(summary, diagnostics, SETTINGS)['reasons'])

    def test_report_profile_and_plots(self):
        from pose_correction import analysis
        with tempfile.TemporaryDirectory() as folder:
            original = analysis.recordings.load
            analysis.recordings.load = lambda *a, **k: self.data
            try:
                result = analysis.analyze('t.json', 'c.json', {'train': [0, 1], 'validation': [1, 2]},
                                          {'tile_vicon': {'object': None}, 'fit': SETTINGS}, folder)
            finally:
                analysis.recordings.load = original
            self.assertEqual(result['status'], 'accepted', result['reasons'])
            profile = json.loads((Path(folder)/'pose_correction.json').read_text())
            self.assertEqual(profile['schema_version'], 1)
            self.assertEqual(set(profile), {'schema_version', 'image_size', 'reference', 'world_from_grid', 'pnp',
                                            'shared_attitude', 'provenance'})
            for name in ('pnp_sa_vicon_error.png', 'pnp_sa_vicon_error_uncorrected.png', 'report.md'):
                self.assertTrue((Path(folder)/name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
