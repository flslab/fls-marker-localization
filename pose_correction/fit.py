"""Fit the PnP and SA corrections against Vicon, step by step, and score held-out data.

1. ``A`` (grid -> world) from the tile-layout Vicon object when captured;
   otherwise from gated PnP frames together with ``B`` (``A T_GO B = T_VO``).
2. Per-frame image-only work: PnP on the drone's own correspondence set,
   its predicted noise, the gate (more than ``pnp_min_features`` features and
   predicted camera-centre std below ``pnp_max_position_std_m``), undistorted rays.
3. Camera/Vicon time offset: grid search on the PnP fit (closed form), or on
   the SA fit when too few PnP frames pass the gate.
4. PnP body correction ``B``: robust closed-form mean over gated frames.
5. SA attitude correction ``C`` (3 parameters, least squares on Vicon position
   error) with the lever-arm correction ``t_sa`` solved in closed form inside.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .model import PNP_SOLVERS, Correction, drone_rays, grid_pnp, grid_sa, pnp_noise, publish_pnp, publish_sa, rotation

DEFAULTS = {'pnp_min_features': 30, 'pnp_max_position_std_m': .008, 'pnp_minimum_frames': 20,
            'pixel_sigma_px': .3, 'pnp_maximum_reprojection_rms_px': 2.,
            'estimate_time_offset': True, 'time_offset_s': 0., 'time_offset_bounds_s': [-.05, .05],
            'time_search_resolution_s': .002, 'max_gap_s': .05, 'maximum_fit_frames': 800,
            'robust_scale_m': .005, 'body_translation_prior_m': .03,
            'acceptance': {'max_pnp_position_rmse_m': .01, 'max_sa_position_rmse_m': .01,
                           'max_pnp_rotation_rmse_deg': 1.5, 'min_scored_frames': 50,
                           'max_correction_rotation_deg': 10., 'max_correction_translation_m': .1,
                           'max_tile_shift_m': .005, 'max_tile_shift_deg': .5}}


def options(settings):
    merged = {**DEFAULTS, **(settings or {})}
    merged['acceptance'] = {**DEFAULTS['acceptance'], **(settings or {}).get('acceptance', {})}
    return merged


def _chordal_mean(rotations, weights=None):
    return Rotation.from_matrix(np.asarray(rotations)).mean(weights).as_matrix()


def _robust_rotation(rotations, floor_deg=.02):
    rotations = Rotation.from_matrix(np.asarray(rotations))
    keep = np.ones(len(rotations), bool)
    mean = rotations.mean()
    for _ in range(3):
        angles = np.degrees((mean.inv()*rotations).magnitude())
        scale = max(1.4826*np.median(angles[keep]), floor_deg)
        new = angles <= 3.5*scale
        if new.sum() < max(3, len(rotations)//2):
            break
        keep, mean = new, rotations[new].mean()
    return mean.as_matrix(), keep


def _robust_vector(values, floor_m=2e-4):
    values = np.asarray(values, float).reshape(-1, 3)
    keep = np.ones(len(values), bool)
    centre = np.median(values, axis=0)
    for _ in range(3):
        deviation = np.linalg.norm(values-centre, axis=1)
        scale = max(1.4826*np.median(deviation[keep]), floor_m)
        new = deviation <= 3.5*scale
        if new.sum() < max(3, len(values)//2):
            break
        keep, centre = new, values[new].mean(0)
    return centre, keep


def _spread(frames, maximum):
    if len(frames) <= maximum:
        return list(frames)
    return [frames[i] for i in np.linspace(0, len(frames)-1, maximum).astype(int)]


class Problem:
    def __init__(self, recording, settings):
        self.o = options(settings)
        ref = recording['reference']
        self.k = np.asarray(ref['calibration']['camera_matrix'], float)
        self.d = np.asarray(ref['calibration']['distortion_coefficients'], float)
        self.r_oc = np.asarray(ref['camera_mount']['camera_to_drone_rotation'], float)
        self.p_oc = np.asarray(ref['camera_mount']['position_drone_flu_m'], float)
        self.solver = ref.get('pnp_solver') or 'sqpnp'
        if self.solver not in PNP_SOLVERS:
            raise ValueError(f'unsupported logged pnp_solver {self.solver!r}')
        self.series = recording['series']
        self.counts = {'frames': 0, 'pnp_solved': 0, 'pnp_gated': 0, 'too_few_features': 0,
                       'too_noisy_or_ambiguous': 0, 'sa_frames': 0}

    def prepare(self, frames, *, offsets=(0.,)):
        """Image-only measurements; keep frames whose Vicon bracket is valid for every offset."""
        times = np.asarray([f['t'] for f in frames], float)
        lo, hi = min(offsets), max(offsets)
        ok = self.series.valid_interval(times+lo, times+hi, self.o['max_gap_s']) if len(times) else np.zeros(0, bool)
        prepared = []
        for frame, valid in zip(frames, ok):
            if not valid:
                continue
            item = dict(frame)
            item.setdefault('sa_world', frame['world'])
            item.setdefault('sa_image', frame['image'])
            # Only techniques the drone accepted (and therefore published) are used.
            sa_ok = item.get('sa_accepted', True) and len(item['sa_image']) >= 2
            item['sa_rays'] = drone_rays(item['sa_image'], self.k, self.d) if sa_ok else None
            pnp = (grid_pnp(frame['world'], frame['image'], self.k, self.d, self.r_oc, self.p_oc, self.solver)
                   if item.get('pnp_accepted', True) and len(frame['world']) >= 3 else None)
            item['pnp'] = pnp
            item['gated'] = False
            if pnp is not None:
                noise = pnp_noise(frame['world'], pnp['r_gc'], pnp['p_gc'], self.k, self.d,
                                  pnp['rms_px'], self.o['pixel_sigma_px'])
                item['pnp_noise_m'] = noise['position_std_norm_m']
                item['gated'] = bool(len(frame['world']) > self.o['pnp_min_features'] and
                                     pnp['rms_px'] <= self.o['pnp_maximum_reprojection_rms_px'] and
                                     noise['position_std_norm_m'] <= self.o['pnp_max_position_std_m'])
            prepared.append(item)
        return prepared

    def vicon(self, frames, offset):
        r, p, valid = self.series.interpolate(np.asarray([f['t'] for f in frames])+offset, self.o['max_gap_s'])
        if len(frames) and not valid.all():
            raise ValueError('Vicon support changed inside the time search')
        return r, p

    # ----- PnP -----
    def fit_pnp(self, gated, offset, world=None):
        r_vo, p_vo = self.vicon(gated, offset)
        r_go = np.asarray([f['pnp']['r_go'] for f in gated])
        p_go = np.asarray([f['pnp']['p_go'] for f in gated])
        if world is None:
            r_a = np.eye(3)
            for _ in range(30):
                r_b = _chordal_mean(np.einsum('nji,kj,nkl->nil', r_go, r_a, r_vo))
                updated = _chordal_mean(np.einsum('nij,kj,nlk->nil', r_vo, r_b, r_go))
                done = np.degrees(Rotation.from_matrix(updated.T@r_a).magnitude()) < 1e-6
                r_a = updated
                if done:
                    break
            r_b, keep = _robust_rotation(np.einsum('nji,kj,nkl->nil', r_go, r_a, r_vo))
            # p_VO = R_A p_GO + R_A R_GO t_B + t_A; weak prior keeps the level-flight
            # body/world z split defined. Huber reweighting rejects bad frames.
            rows = np.concatenate([np.repeat(np.eye(3)[None], len(gated), 0),
                                   np.einsum('ij,njk->nik', r_a, r_go)], axis=2)
            target = p_vo - p_go @ r_a.T
            weights = np.ones(len(gated))
            prior = self.o['robust_scale_m']/self.o['body_translation_prior_m']
            for _ in range(5):
                w = np.sqrt(weights)[:, None, None]
                matrix = np.vstack([(rows*w).reshape(-1, 6), np.c_[np.zeros((3, 3)), prior*np.eye(3)]])
                rhs = np.r_[(target*w[:, :, 0]).ravel(), np.zeros(3)]
                x, *_ = np.linalg.lstsq(matrix, rhs, rcond=None)
                residual = np.linalg.norm(np.einsum('nij,j->ni', rows, x)-target, axis=1)
                scale = max(1.4826*np.median(residual), 1e-4)
                weights = np.minimum(1, 2.5*scale/np.maximum(residual, 1e-12))
            t_a, t_b = x[:3], x[3:]
            # A yaw of the world and the opposite body yaw are nearly
            # indistinguishable from rotations alone when flight is level; the
            # positions over the trajectory fix them. Refine all 12 jointly.
            r_a, r_b, t_a, t_b = self._refine_hand_eye(r_go, p_go, r_vo, p_vo, r_a, r_b, t_a, t_b)
            source = 'pnp_hand_eye'
        else:
            r_a, t_a = world
            r_b, keep = _robust_rotation(np.einsum('nji,kj,nkl->nil', r_go, r_a, r_vo))
            samples = np.einsum('nji,nj->ni', r_go, (p_vo-t_a) @ r_a - p_go)
            t_b, keep_t = _robust_vector(samples)
            source = 'tile_vicon'
        correction = Correction(r_a, t_a, r_b, t_b)
        errors = np.asarray([publish_pnp(r, p, correction)[1] for r, p in zip(r_go, p_go)]) - p_vo
        return correction, errors, source

    def _refine_hand_eye(self, r_go, p_go, r_vo, p_vo, r_a, r_b, t_a, t_b):
        sigma_rot, sigma_pos = np.radians(.5), self.o['robust_scale_m']
        prior = self.o['body_translation_prior_m']
        ra0, rb0 = r_a, r_b
        def residual(x):
            a = ra0 @ Rotation.from_rotvec(x[:3]).as_matrix()
            b = rb0 @ Rotation.from_rotvec(x[3:6]).as_matrix()
            model_r = np.einsum('ij,njk,kl->nil', a, r_go, b)
            rot = Rotation.from_matrix(np.einsum('nji,njk->nik', r_vo, model_r)).as_rotvec()/sigma_rot
            pos = (p_go @ a.T + np.einsum('ij,njk,k->ni', a, r_go, x[9:12]) + x[6:9] - p_vo)/sigma_pos
            return np.r_[rot.ravel(), pos.ravel(), x[9:12]/prior]
        fit = least_squares(residual, np.r_[np.zeros(6), t_a, t_b], loss='soft_l1', f_scale=2., x_scale=.01)
        x = fit.x
        return (ra0 @ Rotation.from_rotvec(x[:3]).as_matrix(), rb0 @ Rotation.from_rotvec(x[3:6]).as_matrix(),
                x[6:9], x[9:12])

    # ----- SA -----
    def sa_residual(self, frames, r_vo, p_vo, correction, c_rotvec):
        c = Rotation.from_rotvec(c_rotvec).as_matrix()
        trial = Correction(correction.world_rotation, correction.world_translation,
                           correction.pnp_body_rotation, correction.pnp_body_translation, c, np.zeros(3))
        samples, kept, solutions = [], [], []
        for i, f in enumerate(frames):
            solved = grid_sa(f['sa_world'], f['sa_rays'], rotation(f['attitude_xyzw']), trial, self.r_oc, self.p_oc)
            if solved is None:
                continue
            truth = correction.world_rotation.T @ (p_vo[i] - correction.world_translation)
            # p_GO = p_GC - R_GO (p_OC + t)  ->  t sample = R_GO^T (p_GC - p_true) - p_OC
            samples.append(solved['r_go'].T @ (solved['p_gc'] - truth) - self.p_oc)
            kept.append(i)
            solutions.append((solved, truth))
        if len(samples) < 3:
            raise ValueError('too few shared-attitude solutions')
        lever, _ = _robust_vector(samples)
        residual = np.asarray([s['p_gc'] - s['r_go'] @ (self.p_oc + lever) - truth for s, truth in solutions])
        return residual, lever, kept

    def fit_sa(self, frames, offset, correction, start=None):
        frames = [f for f in frames if f['attitude_xyzw'] is not None and f['sa_rays'] is not None]
        frames = _spread(frames, int(self.o['maximum_fit_frames']))
        r_vo, p_vo = self.vicon(frames, offset)
        x0 = np.zeros(3) if start is None else np.asarray(start, float)
        fit = least_squares(lambda x: self.sa_residual(frames, r_vo, p_vo, correction, x)[0].ravel(), x0,
                            loss='soft_l1', f_scale=self.o['robust_scale_m'], x_scale=.01, max_nfev=60)
        residual, lever, kept = self.sa_residual(frames, r_vo, p_vo, correction, fit.x)
        out = Correction(correction.world_rotation, correction.world_translation, correction.pnp_body_rotation,
                         correction.pnp_body_translation, Rotation.from_rotvec(fit.x).as_matrix(), lever)
        errors = residual @ correction.world_rotation.T
        return out, errors, {'frames': len(kept), 'converged': bool(fit.success), 'evaluations': int(fit.nfev)}


def _robust_cost(errors, scale):
    z = (np.linalg.norm(errors, axis=1)/scale)**2
    return float(np.mean(2*(np.sqrt(1+z)-1)))


def _rms(errors):
    errors = np.asarray(errors).reshape(-1, 3)
    return float(np.sqrt(np.mean(np.sum(errors**2, axis=1)))) if len(errors) else None


def fit(recording, settings, *, tile_world=None):
    """Return (correction, diagnostics) from the training partition."""
    problem = Problem(recording, settings)
    o = problem.o
    lo, hi = map(float, o['time_offset_bounds_s']) if o['estimate_time_offset'] else (o['time_offset_s'],)*2
    frames = problem.prepare(recording['frames']['train'], offsets=(lo, hi))
    gated = [f for f in frames if f['gated']]
    stats = {'frames_with_vicon_support': len(frames), 'pnp_solved': sum(f['pnp'] is not None for f in frames),
             'pnp_gated': len(gated),
             'pnp_too_few_features': sum(f['pnp'] is not None and len(f['world']) <= o['pnp_min_features'] for f in frames),
             'sa_frames_with_attitude': sum(f['attitude_xyzw'] is not None for f in frames)}
    use_pnp = len(gated) >= int(o['pnp_minimum_frames'])
    if tile_world is None and not use_pnp:
        raise ValueError(f'only {len(gated)} PnP frames pass the gate and no tile-layout pose was captured; '
                         'A (grid -> world) cannot be determined. Capture the tile object or relax the PnP gate.')
    search = []
    if o['estimate_time_offset']:
        step = float(o['time_search_resolution_s'])
        grid = np.unique(np.r_[np.arange(lo, hi, step), hi])
        def score(offset):
            if use_pnp:
                _, errors, _ = problem.fit_pnp(gated, offset, tile_world)
            else:
                base = Correction(*tile_world)
                _, errors, _ = problem.fit_sa(_spread(frames, 200), offset, base)
            return _robust_cost(errors, o['robust_scale_m']), _rms(errors)
        for offset in grid:
            cost, rms = score(offset)
            search.append({'offset_s': float(offset), 'robust_cost': cost, 'rms_m': rms})
        best = min(search, key=lambda r: r['robust_cost'])['offset_s']
        for offset in np.clip(best + np.linspace(-step, step, 9), lo, hi):
            cost, rms = score(offset)
            search.append({'offset_s': float(offset), 'robust_cost': cost, 'rms_m': rms})
        search.sort(key=lambda r: r['offset_s'])
        offset = min(search, key=lambda r: r['robust_cost'])['offset_s']
    else:
        offset = float(o['time_offset_s'])
    if use_pnp:
        correction, pnp_errors, world_source = problem.fit_pnp(gated, offset, tile_world)
    else:
        correction, pnp_errors, world_source = Correction(*tile_world), np.zeros((0, 3)), 'tile_vicon'
        correction.pnp_body_rotation, correction.pnp_body_translation = np.eye(3), np.zeros(3)
    # Seed C from gated PnP camera rotations: R_GC = A_R^T R_W_fc C R_OC.
    start = None
    seeds = [f for f in gated if f['attitude_xyzw'] is not None]
    if len(seeds) >= 3:
        start = Rotation.from_matrix(_chordal_mean([
            (correction.world_rotation.T @ rotation(f['attitude_xyzw'])).T @ f['pnp']['r_gc'] @ problem.r_oc.T
            for f in seeds])).as_rotvec()
    correction, sa_errors, sa_info = problem.fit_sa(frames, offset, correction, start)
    diagnostics = {
        'time_offset_s': offset, 'time_search': search, 'world_from_grid_source': world_source,
        'training': {**stats, 'pnp_rmse_m': _rms(pnp_errors), 'sa_rmse_m': _rms(sa_errors), 'sa_fit': sa_info},
        'pnp_gate': {k: o[k] for k in ('pnp_min_features', 'pnp_max_position_std_m',
                                       'pnp_maximum_reprojection_rms_px', 'pnp_minimum_frames')},
        'pnp_correction_fitted': use_pnp,
        'magnitudes': magnitudes(correction)}
    return correction, diagnostics


def magnitudes(c):
    angle = lambda r: float(np.degrees(Rotation.from_matrix(r).magnitude()))
    return {'world_rotation_deg': angle(c.world_rotation), 'world_translation_m': float(np.linalg.norm(c.world_translation)),
            'pnp_body_rotation_deg': angle(c.pnp_body_rotation), 'pnp_body_translation_m': float(np.linalg.norm(c.pnp_body_translation)),
            'sa_attitude_rotation_deg': angle(c.sa_attitude_rotation), 'sa_lever_correction_m': float(np.linalg.norm(c.sa_lever_correction))}


def evaluate(recording, settings, correction, offset, partition):
    """Per-frame published-world errors against Vicon, corrected and as currently published."""
    problem = Problem(recording, settings)
    frames = problem.prepare(recording['frames'].get(partition, []), offsets=(offset, offset))
    identity = Correction()
    r_vo, p_vo = problem.vicon(frames, offset) if frames else (np.zeros((0, 3, 3)), np.zeros((0, 3)))
    records = []
    for f, r_true, p_true in zip(frames, r_vo, p_vo):
        row = {'session': partition, 'partition': partition, 'frame_id': f['frame_id'], 't': f['t'],
               'features': len(f['world']), 'height_m': float(p_true[2]),
               'vicon_position_m': p_true.tolist()}
        if f['pnp'] is not None:
            r, p = publish_pnp(f['pnp']['r_go'], f['pnp']['p_go'], correction)
            r0, p0 = publish_pnp(f['pnp']['r_go'], f['pnp']['p_go'], identity)
            row.update(pnp_gated=f['gated'], pnp_noise_m=f.get('pnp_noise_m'),
                       pnp_error_m=(p-p_true).tolist(), pnp_raw_error_m=(p0-p_true).tolist(),
                       pnp_rotation_error_deg=float(np.degrees(Rotation.from_matrix(r_true.T@r).magnitude())),
                       pnp_raw_rotation_error_deg=float(np.degrees(Rotation.from_matrix(r_true.T@r0).magnitude())))
        row['sa_features'] = len(f['sa_world'])
        if f['attitude_xyzw'] is not None and f['sa_rays'] is not None:
            r_fc = rotation(f['attitude_xyzw'])
            solved = grid_sa(f['sa_world'], f['sa_rays'], r_fc, correction, problem.r_oc, problem.p_oc)
            raw = grid_sa(f['sa_world'], f['sa_rays'], r_fc, identity, problem.r_oc, problem.p_oc)
            if solved is not None:
                row['sa_error_m'] = (publish_sa(solved['p_go'], correction)-p_true).tolist()
            if raw is not None:
                row['sa_raw_error_m'] = (publish_sa(raw['p_go'], identity)-p_true).tolist()
            row['fc_vs_vicon_attitude_deg'] = float(np.degrees(Rotation.from_matrix(r_true.T@r_fc).magnitude()))
        records.append(row)
    return records


def summarize(records):
    def stats(key, select=lambda r: True):
        values = np.asarray([r[key] for r in records if key in r and select(r)], float).reshape(-1, 3)
        if not len(values):
            return {'frames': 0, 'position_rmse_m': None, 'xyz_rmse_m': None, 'xyz_mean_m': None}
        return {'frames': len(values), 'position_rmse_m': _rms(values),
                'xyz_rmse_m': np.sqrt(np.mean(values**2, 0)).tolist(), 'xyz_mean_m': values.mean(0).tolist(),
                'p95_m': float(np.percentile(np.linalg.norm(values, axis=1), 95))}
    def angles(key, select):
        values = np.asarray([r[key] for r in records if key in r and select(r)], float)
        return float(np.sqrt(np.mean(values**2))) if len(values) else None
    gated = lambda r: r.get('pnp_gated')
    out = {'frames': len(records),
           'pnp_gated': stats('pnp_error_m', gated), 'pnp_gated_uncorrected': stats('pnp_raw_error_m', gated),
           'pnp_all': stats('pnp_error_m'), 'pnp_all_uncorrected': stats('pnp_raw_error_m'),
           'sa': stats('sa_error_m'), 'sa_uncorrected': stats('sa_raw_error_m'),
           'pnp_gated_rotation_rmse_deg': angles('pnp_rotation_error_deg', gated),
           'pnp_gated_rotation_rmse_deg_uncorrected': angles('pnp_raw_rotation_error_deg', gated)}
    # Height dependence that a rigid correction cannot remove (e.g. lens scale).
    for key in ('sa_error_m', 'pnp_error_m'):
        rows = [r for r in records if key in r and (key != 'pnp_error_m' or r.get('pnp_gated'))]
        if len(rows) > 10:
            h = np.asarray([r['height_m'] for r in rows])
            z = np.asarray([r[key][2] for r in rows])
            if np.ptp(h) > .1:
                out[key.replace('_error_m', '')+'_z_error_per_m_height'] = float(np.polyfit(h, z, 1)[0])
    return out


def accept(summary, diagnostics, settings, tile_check=None):
    a = options(settings)['acceptance']
    reasons = []
    if summary['frames'] < a['min_scored_frames']:
        reasons.append('validation:too_few_scored_frames')
    if summary['sa']['position_rmse_m'] is None or summary['sa']['position_rmse_m'] > a['max_sa_position_rmse_m']:
        reasons.append('validation:sa_position_rmse')
    if diagnostics['pnp_correction_fitted']:
        if summary['pnp_gated']['position_rmse_m'] is None or summary['pnp_gated']['position_rmse_m'] > a['max_pnp_position_rmse_m']:
            reasons.append('validation:pnp_position_rmse')
        rot = summary['pnp_gated_rotation_rmse_deg']
        if rot is None or rot > a['max_pnp_rotation_rmse_deg']:
            reasons.append('validation:pnp_rotation_rmse')
    else:
        reasons.append('pnp_correction_not_fitted:too_few_gated_pnp_frames')
    m = diagnostics['magnitudes']
    for name in ('world_rotation_deg', 'pnp_body_rotation_deg', 'sa_attitude_rotation_deg'):
        if m[name] > a['max_correction_rotation_deg']:
            reasons.append(f'implausible:{name}')
    for name in ('world_translation_m', 'pnp_body_translation_m', 'sa_lever_correction_m'):
        if m[name] > a['max_correction_translation_m']:
            reasons.append(f'implausible:{name}')
    lo, hi = options(settings)['time_offset_bounds_s']
    if options(settings)['estimate_time_offset'] and min(abs(diagnostics['time_offset_s']-lo), abs(diagnostics['time_offset_s']-hi)) < 1e-5:
        reasons.append('time_offset_at_bound')
    if tile_check and (tile_check['position_m'] > a['max_tile_shift_m'] or tile_check['rotation_deg'] > a['max_tile_shift_deg']):
        reasons.append('tile_moved_during_collection')
    return {'passed': not reasons, 'reasons': reasons, 'thresholds': a}
