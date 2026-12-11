"""Read one orchestrator recording into per-frame localizer inputs and Vicon poses.

Only what the drone itself used is read: the localizer's selected
correspondences (``matched_markers``), the controller attitude it used for
shared attitude, and its effective lens and mount from the log snapshot.
Logged pose outputs are deliberately not used, so an already-installed
correction never feeds back into a refit.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from joint_camera_calibration.data import PoseSeries, _clock, _vicon_rows
from joint_camera_calibration.timing import camera_timestamp


BOOTSTRAP_STATES = ('mygrid_decoding', 'initial_pose_ready')


def _read(path):
    return json.loads(Path(path).read_text())


def localizer_reference(tracker):
    """Effective intrinsics, mount and image size recorded by the localizer."""
    config = tracker.get('config', {})
    calibration = config.get('calibration') or {}
    mount = config.get('camera_mount') or {}
    if 'camera_matrix' not in calibration or 'camera_to_drone_rotation' not in mount:
        raise ValueError('tracker log lacks the effective calibration/camera_mount snapshot')
    args = tracker.get('args', {})
    size = [args.get('cam_width'), args.get('cam_height')]
    if None in size:
        raise ValueError('tracker log lacks the camera image size')
    grid = config.get('marker_grid', {})
    return {'calibration': {'camera_matrix': calibration['camera_matrix'],
                            'distortion_coefficients': calibration['distortion_coefficients']},
            'camera_mount': {'camera_to_drone_rotation': mount['camera_to_drone_rotation'],
                             'position_drone_flu_m': mount['position_drone_flu_m']},
            'image_size': [int(size[0]), int(size[1])],
            'drone_calibration_applied': bool((config.get('drone_calibration') or {}).get('applied')),
            'pose_correction_applied_during_recording': bool((config.get('pose_correction') or {}).get('applied')),
            'pnp_solver': grid.get('pnp_solver') or 'sqpnp',
            'shared_attitude_max_points': grid.get('shared_attitude_max_points', grid.get('maximum_pose_points')),
            'pnp_max_points': grid.get('pnp_max_points', grid.get('maximum_pose_points'))}


def load(tracker_path, controller_path, settings, intervals, *, fit_receipt_ranges_s=None):
    """Frames per partition plus one Vicon series. ``intervals`` maps partition -> [start, end)."""
    tracker, controller = _read(tracker_path), _read(controller_path)
    reference = localizer_reference(tracker)
    clock = _clock(settings['clock'])
    vicon_options = {'units': 'm', **settings.get('vicon', {})}
    rows, vicon_provenance = _vicon_rows(controller, vicon_options, clock, fit_receipt_ranges_s=fit_receipt_ranges_s)
    series = PoseSeries(rows)
    camera_settings = settings.get('camera_timing', {})
    partitions = {name: [] for name in intervals}
    counts = {name: {'frames': 0, 'fewer_than_four_markers': 0, 'no_attitude': 0} for name in intervals}
    for index, frame in enumerate(tracker.get('frames', [])):
        raw = float(frame['time'])
        name = next((n for n, (lo, hi) in intervals.items() if lo <= raw < hi), None)
        if name is None:
            continue
        counts[name]['frames'] += 1
        t, _ = camera_timestamp(frame, camera_settings)
        t = float(t)*clock['scale'] + clock['offset_s']
        loc = frame.get('blob_grid_localization') or {}
        markers = loc.get('matched_markers') or []
        # Each technique uses its own subset; older logs shared one set.
        pnp = [m for m in markers if m.get('used_by_pnp', True)]
        shared = [m for m in markers if m.get('used_by_shared_attitude', True)]
        if len(pnp) < 4 and len(shared) < 4:
            counts[name]['fewer_than_four_markers'] += 1
            continue
        if loc.get('state') in BOOTSTRAP_STATES:
            # Bootstrap PnP adds a height prior and SA is not yet running.
            counts[name]['bootstrap'] = counts[name].get('bootstrap', 0) + 1
            continue
        attitude = loc.get('shared_attitude') or {}
        q = attitude.get('quaternion_xyzw') if attitude.get('valid') else None
        accepted = loc.get('pose_accepted_by_technique') or {}
        if q is None:
            counts[name]['no_attitude'] += 1
        partitions[name].append({
            'index': index, 'frame_id': frame.get('frame_id', index), 't': t, 'raw_time_s': raw,
            'world': np.asarray([m['global_position'] for m in pnp], float).reshape(-1, 3),
            'image': np.asarray([[m['image_x'], m['image_y']] for m in pnp], float).reshape(-1, 2),
            'sa_world': np.asarray([m['global_position'] for m in shared], float).reshape(-1, 3),
            'sa_image': np.asarray([[m['image_x'], m['image_y']] for m in shared], float).reshape(-1, 2),
            'attitude_xyzw': None if q is None else np.asarray(q, float),
            # The drone's own acceptance; only accepted poses are published.
            'pnp_accepted': bool(accepted.get('pnp', True)),
            'sa_accepted': bool(accepted.get('shared_attitude', True)),
            'state': loc.get('state'), 'grid_type': loc.get('grid_type')})
    return {'reference': reference, 'series': series, 'frames': partitions, 'counts': counts,
            'vicon': vicon_provenance, 'clock': clock,
            'inputs': {str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
                       for p in (tracker_path, controller_path)}}
