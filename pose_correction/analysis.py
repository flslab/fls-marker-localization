"""Fit, score and report one recording; write the localizer profile."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from . import fit as fitting
from . import recording as recordings


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def _tile(settings, captures, base_dir):
    from joint_camera_calibration.data import load_tile, tile_options
    options = tile_options(settings)
    if captures:
        options['captures'] = list(captures)
    tile = load_tile(options, base_dir)
    if tile is None:
        return None, None
    # load_tile returns T_G_V; the profile needs A = T_W_G = (T_G_V)^-1.
    r_gv = np.asarray(tile['world']['rotation'])
    p_gv = np.asarray(tile['world']['position_m'])
    return (r_gv.T, -r_gv.T @ p_gv), tile


def _plot_records(records, corrected):
    rows = []
    for r in records:
        row = {key: r[key] for key in ('session', 'partition', 'frame_id', 't')}
        pnp_key, sa_key = ('pnp_error_m', 'sa_error_m') if corrected else ('pnp_raw_error_m', 'sa_raw_error_m')
        if pnp_key in r:
            row.update(position_error_m=r[pnp_key], pnp_qualified=bool(r.get('pnp_gated')),
                       pnp_features=r['features'], pnp_position_std_m=r.get('pnp_noise_m'))
        if sa_key in r:
            row['sa_position_error_m'] = r[sa_key]
        rows.append(row)
    return rows


def analyze(tracker, controller, intervals, settings, output, *, tile_captures=(), fit_receipt_ranges_s=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output/'pose_correction.json').unlink(missing_ok=True)
    data = recordings.load(tracker, controller, settings, intervals, fit_receipt_ranges_s=fit_receipt_ranges_s)
    world, tile = _tile(settings, tile_captures, output)
    correction, diagnostics = fitting.fit(data, settings.get('fit', {}), tile_world=world)
    offset = diagnostics['time_offset_s']
    partitions = {}
    all_records = []
    for name in intervals:
        records = fitting.evaluate(data, settings.get('fit', {}), correction, offset, name)
        partitions[name] = fitting.summarize(records)
        all_records.extend(records)
    tile_check = (tile or {}).get('capture_disagreement')
    held_out = partitions.get('validation') or partitions.get('confirmation')
    acceptance = fitting.accept(held_out, diagnostics, settings.get('fit', {}), tile_check)
    reference = data['reference']
    profile = {'schema_version': 1, 'image_size': reference['image_size'],
               'reference': {'calibration': reference['calibration'], 'camera_mount': reference['camera_mount']},
               **correction.to_profile(),
               'provenance': {'created_utc': datetime.now(timezone.utc).isoformat(), 'inputs': data['inputs'],
                              'time_offset_s': offset, 'world_from_grid_source': diagnostics['world_from_grid_source'],
                              'tile_object': (tile or {}).get('object'),
                              'validation': {k: held_out[k]['position_rmse_m'] for k in ('sa', 'pnp_gated')},
                              'method': 'pose_correction: designed mount, per-technique corrections fitted to Vicon'}}
    import cv2
    warnings = []
    if not cv2.__version__.startswith('4.'):
        # PnP initializers/LM differ between OpenCV majors on near-ambiguous
        # frames; the localizer is built against OpenCV 4.
        warnings.append(f'OpenCV {cv2.__version__} here; install opencv-python<5 to reproduce the localizer PnP exactly')
    result = {'status': 'accepted' if acceptance['passed'] else 'rejected', 'reasons': acceptance['reasons'],
              'warnings': warnings, 'opencv_python_version': cv2.__version__,
              'acceptance': acceptance, 'diagnostics': diagnostics, 'partitions': partitions,
              'counts': data['counts'], 'reference': reference, 'profile': profile,
              'tile': None if tile is None else {k: tile[k] for k in ('object', 'tile_in_vicon', 'capture_disagreement', 'unavailable')},
              'vicon_timing': data['vicon']}
    _write(output/'result.json', result)
    _write(output/'records.json', all_records)
    if acceptance['passed']:
        _write(output/'pose_correction.json', profile)
    else:
        _write(output/'pose_correction.rejected.json', profile)
    from joint_camera_calibration.validation import plot_pnp_sa_errors
    label = f"PnP (>{diagnostics['pnp_gate']['pnp_min_features']} features, gated)"
    plot_pnp_sa_errors(_plot_records(all_records, True), output, pnp_label=label, sa_label='SA (controller attitude)',
                       name='pnp_sa_vicon_error', title='Corrected published position error vs Vicon')
    plot_pnp_sa_errors(_plot_records(all_records, False), output, pnp_label=label, sa_label='SA (controller attitude)',
                       name='pnp_sa_vicon_error_uncorrected', title='Uncorrected (designed mount) position error vs Vicon')
    write_report(result, output)
    return result


def write_report(result, output):
    def fmt(value, scale=1., unit=''):
        return 'n/a' if value is None else f'{value*scale:.2f}{unit}'
    m = result['diagnostics']['magnitudes']
    lines = ['# Pose correction (designed mount, PnP and SA fitted to Vicon)', '',
             f"Status: **{result['status']}**" + (f" ({', '.join(result['reasons'])})" if result['reasons'] else ''), '',
             *[f'Warning: {w}' for w in result.get('warnings', [])], '',
             f"Mount used: designed/effective localizer mount {'from a drone_calibration profile' if result['reference']['drone_calibration_applied'] else 'inline in localizer.json'}; "
             f"lens from the localizer log. Grid->world from **{result['diagnostics']['world_from_grid_source']}**. "
             f"Time offset {result['diagnostics']['time_offset_s']*1000:.1f} ms.", '',
             '| Correction | Rotation | Translation |', '| --- | ---: | ---: |',
             f"| World from grid (A, shared) | {m['world_rotation_deg']:.3f} deg | {m['world_translation_m']*1000:.1f} mm |",
             f"| PnP body (B) | {m['pnp_body_rotation_deg']:.3f} deg | {m['pnp_body_translation_m']*1000:.1f} mm |",
             f"| SA attitude / lever arm (C, t_sa) | {m['sa_attitude_rotation_deg']:.3f} deg | {m['sa_lever_correction_m']*1000:.1f} mm |",
             '', '| Split | Technique | Frames | Uncorrected RMSE (mm) | Corrected RMSE (mm) | Corrected p95 (mm) | Corrected x/y/z mean (mm) |',
             '| --- | --- | ---: | ---: | ---: | ---: | --- |']
    for name, s in result['partitions'].items():
        for label, key in (('PnP gated', 'pnp_gated'), ('PnP all', 'pnp_all'), ('SA', 'sa')):
            v, raw = s[key], s[key+'_uncorrected']
            if v['frames']:
                lines.append(f"| {name} | {label} | {v['frames']} | {fmt(raw['position_rmse_m'], 1000)} | "
                             f"{fmt(v['position_rmse_m'], 1000)} | {fmt(v.get('p95_m'), 1000)} | "
                             + '/'.join(f'{x*1000:+.1f}' for x in v['xyz_mean_m']) + ' |')
        slopes = [f"{k.replace('_z_error_per_m_height', '')}: {v*1000:+.1f} mm z per m height"
                  for k, v in s.items() if k.endswith('_z_error_per_m_height')]
        if slopes:
            lines.append(f"\n{name}: height-dependent z error ({'; '.join(slopes)}). A rigid correction cannot remove this; it points at lens scale or grid pitch.\n")
    lines += ['', 'Plots: `pnp_sa_vicon_error.png` (corrected) and `pnp_sa_vicon_error_uncorrected.png` (as published today).',
              '', '## Details', '', '```json', json.dumps({k: result[k] for k in ('acceptance', 'counts', 'tile')}, indent=2),
              json.dumps({k: v for k, v in result['diagnostics'].items() if k != 'time_search'}, indent=2), '```']
    (Path(output)/'report.md').write_text('\n'.join(lines)+'\n')
