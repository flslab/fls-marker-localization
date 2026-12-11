"""Install an accepted pose_correction.json on its drone, with backup and readback.

Destination: ``~/.config/fls-localizer/pose_correction.json``. The drone's
localizer.json must select it through ``pose_correction.file`` and its
localizer must be built with pose-correction support. Before writing, a fresh
probe checks that the drone's effective lens and mount equal the profile's
reference (the localizer refuses to start otherwise). Nothing is restarted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np

_REMOTE = r'''
import hashlib, json, os, pathlib, socket, sys, tempfile
from datetime import datetime, timezone
request = json.load(sys.stdin)
data = request['profile_text'].encode()
if hashlib.sha256(data).hexdigest() != request['profile_sha256']: raise ValueError('incoming profile hash differs')
config_path = pathlib.Path(request['localizer_config_path']).expanduser().resolve()
config = json.loads(config_path.read_text())
target = pathlib.Path.home()/'.config'/'fls-localizer'/'pose_correction.json'
setting = config.get('pose_correction') or {}
name = setting.get('file')
if not name: raise ValueError('localizer.json has no pose_correction.file; update the localizer checkout (config/localizer.json) first')
configured = pathlib.Path(name).expanduser()
if not configured.is_absolute(): configured = config_path.parent/configured
if configured.resolve() != target.resolve(): raise ValueError('localizer.json selects a different pose_correction.file: '+str(configured))
source = (config_path.parent.parent/'src'/'config.cpp')
if 'applyPoseCorrection' not in source.read_text(): raise ValueError('drone localizer source lacks pose-correction support; update and rebuild it first')
if target.is_symlink(): raise ValueError('destination is a symlink')
backup = None
if request['mode'] == 'write':
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if target.exists():
        backup = target.with_name(target.name+'.bak.'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ'))
        backup.write_bytes(target.read_bytes())
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix='.pose_correction.', delete=False) as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno()); temporary = stream.name
    os.replace(temporary, target)
current = target.read_bytes() if target.exists() else None
digest = hashlib.sha256(current).hexdigest() if current is not None else None
print(json.dumps({'path': str(target), 'hostname': socket.gethostname(), 'sha256': digest,
                  'backup': None if backup is None else str(backup), 'verified': digest == request['profile_sha256']}))
'''


def _ssh(drone, request, runner=subprocess.run):
    user, host = str(drone['user']), str(drone['ip'])
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', user) or not re.fullmatch(r'[A-Za-z0-9_.:-]+', host):
        raise ValueError('invalid SSH user or host')
    completed = runner(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', f'{user}@{host}',
                        shlex.join(['python3', '-c', _REMOTE])], input=json.dumps(request),
                       capture_output=True, text=True, timeout=60, check=False)
    if completed.returncode:
        raise ValueError(f"remote {request['mode']} failed: {completed.stderr.strip()[-1500:]}")
    return json.loads(completed.stdout)


def check_reference(profile, localizer_config):
    """The live localizer must run exactly the lens and mount the correction was fitted with."""
    ref = profile['reference']
    pairs = [(ref['calibration']['camera_matrix'], localizer_config['calibration']['camera_matrix'], 'camera_matrix'),
             (ref['calibration']['distortion_coefficients'], localizer_config['calibration']['distortion_coefficients'], 'distortion'),
             (ref['camera_mount']['camera_to_drone_rotation'], localizer_config['camera_mount']['camera_to_drone_rotation'], 'mount rotation'),
             (ref['camera_mount']['position_drone_flu_m'], localizer_config['camera_mount']['position_drone_flu_m'], 'mount position')]
    for fitted, live, name in pairs:
        a, b = np.asarray(fitted, float), np.asarray(live, float)
        if a.shape != b.shape or not np.allclose(a, b, atol=1e-9, rtol=0):
            raise ValueError(f'drone {name} differs from the one this correction was fitted with; refit before installing')
    camera = localizer_config['camera']
    if [camera['width'], camera['height']] != list(profile['image_size']):
        raise ValueError('drone camera mode differs from the fitted image size')


def deploy(drone, run_dir, *, probe, common, runner=subprocess.run):
    run_dir = Path(run_dir).expanduser().resolve()
    result = json.loads((run_dir/'result'/'result.json').read_text())
    if result.get('status') != 'accepted':
        raise ValueError('only an accepted pose correction can be installed')
    path = run_dir/'result'/'pose_correction.json'
    raw = path.read_text()
    profile = json.loads(raw)
    snapshot = probe(drone, common)
    check_reference(profile, snapshot['localizer_config'])
    request = {'profile_text': raw, 'profile_sha256': hashlib.sha256(raw.encode()).hexdigest(),
               'localizer_config_path': snapshot['config_path']}
    _ssh(drone, {**request, 'mode': 'check'}, runner)
    written = _ssh(drone, {**request, 'mode': 'write'}, runner)
    after = _ssh(drone, {**request, 'mode': 'read'}, runner)
    if not after.get('verified') or after['path'] != written['path']:
        raise ValueError('remote readback did not match the accepted correction')
    report = {'status': 'deployed', 'drone': drone['id'], 'remote_path': after['path'], 'backup': written.get('backup'),
              'sha256': request['profile_sha256'], 'activation': 'next normal localizer start'}
    (run_dir/'deployment.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description='Install an accepted pose correction from a run folder')
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args(argv)
    from joint_camera_calibration.runtime_probe import probe_drone
    state = json.loads((args.run_dir/'workflow_state.json').read_text())
    try:
        report = deploy(state['drone'], args.run_dir, probe=probe_drone, common=state['info']['manifest']['common'])
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print(f'Not installed: {error}', file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
