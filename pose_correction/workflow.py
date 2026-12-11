"""One-command pose-correction calibration through the configured orchestrator.

Everything is derived automatically: drone and Vicon object from the
orchestrator manifest, lens and designed mount from the drone's effective
localizer config, timing support and clock evidence from the drone probe, the
route from the reviewed joint-calibration flight envelope (or its defaults),
and the tile-layout object (``pixytile`` unless disabled). One Vicon-flown
flight is split into training and held-out validation.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import uuid

from joint_camera_calibration import workflow as joint

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT/'pose_correction'


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    joint._write(path, value)


def default_settings(drone_id):
    """Flight envelope: the user's reviewed joint-calibration settings, else factory defaults."""
    from joint_camera_calibration.flight import DEFAULTS
    flight = dict(DEFAULTS)
    saved = ROOT/'joint_camera_calibration'/'settings.local.json'
    if saved.is_file():
        reviewed = _read(saved).get('flight') or {}
        flight.update({k: v for k, v in reviewed.items() if k in DEFAULTS})
    flight['drone'] = drone_id
    return {'flight': flight, 'tile_vicon': {'object': 'pixytile'}, 'fit': {},
            'vicon': {'units': 'm'}, 'validation': {'max_gap_s': .05},
            'flight_source': 'joint_camera_calibration/settings.local.json' if saved.is_file() else 'factory defaults'}


def _apply_tile(settings, args):
    if getattr(args, 'no_tile_vicon', False):
        settings['tile_vicon']['object'] = None
    elif getattr(args, 'tile_vicon_object', None):
        settings['tile_vicon']['object'] = args.tile_vicon_object.strip() or None


def analyze_run(run_dir, settings, record, drone_id, *, output=None):
    """Fit and score a saved recording (also works on joint_camera_calibration runs)."""
    import yaml
    from .analysis import analyze
    controller = _read(record['controller'])
    mission = yaml.safe_load(Path(record['mission']).read_text())
    intervals = joint._intervals(settings, controller, mission, drone_id)
    output = Path(output or Path(run_dir)/'result')
    _write(output/'intervals.json', intervals)
    clock = settings['clock']
    scale, offset = float(clock.get('scale', 1)), float(clock.get('offset_s', 0))
    ranges = [[intervals['train'][0]*scale+offset, intervals['train'][1]*scale+offset]]
    captures = (record.get('tile_vicon') or {}).get('captures', [])
    # The recording's own verified clock evidence maps its timestamps.
    local = {**settings, 'clock': record.get('clock') or settings['clock']}
    result = analyze(record['tracker'], record['controller'],
                     {'train': intervals['train'], 'validation': intervals['validation']},
                     local, output, tile_captures=captures, fit_receipt_ranges_s=ranges)
    print(f"Pose correction: {result['status']}. Report: {output/'report.md'}", flush=True)
    for reason in result['reasons']:
        print('  '+reason, flush=True)
    return result


def run(args, *, services=None, ask=input):
    services = services or joint._services()
    if args.resume:
        run_dir = Path(args.resume).expanduser().resolve()
        state = _read(run_dir/'workflow_state.json')
        settings = _read(run_dir/'settings.json')
        if state.get('plan_only'):
            raise ValueError('This was a plan-only run; start a new run to fly')
        _apply_tile(settings, args)
        print('Resuming:', run_dir, flush=True)
    else:
        info = services.inspect(args.orchestrator or joint._default_orchestrator(), args.manifest)
        if not args.plan_only and info['manifest'].get('network', {}).get('mode', 'wifi') != 'wifi':
            raise ValueError('The live workflow requires the configured Wi-Fi network for its SSH clock probes')
        drone_id = joint._choose_drone(info, {}, args.drone, ask, plan_only=args.plan_only)
        drone = copy.deepcopy(next(d for d in info['drones'] if d['id'] == drone_id))
        if not drone.get('obj_name', drone.get('label')):
            raise ValueError(f"Configure {drone_id}'s obj_name (its Vicon rigid body) in the orchestrator manifest")
        settings = default_settings(drone_id)
        _apply_tile(settings, args)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+drone_id+'_'+uuid.uuid4().hex[:6]
        run_dir = Path(args.output).expanduser().resolve() if args.output else PACKAGE/'output'/'runs'/stamp
        run_dir.mkdir(parents=True, exist_ok=False)
        state = {'version': 1, 'method': 'pose_correction', 'run_dir': str(run_dir), 'info': info,
                 'drone': drone, 'plan_only': args.plan_only, 'status': 'setup'}
        if args.plan_only:
            joint._source_timing_defaults(settings)
            python_bin = args.orchestrator_python or info.get('python_bin', sys.executable)
        else:
            probe = services.probe(drone, info['manifest']['common'])
            joint._source_timing_defaults(settings, probe)
            probe = joint._ensure_source_timing_runtime(settings, probe, drone, info, run_dir, args, services, ask)
            joint._source_timing_defaults(settings, probe)
            _write(run_dir/'initial_probe.json', probe)
            state['initial_probe'] = probe
            drone['_joint_clock_evidence'] = probe['clock_evidence']
            drone['_joint_localizer_config'] = probe['localizer_config']
            settings['clock'] = copy.deepcopy(probe['clock_evidence'])
            python_bin = joint._python_for_orchestrator(info, args.orchestrator_python, ask=ask,
                                                       no_setup_prompts=args.no_setup_prompts)
            runtime = probe['localizer_config']
            print('Lens and mount from the drone (used as is, not calibrated):\n'
                  f"  camera_matrix={runtime['calibration']['camera_matrix']}\n"
                  f"  mount rotation={runtime['camera_mount']['camera_to_drone_rotation']} "
                  f"position={runtime['camera_mount']['position_drone_flu_m']}", flush=True)
        from joint_camera_calibration.flight import build_flight, render_mission
        mission, metadata = build_flight(settings['flight'])
        mission_path = run_dir/'missions'/'calibration.yaml'
        mission_path.parent.mkdir(parents=True)
        mission_path.write_text(render_mission(mission))
        _write(mission_path.with_suffix('.metadata.json'), metadata)
        # The FC gets Vicon position only, so its attitude (used by SA) comes from
        # its own estimator as in deployment; the full Vicon pose is still logged.
        plan = services.stage(info, drone_id, mission_path, run_dir/'calibration', f'{drone_id}_pose_correction',
                              python_bin=python_bin, source_timing=settings['vicon'].get('timing_mode') == 'source',
                              vicon_position_only=True)
        if args.skip_record:
            plan['argv'].append('--skip-record')
            _write(Path(plan['run_dir'])/'launch_plan.json', plan)
        state['plans'] = {'calibration': plan}
        _write(run_dir/'settings.json', settings)
        _write(run_dir/'workflow_state.json', state)
        f = settings['flight']
        print(f"Drone {drone_id} (Vicon object {drone.get('obj_name', drone.get('label'))}); "
              f"tile object: {settings['tile_vicon']['object'] or 'none (grid->world from PnP)'}; "
              "Vicon to FC: position only; localizer: record only\n"
              f"Route: {metadata.get('duration_s', 0):.0f} s within x/y/z {f['minimum_xyz_m']} .. {f['maximum_xyz_m']} m "
              f"({settings['flight_source']}); max {f['maximum_speed_m_s']} m/s\nRun folder: {run_dir}", flush=True)
        if args.plan_only:
            import shlex
            print('Plan only: nothing contacted. Launch:', shlex.join(plan['argv']), flush=True)
            return 0
    _write(run_dir/'settings.json', settings)
    record = joint._collect('calibration', state, settings, services, run_dir, ask=ask)
    result = analyze_run(run_dir, settings, record, state['drone']['id'])
    state.update(status='accepted' if result['status'] == 'accepted' else 'rejected', reasons=result['reasons'])
    _write(run_dir/'workflow_state.json', state)
    if result['status'] != 'accepted':
        return 2
    deploy = args.deploy
    if deploy is None and sys.stdin.isatty():
        deploy = str(ask(f"Install {run_dir/'result'/'pose_correction.json'} on {state['drone']['id']}? [y/N] ")).strip().lower() in ('y', 'yes')
    if deploy:
        from .deploy import deploy as install
        report = install(state['drone'], run_dir, probe=services.probe, common=state['info']['manifest']['common'])
        print(f"Installed and verified {report['remote_path']}; active at the next localizer start.", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--drone')
    parser.add_argument('--orchestrator', type=Path, help='Orchestrator directory (default: ../lightbender/orchestrator)')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--orchestrator-python')
    parser.add_argument('--output', type=Path, help='New run folder')
    parser.add_argument('--resume', type=Path, help='Resume a run; a completed recording is reused')
    parser.add_argument('--plan-only', action='store_true', help='Write the mission and launch plan without contacting hardware')
    tiles = parser.add_mutually_exclusive_group()
    tiles.add_argument('--tile-vicon-object', metavar='NAME', help='Tile-layout Vicon rigid body (default: pixytile)')
    tiles.add_argument('--no-tile-vicon', action='store_true', help='Fit grid->world from PnP instead of the tile object')
    parser.add_argument('--install-timing-support', action='store_true')
    parser.add_argument('--no-setup-prompts', action='store_true')
    cameras = parser.add_mutually_exclusive_group()
    cameras.add_argument('--skip-record', dest='skip_record', action='store_true', default=True)
    cameras.add_argument('--external-cameras', dest='skip_record', action='store_false')
    parser.add_argument('--deploy', action=argparse.BooleanOptionalAction, default=None,
                        help='Install an accepted correction on the drone (default: ask)')
    args = parser.parse_args(argv)
    if args.resume and (args.output or args.plan_only or args.drone or args.orchestrator or args.manifest):
        parser.error('--resume uses the saved drone, manifest and run folder')
    try:
        return run(args)
    except (KeyboardInterrupt, InterruptedError):
        print('\nStopped. Completed recordings are kept; use --resume with the printed run folder.', file=sys.stderr)
        return 130
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f'Pose correction stopped: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
