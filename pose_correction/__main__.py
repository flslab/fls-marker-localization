"""Entry points.

    python -m pose_correction run [--drone lb8] [...]     # fly through the orchestrator, fit, (install)
    python -m pose_correction fit --run RUN [--output DIR] # refit a saved recording (also joint_camera_calibration runs)
    python -m pose_correction deploy RUN                   # install an accepted result
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def _fit(argv):
    from joint_camera_calibration.workflow import _source_timing_defaults
    from .workflow import analyze_run, default_settings
    parser = argparse.ArgumentParser(prog='python -m pose_correction fit')
    parser.add_argument('--run', required=True, type=Path, help='Run folder with workflow_state.json')
    parser.add_argument('--output', type=Path, help='Result folder (default: RUN/result)')
    parser.add_argument('--phase', default='calibration', choices=('calibration', 'confirmation'))
    tiles = parser.add_mutually_exclusive_group()
    tiles.add_argument('--tile-capture', action='append', type=Path, default=[], help='tile_vicon.py capture (repeatable)')
    tiles.add_argument('--no-tile-vicon', action='store_true')
    args = parser.parse_args(argv)
    run = args.run.expanduser().resolve()
    state = json.loads((run/'workflow_state.json').read_text())
    record = dict(state[f'{args.phase}_recording'])
    saved = run/'settings.json' if (run/'settings.json').is_file() else run/'config.json'
    settings = default_settings(state['drone']['id'])
    source = json.loads(saved.read_text())
    for key in ('clock', 'vicon', 'camera_timing', 'fit', 'tile_vicon', 'validation'):
        if key in source:
            settings[key] = source[key]
    if 'camera_timing' not in source:
        _source_timing_defaults(settings)
    if args.no_tile_vicon:
        settings['tile_vicon'] = {'object': None}
        record.pop('tile_vicon', None)
    elif args.tile_capture:
        record['tile_vicon'] = {'object': settings['tile_vicon'].get('object', 'pixytile'),
                                'captures': [str(p.resolve()) for p in args.tile_capture]}
    output = args.output or run/('result' if state.get('method') == 'pose_correction' else 'pose_correction_result')
    result = analyze_run(run, settings, record, state['drone']['id'], output=output)
    return 0 if result['status'] == 'accepted' else 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv and argv[0] in ('run', 'fit', 'deploy') else 'run'
    if command == 'fit':
        return _fit(argv)
    if command == 'deploy':
        from .deploy import main as deploy_main
        return deploy_main(argv)
    from .workflow import main as run_main
    return run_main(argv)


if __name__ == '__main__':
    raise SystemExit(main())
