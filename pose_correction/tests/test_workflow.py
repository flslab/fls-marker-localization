import argparse
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from joint_camera_calibration import orchestrator_bridge as bridge
from pose_correction import workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.orchestrator = root/'configured'
        self.orchestrator.mkdir()
        (self.orchestrator/'orchestrator.py').write_text('# --illumination --skip-dispatcher --vicon-full-pose --save-tracker --vicon-source-metadata --vicon-async-callbacks vicon_position_only\n')
        manifest = {'controller': {'mission_path': 'SFL', 'mission_files': [], 'downloads_file': 'downloads.json'},
                    'common': {'work_dir': '/home/fls/controller', 'venv_path': '/home/fls/env'},
                    'mission': {}, 'mocap': {'type': 'vicon', 'ip': 'vicon'},
                    'drones': [{'id': 'lb8', 'ip': 'drone', 'user': 'fls', 'obj_name': 'lb_cf', 'type': 'V'}]}
        (self.orchestrator/'swarm_manifest.yaml').write_text(yaml.safe_dump(manifest))
        self.output = root/'run'
        self.events = []
        runtime = {'camera': {'width': 640, 'height': 400},
                   'calibration': {'camera_matrix': [[475, 0, 319.5], [0, 475, 199.5], [0, 0, 1]], 'distortion_coefficients': [0]*5},
                   'camera_mount': {'camera_to_drone_rotation': [[0, -1, 0], [-1, 0, 0], [0, 0, -1]], 'position_drone_flu_m': [0, 0, 0]}}
        self.probe = {'timing_capabilities': dict(controller_source_metadata=True, controller_async_callbacks=True,
                                                  camera_source_metadata=True, camera_binary_metadata=True,
                                                  vicon_backend_available=True, vicon_frame_metadata_api=1),
                      'localizer_config': runtime, 'hostname': 'drone', 'boot_id': 'b', 'config_path': '/x/localizer.json',
                      'clock_evidence': {'verified': True, 'scale': 1., 'offset_s': 0., 'basis': 'test',
                                         'timestamp_field': 'wait_return_monotonic_s', 'allow_receipt_time': True}}
        self.services = SimpleNamespace(inspect=bridge.inspect_orchestrator, stage=bridge.stage_run,
            discover=self.discover,
            launch=self.launch, probe=lambda *a: copy.deepcopy(self.probe),
            verify_clocks=lambda *a: {'verified': True, 'basis': 'fixture', 'scale': 1., 'offset_s': 0.},
            capture_tile=self.capture)
        patch.object(workflow.joint, '_python_for_orchestrator', return_value=sys.executable).start()
        patch.object(workflow.joint, '_recording_hashes', return_value={}).start()
        patch.object(workflow, 'PACKAGE', root/'package').start()
        self.addCleanup(patch.stopall)

    def discover(self, plan):
        folder = Path(self.temp.name)/'logs'
        folder.mkdir(exist_ok=True)
        for name in ('t', 'c'):
            (folder/name).write_text('{"frames": []}')
        return {'tracker': str(folder/'t'), 'controller': str(folder/'c'), 'mission': plan['mission_path']}

    def launch(self, plan):
        self.events.append('launch')
        return 0

    def capture(self, python_bin, host, options, output):
        self.events.append(('tile', options['object']))
        return str(output)

    def args(self, **changes):
        values = dict(resume=None, orchestrator=self.orchestrator, manifest=None, drone='lb8', output=self.output,
                      plan_only=False, orchestrator_python=sys.executable, tile_vicon_object=None, no_tile_vicon=False,
                      install_timing_support=False, no_setup_prompts=True, skip_record=True, deploy=False)
        values.update(changes)
        return argparse.Namespace(**values)

    def test_plan_only_contacts_nothing_and_writes_route(self):
        def forbidden(*a, **k):
            raise AssertionError('hardware contacted')
        self.services.probe = self.services.launch = self.services.capture_tile = forbidden
        self.assertEqual(workflow.run(self.args(plan_only=True), services=self.services, ask=forbidden), 0)
        settings = json.loads((self.output/'settings.json').read_text())
        self.assertEqual(settings['tile_vicon']['object'], 'pixytile')
        self.assertTrue((self.output/'missions'/'calibration.yaml').is_file())
        plan = json.loads((self.output/'calibration'/'launch_plan.json').read_text())
        self.assertIn('--skip-record', plan['argv'])
        drone = yaml.safe_load(Path(plan['manifest_path']).read_text())['drones'][0]
        # Vicon position only to the FC; localizer recorded, not forwarded.
        self.assertTrue(drone['vicon_position_only'] and drone['vicon'] and drone['save_tracker'])
        self.assertFalse(drone['tracker'])

    def test_one_flight_with_tile_captures_then_fit_and_no_install(self):
        seen = {}
        def analyze(run_dir, settings, record, drone_id, **kwargs):
            seen.update(record=record, settings=settings, drone=drone_id)
            return {'status': 'accepted', 'reasons': []}
        with patch.object(workflow, 'analyze_run', analyze):
            code = workflow.run(self.args(tile_vicon_object='tiles_b'), services=self.services, ask=lambda _: 'n')
        self.assertEqual(code, 0)
        self.assertEqual(self.events, [('tile', 'tiles_b'), 'launch', ('tile', 'tiles_b')])
        self.assertEqual(seen['drone'], 'lb8')
        self.assertEqual(len(seen['record']['tile_vicon']['captures']), 2)
        self.assertEqual(seen['settings']['clock']['timestamp_field'], 'wait_return_monotonic_s')
        self.assertFalse((self.output/'deployment.json').exists())

    def test_rejected_fit_returns_2_and_disabled_tile(self):
        with patch.object(workflow, 'analyze_run', lambda *a, **k: {'status': 'rejected', 'reasons': ['x']}):
            code = workflow.run(self.args(no_tile_vicon=True), services=self.services, ask=lambda _: 'n')
        self.assertEqual(code, 2)
        self.assertEqual(self.events, ['launch'])

    def test_cli(self):
        with patch.object(workflow, 'run', return_value=0) as run:
            workflow.main(['--drone', 'lb8', '--no-tile-vicon', '--deploy'])
            self.assertTrue(run.call_args.args[0].no_tile_vicon)
            self.assertTrue(run.call_args.args[0].deploy)


if __name__ == '__main__':
    unittest.main()
