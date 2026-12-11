import test from 'node:test';
import assert from 'node:assert/strict';
import { classifyPose, createLogModel, flattenObject, formatRawTime, gridMarkerKey, timeToSeconds } from './logModel.js';
import { AXIS_COLORS, gridCellPosition, rawRotationQuaternion, rawToScene } from './sceneMath.js';

test('maps the defined right-handed frames into a Z-up RGB scene', () => {
  assert.deepEqual(rawToScene([1, 2, 3]).toArray(), [1, 3, -2]);
  assert.deepEqual(AXIS_COLORS, { x: 0xff0000, y: 0x00ff00, z: 0x0000ff });
  const rotatedX = rawToScene([1, 0, 0]).applyQuaternion(rawRotationQuaternion([0, 0, Math.PI / 2]));
  assert.ok(rotatedX.distanceTo(rawToScene([0, 1, 0])) < 1e-12);
});

test('maps grid rows to world -X and columns to world -Y', () => {
  const origin = [0.2, 0.4, 0.5];
  assert.deepEqual(gridCellPosition(origin, 0.1, 0, 0), origin);
  assert.deepEqual(gridCellPosition(origin, 0.1, 2, 3), [0, 0.09999999999999998, 0.5]);
});

test('models current blob-grid camera records without losing diagnostics', () => {
  const raw = {
    args: { aruco_mode: false },
    config: { blob_grid_localization_enabled: true, marker_grid: { rows: 2, cols: 2 } },
    frames: [{
      time: 4,
      frame_id: 7,
      blobs: [{ id: 3, x: 12, y: 14 }],
      poses: [{
        camera_pose: true, source: 'blob_grid',
        camera_position: [1, 2, -3], camera_orientation: [0.1, 0.2, 0.3],
        drone_position: [1.1, 2.1, -2.9], drone_position_filtered: [1.2, 2.2, -2.8],
        drone_orientation: [0.4, 0.5, 0.6], marker_position: [-1, -2, 3], markers_used: 4,
      }],
      blob_grid_localization: { status: 'success', pose_valid: true, accepted_marker_count: 4, matched_markers: [] },
    }],
  };
  const model = createLogModel(raw, 'grid.json');
  assert.equal(model.mode, 'Blob grid');
  assert.equal(model.frames[0].frameId, 7);
  assert.deepEqual(model.frames[0].primary.position, [1, 2, -3]);
  assert.deepEqual(model.frames[0].primary.dronePosition, [1.1, 2.1, -2.9]);
  assert.deepEqual(model.frames[0].primary.filteredDronePosition, [1.2, 2.2, -2.8]);
  assert.deepEqual(model.frames[0].primary.droneOrientation, [0.4, 0.5, 0.6]);
  assert.deepEqual(model.frames[0].primary.markerPosition, [-1, -2, 3]);
  assert.equal(model.hasFiltered, true);
  assert.equal(model.frames[0].status, 'success');
  assert.equal(model.frames[0].counts.accepted, 4);
});

test('selects and exposes the configured high-rate pose technique', () => {
  const base = {
    camera_pose: true, source: 'blob_grid', accepted: true,
    marker_position_camera_m: [0, 0, 0.4],
    marker_orientation_camera_rpy_rad: [Math.PI, 0, 0],
    camera_orientation_world_flu_rpy_rad: [0, 0, 0],
    drone_orientation_world_flu_rpy_rad: [0, 0, 0],
    reprojection_rms_px: 0.25,
  };
  const model = createLogModel({
    args: {}, config: { blob_grid_localization_enabled: true },
    frames: [{
      poses: [
        { ...base, pose_technique: 'shared_attitude', camera_position_world_flu_m: [1, 2, 3], drone_position_world_flu_m: [1, 2, 3] },
        { ...base, pose_technique: 'pnp', camera_position_world_flu_m: [4, 5, 6], drone_position_world_flu_m: [4, 5, 6] },
      ],
      blob_grid_localization: { status: 'success', shared_memory_pose_technique: 'pnp', shared_memory_pose_accepted: true },
    }],
  });
  assert.equal(model.frames[0].primary.poseTechnique, 'pnp');
  assert.deepEqual(model.frames[0].primary.position, [4, 5, 6]);
  assert.deepEqual(model.frames[0].primary.markerPosition, [0, 0, 0.4]);
  assert.deepEqual(model.frames[0].primary.markerOrientation, [Math.PI, 0, 0]);
  assert.equal(model.frames[0].reprojectionError, 0.25);
  assert.equal(model.frames[0].poseValid, true);
});

test('keeps short-range tiles distinct from main-grid markers and exposes the active phase', () => {
  const shortMarker = {
    local_i: 0, local_j: 0, id: 16,
    global_x: 0.05, global_y: 0.05, global_z: 0,
  };
  const raw = {
    args: {},
    config: {
      blob_grid_localization_enabled: true,
      marker_grid: {
        rows: 2, cols: 2,
        short_range: {
          window_size: 2, cell_spacing: 0.02, marker_size: 0.006,
          tiles: [{ i: 0, j: 0, signature: [16, 17, 18, 19], markers: [shortMarker] }],
        },
      },
    },
    frames: [{
      frame_id: 9,
      poses: [{
        camera_pose: true, source: 'blob_grid', grid_type: 'short_range',
        tile: { i: 0, j: 0 }, camera_position: [0, 0, 0.2],
      }],
      blob_grid_localization: {
        status: 'success', pose_valid: true, grid_type: 'short_range', tile: { i: 0, j: 0 },
        matched_markers: [{
          ...shortMarker,
          grid_type: 'short_range', tile_i: 0, tile_j: 0,
          map_row: 0, map_col: 0, global_position: [0.05, 0.05, 0],
        }],
      },
    }],
  };
  const model = createLogModel(raw);
  assert.equal(model.frames[0].gridType, 'short_range');
  assert.deepEqual(model.frames[0].tile, { i: 0, j: 0 });
  assert.equal(model.frames[0].primary.gridType, 'short_range');
  assert.equal(model.worldMarkers.length, 1);
  assert.equal(model.worldMarkers[0].kind, 'short-range');
  assert.equal(model.worldMarkers[0].key, 'grid:short_range:0:0:0:0:16');
  assert.notEqual(
    gridMarkerKey({ id: 16, map_row: 0, map_col: 0, grid_type: 'main' }),
    gridMarkerKey({ id: 16, local_i: 0, local_j: 0, grid_type: 'short_range', tile_i: 0, tile_j: 0 }),
  );
});

test('recognizes ArUco marker and camera pose variants', () => {
  assert.equal(classifyPose({ camera_pose: true, camera_position: [0, 0, 1], camera_orientation: [0, 0, 0] }).source, 'aruco');
  const marker = classifyPose({ marker_pose: true, marker_id: 5, marker_position: [1, 2, 3], marker_orientation: [0, 0, 1] });
  assert.equal(marker.kind, 'marker-world');
  assert.equal(marker.markerId, 5);
});

test('keeps legacy coordinate frames explicit', () => {
  const pose = classifyPose({
    marker_id: 2,
    camera_position: [1, 0, 0], camera_orientation: [0, 0, 0],
    marker_position: [-1, 0, 0], marker_orientation: [0, 0, 0],
    marker_position_filtered: [-0.9, 0, 0],
  });
  assert.equal(pose.kind, 'legacy');
  assert.equal(pose.frameLabel, 'camera frame');
  assert.deepEqual(pose.cameraPosition, [1, 0, 0]);
  assert.deepEqual(pose.filteredPosition, [-0.9, 0, 0]);
});

test('supports historical milliseconds and yaw-pitch-roll ordering', () => {
  const model = createLogModel({
    args: {}, config: {},
    frames: [
      { frame_id: 0, time: 1700000000000, tvec: [1, 2, 3], yaw_pitch_roll: [0.3, 0.2, 0.1] },
      { frame_id: 1, time: 1700000000010, tvec: [2, 3, 4], yaw_pitch_roll: [0.4, 0.2, 0.2] },
    ],
  });
  assert.equal(timeToSeconds(1700000000000), 1700000000);
  assert.equal(model.frames[1].t, 0.009999990463256836);
  assert.deepEqual(model.frames[0].primary.orientation, [0.1, 0.2, 0.3]);
  assert.ok(model.fps > 99 && model.fps < 101);
  assert.equal(formatRawTime(1700000000010), '1700000000010');
});

test('supports producer-shaped historical ArUco camera records', () => {
  const model = createLogModel({
    args: {}, config: {},
    frames: [{
      frame_id: 8,
      time: 1700000000100,
      poses: [{
        camera_pose: true,
        tvec: [1, 2, 3],
        tvec_filtered: [1.1, 2.1, 3.1],
        yaw_pitch_roll: [0.3, 0.2, 0.1],
      }],
    }],
  }, 'old-aruco.json');
  assert.equal(model.mode, 'ArUco');
  assert.deepEqual(model.frames[0].primary.position, [1, 2, 3]);
  assert.deepEqual(model.frames[0].primary.filteredPosition, [1.1, 2.1, 3.1]);
  assert.deepEqual(model.frames[0].primary.orientation, [0.1, 0.2, 0.3]);
  assert.equal(model.worldMarkers.length, 0);
});

test('converts nested historical ArUco marker YPR into RPY', () => {
  const model = createLogModel({
    args: { aruco_mode: true }, config: {},
    frames: [{ poses: [{
      camera_pose: true,
      tvec: [1, 2, 3],
      yaw_pitch_roll: [0.3, 0.2, 0.1],
      marker_poses: [{ marker_id: 4, marker_position: [4, 5, 6], marker_orientation: [0.6, 0.5, 0.4] }],
    }] }],
  });
  assert.deepEqual(model.worldMarkers[0].orientation, [0.4, 0.5, 0.6]);
});

test('uses explicit filtered camera positions from intermediate legacy logs', () => {
  const pose = classifyPose({
    marker_id: 2,
    camera_position: [1, 2, 3], camera_position_filtered: [1.1, 2.1, 3.1], camera_orientation: [0.1, 0.2, 0.3],
    marker_position: [-1, -2, -3], marker_orientation: [-0.1, -0.2, -0.3],
  });
  assert.equal(pose.entity, 'camera');
  assert.equal(pose.frameLabel, 'marker frame');
  assert.deepEqual(pose.position, [1, 2, 3]);
  assert.deepEqual(pose.filteredPosition, [1.1, 2.1, 3.1]);
  assert.deepEqual(pose.orientation, [0.1, 0.2, 0.3]);
});

test('collects current marker-world records without changing roll-pitch-yaw order', () => {
  const model = createLogModel({
    args: { aruco_mode: true }, config: {},
    frames: [{ poses: [{ marker_pose: true, marker_id: 7, marker_position: [4, 5, 6], marker_orientation: [0.4, 0.5, 0.6] }] }],
  });
  assert.deepEqual(model.worldMarkers[0].position, [4, 5, 6]);
  assert.deepEqual(model.worldMarkers[0].orientation, [0.4, 0.5, 0.6]);
  assert.equal(model.worldMarkers[0].id, 7);
});

test('does not fabricate unavailable diagnostics or reinterpret direct tvec as a camera world pose', () => {
  const model = createLogModel({ args: {}, config: {}, frames: [{ time: 1, tvec: [1, 2, 3], marker_id: 9 }] });
  assert.equal(model.frames[0].primary.kind, 'historical-marker');
  assert.equal(model.frames[0].primary.frameLabel, 'camera frame');
  assert.equal(model.frames[0].counts.blobs, null);
  assert.equal(model.frames[0].counts.decoded, null);
  assert.equal(model.frames[0].counts.matched, null);
  assert.equal(model.frames[0].counts.markersUsed, null);
});

test('preserves metadata when frames are absent and flattens false/null/empty values', () => {
  const model = createLogModel({ args: { enabled: false, missing: null, path: '' }, config: {} });
  assert.equal(model.frames.length, 0);
  assert.match(model.warnings[0], /no frames array/i);
  const fields = flattenObject({ enabled: false, missing: null, empty: [] });
  assert.deepEqual(fields.map((field) => field.type), ['boolean', 'null', 'empty array']);
});

function techniquePoseRecord(technique, extra = {}) {
  return {
    camera_pose: true, source: 'blob_grid', pose_technique: technique, valid: true, accepted: true,
    camera_position_world_flu_m: [0.1, 0.2, 0.9], camera_orientation_world_flu_rpy_rad: [0, 0, 0],
    drone_position_world_flu_m: [0.1, 0.2, 0.95], drone_orientation_world_flu_rpy_rad: [0, 0, 0],
    reprojection_rms_px: 0.3, ...extra,
  };
}

const matchedMarker = (id, extra = {}) => ({ id, image_x: 10 * id, image_y: 20, map_row: id, map_col: 0, global_position: [-0.1 * id, 0, 0], ...extra });

test('reads per-technique marker subsets and pose-correction fields from current localizer logs', () => {
  const model = createLogModel({
    args: {},
    config: {
      pose_correction: { applied: true, file: '~/.config/fls-localizer/pose_correction.json', snapshot: { schema_version: 1 } },
      marker_grid: { shared_attitude_max_points: 4, pnp_max_points: 'all', shared_memory_pose_technique: 'pnp' },
    },
    frames: [{
      time: 1, frame_id: 3,
      poses: [
        techniquePoseRecord('shared_attitude', {
          markers_used: 1, used_marker_ids: [1], solver: 'shared_attitude_linear',
          pose_correction_applied: true, grid_drone_position_m: [0.1, 0.2, 0.9],
          grid_drone_orientation_quaternion_xyzw: [0, 0, 0, 1], drone_orientation_world_flu_quaternion_xyzw: [0, 0, 0, 1],
        }),
        techniquePoseRecord('pnp', {
          markers_used: 2, used_marker_ids: [1, 2], solver: 'sqpnp',
          pose_correction_applied: true, grid_drone_position_m: [0.11, 0.21, 0.91],
        }),
      ],
      blob_grid_localization: {
        status: 'tracking', pose_valid: true, shared_memory_pose_technique: 'pnp', shared_memory_pose_accepted: true,
        accepted_marker_count: 3, shared_attitude_marker_count: 1, pnp_marker_count: 2,
        matched_markers: [
          matchedMarker(1, { used_by_shared_attitude: true, used_by_pnp: true }),
          matchedMarker(2, { used_by_shared_attitude: false, used_by_pnp: true }),
          matchedMarker(3, { used_by_shared_attitude: false, used_by_pnp: false }),
        ],
      },
    }],
  });
  assert.equal(model.localizer.markerSelection, 'per-technique');
  assert.deepEqual(model.localizer.pointLimits, { shared_attitude: 4, pnp: 'all' });
  assert.equal(model.localizer.poseCorrection.applied, true);
  assert.equal(model.correctedFrameCount, 1);
  const frame = model.frames[0];
  assert.equal(frame.correctionApplied, true);
  assert.equal(frame.counts.sharedAttitudeMarkers, 1);
  assert.equal(frame.counts.pnpMarkers, 2);
  assert.equal(frame.counts.matched, 3);
  assert.deepEqual(frame.markerUsage, [
    { shared_attitude: true, pnp: true },
    { shared_attitude: false, pnp: true },
    { shared_attitude: false, pnp: false },
  ]);
  assert.equal(frame.primary.poseTechnique, 'pnp');
  assert.equal(frame.primary.correctionApplied, true);
  assert.deepEqual(frame.primary.gridDronePosition, [0.11, 0.21, 0.91]);
  assert.equal(frame.primary.solver, 'sqpnp');
  assert.deepEqual(frame.poses[0].droneQuaternion, [0, 0, 0, 1]);
  assert.deepEqual(model.worldMarkers.length, 3);
  assert.deepEqual(model.warnings, []);
});

test('keeps older shared-subset logs readable and derives per-technique use from pose marker ids', () => {
  const model = createLogModel({
    args: {},
    config: { marker_grid: { maximum_pose_points: 6 } },
    frames: [{
      time: 1,
      poses: [
        techniquePoseRecord('shared_attitude', { markers_used: 2, used_marker_ids: [1, 2] }),
        techniquePoseRecord('pnp', { markers_used: 2, used_marker_ids: [1, 2] }),
      ],
      blob_grid_localization: {
        status: 'tracking', pose_valid: true, shared_memory_pose_technique: 'shared_attitude',
        accepted_marker_count: 2, matched_markers: [matchedMarker(1), matchedMarker(2)],
      },
    }, {
      time: 2,
      poses: [],
      blob_grid_localization: { status: 'lost', pose_valid: false, matched_markers: [matchedMarker(4)] },
    }],
  });
  assert.equal(model.localizer.markerSelection, 'shared');
  assert.deepEqual(model.localizer.pointLimits, { shared_attitude: 6, pnp: 6 });
  assert.equal(model.localizer.poseCorrection.supported, false);
  assert.equal(model.correctedFrameCount, 0);
  const [tracked, lost] = model.frames;
  assert.equal(tracked.correctionApplied, false);
  assert.equal(tracked.primary.correctionApplied, null);
  assert.equal(tracked.primary.gridDronePosition, null);
  assert.equal(tracked.counts.sharedAttitudeMarkers, 2);
  assert.equal(tracked.counts.pnpMarkers, 2);
  assert.equal(tracked.counts.markersUsed, 2);
  assert.deepEqual(tracked.markerUsage, [{ shared_attitude: true, pnp: true }, { shared_attitude: true, pnp: true }]);
  const repeated = createLogModel({
    args: {}, config: {},
    frames: [{
      poses: [techniquePoseRecord('pnp', { markers_used: 2, used_marker_ids: [0, 0] })],
      blob_grid_localization: { status: 'tracking', pose_valid: true, matched_markers: [matchedMarker(0), matchedMarker(0), matchedMarker(0)] },
    }],
  });
  assert.deepEqual(repeated.frames[0].markerUsage.map((item) => item.pnp), [true, true, false]);
  assert.equal(repeated.frames[0].counts.pnpMarkers, 2);
  // No pose records means use is unknown, not "unused".
  assert.deepEqual(lost.markerUsage, [{ shared_attitude: null, pnp: null }]);
  assert.equal(lost.counts.pnpMarkers, null);
});

test('flags a config that claims a correction when no pose was corrected', () => {
  const model = createLogModel({
    args: {},
    config: { pose_correction: { applied: true, file: 'x.json', snapshot: null }, marker_grid: { pnp_max_points: 12, shared_attitude_max_points: 4 } },
    frames: [{ poses: [techniquePoseRecord('pnp', { pose_correction_applied: false })], blob_grid_localization: { status: 'tracking', pose_valid: true, matched_markers: [] } }],
  });
  assert.deepEqual(model.localizer.pointLimits, { shared_attitude: 4, pnp: 12 });
  assert.equal(model.frames[0].correctionApplied, false);
  assert.match(model.warnings.join(' '), /pose correction/);
});
