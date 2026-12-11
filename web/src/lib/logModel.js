const isObject = (value) => value !== null && typeof value === 'object' && !Array.isArray(value);

export const isFiniteNumber = (value) => typeof value === 'number' && Number.isFinite(value);

export function asVector(value, length = 3) {
  return Array.isArray(value) && value.length >= length && value.slice(0, length).every(isFiniteNumber)
    ? value.slice(0, length)
    : null;
}

export function timeToSeconds(value) {
  if (!isFiniteNumber(value)) return null;
  return Math.abs(value) > 1e11 ? value / 1000 : value;
}

function median(values) {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2;
}

function orientationFrom(record, kind) {
  // Historical writers sometimes duplicated the same YPR vector into the
  // newer-looking orientation key, so the explicit legacy key must win.
  const historical = asVector(record.yaw_pitch_roll);
  if (historical) return [historical[2], historical[1], historical[0]];
  const direct = kind === 'legacy'
    ? (asVector(record.marker_orientation) || asVector(record.camera_orientation))
    : asVector(record.camera_orientation);
  if (direct) return direct;
  return null;
}

export function classifyPose(record) {
  if (!isObject(record)) return null;

  if (record.marker_pose === true) {
    const markerPosition = asVector(record.marker_position);
    return {
      kind: 'marker-world',
      label: `Marker ${record.marker_id ?? '?'}`,
      frameLabel: 'world frame',
      position: markerPosition,
      filteredPosition: null,
      orientation: asVector(record.marker_orientation),
      markerPosition,
      markerId: record.marker_id,
      source: 'aruco-marker',
      raw: record,
    };
  }

  if (record.camera_pose === true) {
    return {
      kind: 'camera-world',
      label: record.pose_technique ? `Camera · ${record.pose_technique}` : 'Camera',
      frameLabel: 'world frame',
      position: asVector(record.camera_position_world_flu_m) || asVector(record.camera_position) || asVector(record.tvec),
      filteredPosition: asVector(record.camera_position_filtered) || asVector(record.tvec_filtered),
      orientation: asVector(record.camera_orientation_world_flu_rpy_rad) || orientationFrom(record, 'camera-world'),
      dronePosition: asVector(record.drone_position_world_flu_m) || asVector(record.drone_position),
      filteredDronePosition: asVector(record.drone_position_filtered),
      droneOrientation: asVector(record.drone_orientation_world_flu_rpy_rad) || asVector(record.drone_orientation),
      markerPosition: asVector(record.marker_position_camera_m) || asVector(record.marker_position),
      markerOrientation: asVector(record.marker_orientation_camera_rpy_rad),
      markerId: null,
      poseTechnique: record.pose_technique || null,
      droneQuaternion: asVector(record.drone_orientation_world_flu_quaternion_xyzw, 4),
      // Pose-correction logs keep the pre-correction (grid-frame) drone pose
      // beside the published one. Older logs have neither field: null, not false.
      correctionApplied: typeof record.pose_correction_applied === 'boolean' ? record.pose_correction_applied : null,
      gridDronePosition: asVector(record.grid_drone_position_m),
      gridDroneQuaternion: asVector(record.grid_drone_orientation_quaternion_xyzw, 4),
      markersUsed: isFiniteNumber(record.markers_used) ? record.markers_used : null,
      usedMarkerIds: Array.isArray(record.used_marker_ids) ? record.used_marker_ids : null,
      solver: typeof record.solver === 'string' ? record.solver : null,
      source: record.source === 'blob_grid' ? 'blob-grid' : ('tvec' in record ? 'historical-aruco' : 'aruco'),
      gridType: record.grid_type || null,
      tile: isObject(record.tile) ? record.tile : null,
      raw: record,
    };
  }

  if ('marker_position' in record || ('camera_position' in record && 'marker_id' in record)) {
    const historicalShape = 'tvec' in record || 'yaw_pitch_roll' in record;
    const primaryIsCamera = (historicalShape || asVector(record.camera_position_filtered))
      && !asVector(record.marker_position_filtered);
    const position = primaryIsCamera
      ? (asVector(record.camera_position) || asVector(record.tvec))
      : (asVector(record.marker_position) || asVector(record.tvec));
    const filteredPosition = primaryIsCamera
      ? (asVector(record.camera_position_filtered) || asVector(record.tvec_filtered))
      : asVector(record.marker_position_filtered);
    const orientation = primaryIsCamera
      ? orientationFrom(record, 'camera-world')
      : (asVector(record.marker_orientation) || orientationFrom(record, 'legacy'));
    return {
      kind: 'legacy',
      entity: primaryIsCamera ? 'camera' : 'marker',
      label: `${primaryIsCamera ? 'Camera · marker' : 'Marker'} ${record.marker_id ?? '?'}`,
      frameLabel: primaryIsCamera ? 'marker frame' : 'camera frame',
      position,
      filteredPosition,
      orientation,
      cameraPosition: asVector(record.camera_position),
      cameraOrientation: asVector(record.camera_orientation),
      markerPosition: asVector(record.marker_position),
      markerOrientation: asVector(record.marker_orientation),
      markerId: record.marker_id,
      source: 'legacy-blob',
      raw: record,
    };
  }

  if ('tvec' in record) {
    const markerPosition = asVector(record.tvec);
    return {
      kind: 'historical-marker',
      entity: 'marker',
      label: 'Marker',
      frameLabel: 'camera frame',
      position: markerPosition,
      filteredPosition: asVector(record.tvec_filtered),
      orientation: orientationFrom(record, 'historical'),
      markerPosition,
      markerId: record.marker_id,
      source: 'historical',
      raw: record,
    };
  }

  return {
    kind: 'unknown',
    label: 'Unknown pose',
    frameLabel: 'unknown frame',
    position: null,
    filteredPosition: null,
    orientation: null,
    markerId: record.marker_id,
    source: 'unknown',
    raw: record,
  };
}

export function gridMarkerKey(marker, grid = null) {
  const gridType = marker?.grid_type || grid?.grid_type || 'main';
  const tileI = marker?.tile_i ?? grid?.tile?.i ?? '-';
  const tileJ = marker?.tile_j ?? grid?.tile?.j ?? '-';
  const row = marker?.local_i ?? marker?.map_row ?? '?';
  const col = marker?.local_j ?? marker?.map_col ?? '?';
  return `grid:${gridType}:${tileI}:${tileJ}:${row}:${col}:${marker?.id ?? '?'}`;
}

function inferMode(raw, frames) {
  if (raw?.config?.aruco_mode === true || raw?.args?.aruco_mode === true) return 'ArUco';
  if (raw?.config?.blob_grid_localization_enabled === true || frames.some((frame) => isObject(frame?.blob_grid_localization))) return 'Blob grid';
  if (frames.some((frame) => Array.isArray(frame?.poses) && frame.poses.some((pose) => pose?.camera_pose === true && pose?.source !== 'blob_grid'))) return 'ArUco';
  if (frames.some((frame) => 'tvec' in (frame || {}) || frame?.yaw_pitch_roll
    || (Array.isArray(frame?.poses) && frame.poses.some((pose) => 'tvec' in (pose || {}) || pose?.yaw_pitch_roll)))) return 'Historical';
  if (frames.some((frame) => Object.prototype.hasOwnProperty.call(frame || {}, 'blobs')
    || (Array.isArray(frame?.poses) && frame.poses.some((pose) => 'marker_position' in (pose || {}))))) return 'Legacy blob';
  return 'Unknown';
}

function frameStatus(frame, primary) {
  const grid = isObject(frame.blob_grid_localization) ? frame.blob_grid_localization : null;
  if (grid?.status) return String(grid.status);
  if (primary?.position) return 'pose';
  if (Array.isArray(frame.poses) && frame.poses.length) return 'unrecognized_pose';
  return 'no_pose';
}

function collectWorldMarkers(rawFrames, rawConfig) {
  const markers = new Map();
  const shortRange = rawConfig?.marker_grid?.short_range;
  for (const tile of Array.isArray(shortRange?.tiles) ? shortRange.tiles : []) {
    for (const marker of Array.isArray(tile?.markers) ? tile.markers : []) {
      const position = asVector([marker?.global_x, marker?.global_y, marker?.global_z]);
      if (!position) continue;
      const normalized = {
        ...marker,
        grid_type: 'short_range',
        tile_i: tile.i,
        tile_j: tile.j,
        map_row: marker.local_i,
        map_col: marker.local_j,
      };
      const key = gridMarkerKey(normalized);
      markers.set(key, {
        key,
        kind: 'short-range',
        gridType: 'short_range',
        id: marker.id,
        row: marker.local_i,
        col: marker.local_j,
        tileI: tile.i,
        tileJ: tile.j,
        position,
        orientation: null,
      });
    }
  }
  for (const frame of rawFrames) {
    const grid = isObject(frame?.blob_grid_localization) ? frame.blob_grid_localization : null;
    for (const marker of Array.isArray(grid?.matched_markers) ? grid.matched_markers : []) {
      const position = asVector(marker?.global_position);
      if (!position) continue;
      const gridType = marker.grid_type || grid?.grid_type || 'main';
      const key = gridMarkerKey(marker, grid);
      markers.set(key, {
        key,
        kind: gridType === 'short_range' ? 'short-range' : 'grid',
        gridType,
        id: marker.id,
        row: marker.local_i ?? marker.map_row,
        col: marker.local_j ?? marker.map_col,
        tileI: marker.tile_i ?? grid?.tile?.i ?? null,
        tileJ: marker.tile_j ?? grid?.tile?.j ?? null,
        position,
        orientation: null,
      });
    }
    for (const pose of Array.isArray(frame?.poses) ? frame.poses : []) {
      if (pose?.marker_pose !== true) continue;
      const position = asVector(pose.marker_position);
      if (!position) continue;
      const key = `aruco:${pose.marker_id ?? '?'}`;
      markers.set(key, {
        key,
        kind: 'aruco',
        id: pose.marker_id,
        row: null,
        col: null,
        position,
        orientation: asVector(pose.marker_orientation),
      });
    }
    for (const pose of Array.isArray(frame?.poses) ? frame.poses : []) {
      for (const marker of Array.isArray(pose?.marker_poses) ? pose.marker_poses : []) {
        const position = asVector(marker?.marker_position);
        if (!position) continue;
        const directOrientation = asVector(marker.marker_orientation);
        // The short-lived nested ArUco schema stored marker_orientation as YPR;
        // its parent yaw_pitch_roll key identifies that historical contract.
        const orientation = directOrientation && asVector(pose.yaw_pitch_roll)
          ? [directOrientation[2], directOrientation[1], directOrientation[0]]
          : directOrientation;
        const key = `aruco:${marker.marker_id ?? '?'}`;
        markers.set(key, { key, kind: 'aruco', id: marker.marker_id, row: null, col: null, position, orientation });
      }
    }
  }
  return [...markers.values()];
}

function collectMarkerIds(rawFrames) {
  const ids = new Set();
  const add = (value) => {
    if (Number.isInteger(value) && value >= 0) ids.add(value);
  };
  for (const frame of rawFrames) {
    for (const blob of Array.isArray(frame?.blobs) ? frame.blobs : []) add(blob?.id);
    for (const pose of Array.isArray(frame?.poses) ? frame.poses : []) {
      add(pose?.marker_id);
      for (const id of Array.isArray(pose?.detected_ids) ? pose.detected_ids : []) add(id);
      for (const id of Array.isArray(pose?.used_marker_ids) ? pose.used_marker_ids : []) add(id);
    }
    const grid = frame?.blob_grid_localization;
    for (const track of Array.isArray(grid?.decoded_tracks) ? grid.decoded_tracks : []) add(track?.id);
  }
  return [...ids].sort((a, b) => a - b);
}

export const POSE_TECHNIQUES = ['shared_attitude', 'pnp'];
const USE_FLAGS = { shared_attitude: 'used_by_shared_attitude', pnp: 'used_by_pnp' };

function readPointLimit(value) {
  if (value === 'all') return 'all';
  return Number.isInteger(value) ? value : null;
}

// Localizer logs exist in two shapes:
//  - per-technique: shared attitude and PnP pick their own marker subsets
//    (matched_markers carry used_by_* flags, config has *_max_points), and a
//    pose_correction block says whether published poses were corrected.
//  - shared: one subset (config maximum_pose_points) for both techniques,
//    published poses uncorrected.
export function describeLocalizer(rawConfig, rawFrames = []) {
  const markerGrid = isObject(rawConfig?.marker_grid) ? rawConfig.marker_grid : {};
  const flagged = rawFrames.some((frame) => (frame?.blob_grid_localization?.matched_markers || [])
    .some((marker) => isObject(marker) && (USE_FLAGS.pnp in marker || USE_FLAGS.shared_attitude in marker)));
  const perTechnique = flagged
    || 'pnp_max_points' in markerGrid || 'shared_attitude_max_points' in markerGrid
    || rawFrames.some((frame) => isFiniteNumber(frame?.blob_grid_localization?.pnp_marker_count));
  const correction = isObject(rawConfig?.pose_correction) ? rawConfig.pose_correction : null;
  return {
    markerSelection: perTechnique ? 'per-technique' : 'shared',
    pointLimits: perTechnique
      ? { shared_attitude: readPointLimit(markerGrid.shared_attitude_max_points), pnp: readPointLimit(markerGrid.pnp_max_points) }
      : { shared_attitude: readPointLimit(markerGrid.maximum_pose_points), pnp: readPointLimit(markerGrid.maximum_pose_points) },
    legacyMaximumPosePoints: readPointLimit(markerGrid.maximum_pose_points),
    poseCorrection: correction
      ? { supported: true, applied: correction.applied === true, file: correction.file ?? null, snapshot: isObject(correction.snapshot) ? correction.snapshot : null }
      : { supported: false, applied: false, file: null, snapshot: null },
  };
}

// Per matched marker: which pose techniques used it. Per-technique logs carry
// explicit flags; shared logs fall back to each pose's used_marker_ids, and
// to null (unknown) when even those are missing.
function markerUsage(grid, poses) {
  const markers = Array.isArray(grid?.matched_markers) ? grid.matched_markers : [];
  // Marker IDs repeat across the grid, so used_marker_ids is a multiset: each
  // logged ID claims one matched marker with that ID, in log order.
  const remaining = {};
  for (const technique of POSE_TECHNIQUES) {
    const pose = poses.find((item) => item.kind === 'camera-world' && item.poseTechnique === technique && item.usedMarkerIds);
    if (!pose) { remaining[technique] = null; continue; }
    const counts = new Map();
    for (const id of pose.usedMarkerIds) counts.set(id, (counts.get(id) || 0) + 1);
    remaining[technique] = counts;
  }
  return markers.map((marker) => {
    const usage = {};
    for (const technique of POSE_TECHNIQUES) {
      const flag = marker?.[USE_FLAGS[technique]];
      if (typeof flag === 'boolean') { usage[technique] = flag; continue; }
      const counts = remaining[technique];
      if (!counts) { usage[technique] = null; continue; }
      const left = counts.get(marker?.id) || 0;
      usage[technique] = left > 0;
      if (left > 0) counts.set(marker.id, left - 1);
    }
    return usage;
  });
}

function techniqueMarkerCount(grid, poses, usage, technique) {
  const logged = grid?.[`${technique}_marker_count`];
  if (isFiniteNumber(logged)) return logged;
  const pose = poses.find((item) => item.kind === 'camera-world' && item.poseTechnique === technique);
  if (isFiniteNumber(pose?.markersUsed)) return pose.markersUsed;
  if (usage.length && usage.every((item) => item[technique] !== null)) return usage.filter((item) => item[technique]).length;
  return null;
}

export function createLogModel(raw, fileName = 'log.json') {
  if (!isObject(raw)) throw new Error('The log root must be a JSON object.');

  const warnings = [];
  const rawFrames = Array.isArray(raw.frames) ? raw.frames : [];
  if (!Array.isArray(raw.frames)) warnings.push('This log has no frames array. Run metadata and raw JSON are still available.');
  if (!isObject(raw.args)) warnings.push('Run arguments are missing or are not an object.');
  if (!isObject(raw.config)) warnings.push('Run configuration is missing or is not an object.');

  const firstFiniteTime = rawFrames.map((frame) => timeToSeconds(frame?.time)).find((value) => value !== null) ?? 0;
  let invalidFrameCount = 0;
  const frames = rawFrames.map((frame, index) => {
    const safeFrame = isObject(frame) ? frame : {};
    if (!isObject(frame)) invalidFrameCount += 1;
    const poseRecords = Array.isArray(safeFrame.poses)
      ? safeFrame.poses
      : ('tvec' in safeFrame ? [safeFrame] : []);
    const poses = poseRecords.map(classifyPose).filter(Boolean);
    const grid = isObject(safeFrame.blob_grid_localization) ? safeFrame.blob_grid_localization : null;
    const publishedTechnique = grid?.shared_memory_pose_technique || null;
    const primary = poses.find((pose) => pose.kind === 'camera-world'
      && pose.poseTechnique === publishedTechnique)
      || poses.find((pose) => pose.kind === 'camera-world' && pose.raw.accepted !== false)
      || poses.find((pose) => pose.kind === 'camera-world')
      || poses.find((pose) => pose.kind === 'legacy' || pose.kind === 'historical-marker')
      || poses.find((pose) => pose.position)
      || null;
    const seconds = timeToSeconds(safeFrame.time);
    const reprojectionError = isFiniteNumber(primary?.raw?.reprojection_rms_px)
      ? primary.raw.reprojection_rms_px
      : (isFiniteNumber(primary?.raw?.reprojection_error)
        ? primary.raw.reprojection_error
        : (isFiniteNumber(grid?.reprojection_rms_px)
          ? grid.reprojection_rms_px
          : (isFiniteNumber(grid?.reprojection_error) ? grid.reprojection_error : null)));
    const status = frameStatus(safeFrame, primary);
    const usage = markerUsage(grid, poses);
    return {
      index,
      raw: frame,
      safeRaw: safeFrame,
      frameId: Number.isInteger(safeFrame.frame_id) ? safeFrame.frame_id : index,
      rawTime: safeFrame.time,
      seconds,
      t: seconds === null ? null : seconds - firstFiniteTime,
      poseRecords,
      poses,
      primary,
      blobs: Array.isArray(safeFrame.blobs) ? safeFrame.blobs : [],
      grid,
      gridType: grid?.grid_type || primary?.gridType || null,
      tile: isObject(grid?.tile) ? grid.tile : (primary?.tile || null),
      status,
      poseValid: grid
        ? (grid.shared_memory_pose_accepted ?? grid.pose_valid) === true
        : Boolean(primary?.position),
      reprojectionError,
      markerUsage: usage,
      correctionApplied: poses.some((pose) => pose.correctionApplied === true),
      counts: {
        poses: poseRecords.length,
        blobs: Array.isArray(safeFrame.blobs) ? safeFrame.blobs.length : null,
        tracked: isFiniteNumber(grid?.tracked_decoded_marker_count) ? grid.tracked_decoded_marker_count : null,
        decoded: isFiniteNumber(grid?.decoded_marker_count) ? grid.decoded_marker_count : null,
        accepted: isFiniteNumber(grid?.accepted_marker_count) ? grid.accepted_marker_count : null,
        required: isFiniteNumber(grid?.required_marker_count) ? grid.required_marker_count : null,
        candidates: isFiniteNumber(grid?.candidate_count) ? grid.candidate_count : null,
        matched: Array.isArray(grid?.matched_markers) ? grid.matched_markers.length : null,
        markersUsed: isFiniteNumber(primary?.raw?.markers_used) ? primary.raw.markers_used : null,
        sharedAttitudeMarkers: techniqueMarkerCount(grid, poses, usage, 'shared_attitude'),
        pnpMarkers: techniqueMarkerCount(grid, poses, usage, 'pnp'),
      },
    };
  });

  const localizer = describeLocalizer(raw.config, rawFrames);
  const correctedFrames = frames.filter((frame) => frame.correctionApplied).length;
  if (localizer.poseCorrection.applied && !correctedFrames && frames.some((frame) => frame.poses.some((pose) => pose.kind === 'camera-world'))) {
    warnings.push('Config reports a pose correction, but no pose record is marked corrected.');
  }

  if (invalidFrameCount) warnings.push(`${invalidFrameCount} frame record${invalidFrameCount === 1 ? ' is' : 's are'} malformed; valid fields were kept.`);

  const ids = frames.map((frame) => frame.frameId);
  const duplicateIds = ids.filter((id, index) => ids.indexOf(id) !== index);
  if (duplicateIds.length) warnings.push(`${new Set(duplicateIds).size} duplicate frame ID${new Set(duplicateIds).size === 1 ? '' : 's'} detected.`);

  const finiteTimes = frames.map((frame) => frame.seconds).filter((value) => value !== null);
  const deltas = finiteTimes.slice(1).map((value, index) => value - finiteTimes[index]).filter((value) => value > 0);
  const nonMonotonic = finiteTimes.slice(1).some((value, index) => value < finiteTimes[index]);
  if (nonMonotonic) warnings.push('Timestamps are not monotonic; plots preserve the original frame order.');

  const medianDelta = median(deltas);
  const relativeTimes = frames.map((frame) => frame.t).filter(isFiniteNumber);
  const timeMin = relativeTimes.length ? Math.min(...relativeTimes) : 0;
  const timeMax = relativeTimes.length ? Math.max(...relativeTimes) : 0;
  const duration = Math.max(0, timeMax - timeMin);
  const validPoseCount = frames.filter((frame) => frame.poseValid).length;
  const positionFrames = frames.filter((frame) => frame.primary?.position);
  const hasFiltered = frames.some((frame) => frame.primary?.filteredPosition || frame.primary?.filteredDronePosition);
  const worldCameraPath = frames
    .filter((frame) => frame.primary?.kind === 'camera-world' && frame.primary.position)
    .map((frame) => ({ frameIndex: frame.index, position: frame.primary.position, filteredPosition: frame.primary.filteredPosition }));
  const poseMarkerIds = [...new Set(frames.flatMap((frame) => frame.poses
    .filter((pose) => (pose.kind === 'legacy' || pose.kind === 'historical-marker') && Number.isInteger(pose.markerId))
    .map((pose) => pose.markerId)))].sort((a, b) => a - b);

  return {
    raw,
    fileName,
    args: isObject(raw.args) ? raw.args : {},
    config: isObject(raw.config) ? raw.config : {},
    frames,
    mode: inferMode(raw, rawFrames),
    warnings,
    duration,
    timeMin,
    timeMax,
    fps: medianDelta ? 1 / medianDelta : 0,
    validPoseCount,
    poseRate: frames.length ? validPoseCount / frames.length : 0,
    markerIds: collectMarkerIds(rawFrames),
    worldMarkers: collectWorldMarkers(rawFrames, raw.config),
    worldCameraPath,
    poseMarkerIds,
    hasFiltered,
    hasPoseData: positionFrames.length > 0,
    localizer,
    correctedFrameCount: correctedFrames,
    timestampBasis: finiteTimes.some((value) => value > 1e9) ? 'epoch' : 'relative',
  };
}

export function parseLogText(text, fileName = 'log.json') {
  let raw;
  try {
    raw = JSON.parse(text);
  } catch (error) {
    throw new Error(`Could not parse JSON: ${error.message}`);
  }
  return createLogModel(raw, fileName);
}

export function flattenObject(value, prefix = '', output = []) {
  if (Array.isArray(value)) {
    if (!value.length) output.push({ path: prefix || '(root)', value: [], type: 'empty array' });
    value.forEach((item, index) => flattenObject(item, `${prefix}[${index}]`, output));
    return output;
  }
  if (isObject(value)) {
    const entries = Object.entries(value);
    if (!entries.length) output.push({ path: prefix || '(root)', value: {}, type: 'empty object' });
    entries.forEach(([key, item]) => flattenObject(item, prefix ? `${prefix}.${key}` : key, output));
    return output;
  }
  output.push({ path: prefix || '(root)', value, type: value === null ? 'null' : typeof value });
  return output;
}

export function formatNumber(value, digits = 4) {
  if (!isFiniteNumber(value)) return '—';
  if (value === 0) return '0';
  if (Math.abs(value) >= 100000 || Math.abs(value) < 0.0001) return value.toExponential(Math.max(1, Math.min(12, digits)));
  return value.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: 0 });
}

export function formatRawTime(value) {
  if (!isFiniteNumber(value)) return value === null ? 'null' : '—';
  return String(value);
}

export function valueToText(value) {
  if (value === null) return 'null';
  if (value === undefined) return '—';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') return formatNumber(value, 8);
  if (typeof value === 'string') return value === '' ? '(empty string)' : value;
  return JSON.stringify(value);
}
