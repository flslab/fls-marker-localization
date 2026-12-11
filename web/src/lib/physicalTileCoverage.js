import { validateCamera, processingRoi } from './flightSupport.js';
import { buildMarkerGridFile, normalizeMarkerGridConfig } from './markerGrid.js';

// Selected tiles and any finite dimensions in the input are deliberately ignored.
// A new installation is anchored at world (0,0,0). Input placement and origin
// are not physical tile properties and must not restrict or shift the plan.
export function physicalTileConfig(raw) {
  if (raw?.schema !== 'fls-marker-grid') throw new Error('Expected a fls-marker-grid tile definition.');
  for (const value of [raw.hypergrid?.marker_spacing, raw.hypergrid?.marker_diameter,
    raw.mygrid?.marker_spacing, raw.mygrid?.marker_diameter, raw.encoding?.bit_duration_s]) {
    if (!(typeof value === 'number' && Number.isFinite(value) && value > 0)) {
      throw new Error('Tile definition needs positive marker spacings, diameters and bit duration.');
    }
  }
  const config = normalizeMarkerGridConfig({
    origin: [0, 0, 0],
    hypergridSpacing: raw.hypergrid?.marker_spacing,
    hypergridMarkerDiameter: raw.hypergrid?.marker_diameter,
    mygridSpacing: raw.mygrid?.marker_spacing,
    mygridMarkerDiameter: raw.mygrid?.marker_diameter,
    maxIds: raw.encoding?.max_ids ?? 2 ** raw.encoding?.payload_bits,
    blinkFrequencyHz: 1 / raw.encoding?.bit_duration_s,
    sceneFps: raw.blender?.scene_fps,
  });
  if (!raw.hypergrid || !raw.mygrid || !raw.encoding) {
    throw new Error('Tile definition needs HyperGrid, MyGrid and encoding.');
  }
  const pitch = 2 * config.hypergridSpacing;
  if (raw.hypergrid.tile_size !== undefined && Math.abs(raw.hypergrid.tile_size - pitch) > 1e-8) {
    throw new Error('The current native grid format requires tile pitch = twice HyperGrid marker spacing.');
  }
  if (config.hypergridMarkerDiameter >= config.hypergridSpacing || config.mygridSpacing >= pitch) {
    throw new Error('Tile dots must be separated and the MyGrid must fit inside the tile.');
  }
  return config;
}

export function physicalCameraConfig(raw) {
  // Accept either a localizer config or the deployed combined camera profile.
  const config = raw?.camera ? raw : {
    ...raw,
    camera: { width: raw?.image_size?.[0], height: raw?.image_size?.[1] },
  };
  validateCamera(config);
  const K = config.calibration.camera_matrix;
  const R = config.camera_mount.camera_to_drone_rotation;
  if (config.calibration.distortion_coefficients.some(v => v !== 0) || Math.abs(K[0][1]) > 1e-10) {
    throw new Error('Continuous tile coverage currently requires zero distortion and zero skew. Load a matching ideal-camera config.');
  }
  if (Math.abs(R[2][2] + 1) > 1e-8 || Math.abs(R[0][2]) > 1e-8 || Math.abs(R[1][2]) > 1e-8) {
    throw new Error('Tile coverage requires a level downward camera mount.');
  }
  const crop = processingRoi(config);
  // Use the centered rectangle contained in the calibrated ROI. This handles
  // an off-center principal point conservatively without overstating support.
  const halfXFactor = Math.min(K[1][2] - crop.y, crop.y + crop.height - K[1][2]) / K[1][1];
  const halfYFactor = Math.min(K[0][2] - crop.x, crop.x + crop.width - K[0][2]) / K[0][0];
  if (!(halfXFactor > 0 && halfYFactor > 0)) throw new Error('The processing ROI must contain the principal point.');
  return { ...config, coverageOptics: {
    halfXFactor, halfYFactor,
    yawOffset: Math.atan2(-R[1][1], -R[0][1]),
    source: 'calibrated ROI inscribed rectangle',
  } };
}

export function normalizePhysicalGrid(raw, mission, rawCamera, takeoffOverrides = {}) {
  const tileConfig = physicalTileConfig(raw);
  const camera = physicalCameraConfig(rawCamera);
  const pitch = 2 * tileConfig.hypergridSpacing;
  const origin = tileConfig.origin;
  const positions = [];
  for (const drone of mission.drones) {
    let current = [...drone.target];
    positions.push(current);
    for (let iteration = 0; iteration < drone.iterations; iteration++) {
      for (const waypoint of drone.waypoints.slice(1)) {
        current = drone.relative ? current.map((v, k) => v + waypoint.position[k]) : [...waypoint.position];
        positions.push(current);
      }
    }
  }
  for (const xy of Object.values(takeoffOverrides)) positions.push([xy[0], xy[1], origin[2]]);
  const height = Math.max(...positions.map(p => p[2])) + camera.camera_mount.position_drone_flu_m[2] - origin[2];
  const offset = Math.hypot(...camera.camera_mount.position_drone_flu_m.slice(0, 2));
  // All interpolated XY positions stay inside the endpoint bounding box. A tile
  // center that can ever fit is inside a footprint, hence within this radius.
  // Extra whole cells ensure enough nearby distinct launch homes as well.
  const padding = Math.max(0, height) * Math.hypot(camera.coverageOptics.halfXFactor, camera.coverageOptics.halfYFactor)
    + offset + pitch * (Math.ceil(Math.sqrt(mission.drones.length)) + 1);
  const limits = [0, 1].map(k => [
    Math.floor((Math.min(...positions.map(p => p[k])) - padding - origin[k]) / pitch),
    Math.ceil((Math.max(...positions.map(p => p[k])) + padding - origin[k]) / pitch),
  ]);
  const rows = limits[0][1] - limits[0][0] + 1;
  const cols = limits[1][1] - limits[1][0] + 1;
  if (rows * cols > 2500) throw new Error('This mission needs more than 2,500 candidate tiles. Split the mission into smaller plans.');
  const markerSize = tileConfig.hypergridMarkerDiameter;
  const half = tileConfig.hypergridSpacing / 2;
  const cells = [], windows = [], tiles = [];
  for (let i = limits[0][0]; i <= limits[0][1]; i++) for (let j = limits[1][0]; j <= limits[1][1]; j++) {
    const center = [origin[0] + i * pitch, origin[1] + j * pitch, origin[2]];
    const dots = [[-half, half], [half, half], [half, -half], [-half, -half]].map(([x, y], k) => ({
      key: `${i}:${j}:${k}`, row: i, col: j, id: null,
      position: [center[0] + x, center[1] + y, center[2]],
    }));
    cells.push(...dots);
    const extent = half + markerSize / 2;
    windows.push({ index: windows.length, key: `${i}:${j}`, row: i, col: j,
      cells: dots, center, unique: true, signature: null,
      bounds: { minX: center[0] - extent, maxX: center[0] + extent, minY: center[1] - extent, maxY: center[1] + extent } });
    tiles.push({ i, j, center });
  }
  const fx = camera.calibration.camera_matrix[0][0], fy = camera.calibration.camera_matrix[1][1];
  const minArea = camera.detector?.minimum_area ?? 6;
  const maxArea = camera.detector?.maximum_area ?? Infinity;
  if (!(minArea > 0 && maxArea >= minArea)) throw new Error('Check the detector minimum and maximum dot areas.');
  const areaFactor = Math.PI * fx * fy * (markerSize / 2) ** 2;
  return {
    physicalTiles: true, tileConfig, cameraConfig: camera, candidateLimits: limits, pitch,
    rows, cols, windowSize: 2, spacing: tileConfig.hypergridSpacing, markerSize, origin,
    optics: camera.coverageOptics,
    workingRange: { min: Math.sqrt(areaFactor / maxArea), max: Math.sqrt(areaFactor / minArea), source: 'detector dot area' },
    cells, windows, shortRange: { cell_spacing: tileConfig.mygridSpacing, tiles },
    bounds: { minX: origin[0] + limits[0][0] * pitch - pitch / 2,
      maxX: origin[0] + limits[0][1] * pitch + pitch / 2,
      minY: origin[1] + limits[1][0] * pitch - pitch / 2,
      maxY: origin[1] + limits[1][1] * pitch + pitch / 2 },
  };
}

export function exportPhysicalTileGrid(model) {
  if (!model.grid.physicalTiles) throw new Error('Load a physical HyperGrid tile definition before exporting.');
  if (!model.solution.feasible) throw new Error('The route has coverage gaps. A partial plan cannot be exported as an installation.');
  const grid = buildMarkerGridFile(model.grid.tileConfig,
    model.requiredWindows.map(w => ({ i: w.row, j: w.col })));
  grid.flight_coverage = {
    mission: model.name,
    candidate_grid: 'infinite',
    grid_origin_policy: 'new lattice anchored at world (0,0,0), input origin ignored',
    support_rule: 'one complete physical tile visible at the commanded yaw, level flight',
    optimal_for_assigned_homes: model.solution.optimal,
    installed_tile_count: model.requiredWindows.length,
    homes: model.drones.map(d => ({ drone: d.id, tile: d.homeTileKey.split(':').map(Number), body_xy_m: d.takeoff })),
    camera: model.grid.cameraConfig,
  };
  return grid;
}
