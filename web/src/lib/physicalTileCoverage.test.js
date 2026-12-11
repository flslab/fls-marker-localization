import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { buildFlightModel, normalizeFlight, footprintForPose } from './flightModel.js';
import { normalizePhysicalGrid, physicalCameraConfig, physicalTileConfig, exportPhysicalTileGrid } from './physicalTileCoverage.js';
import { canonicalRing, hasRotationalSymmetry } from './markerGrid.js';

const rawGrid = JSON.parse(readFileSync(new URL('../../../high_rate_localizer/config/hypergrid-mygrid-4x4.json', import.meta.url)));
const camera = JSON.parse(readFileSync(new URL('../../../high_rate_localizer/config/localizer.json', import.meta.url)));
const mission = { name: 'physical tiles', drones: {
  a: { target: [-0.8, 0, 1, 0], waypoints: [[-0.8, 0, 1, 0, 0], [0.8, 0, 1, Math.PI, 2]], params: { linear: true } },
} };

test('infinite physical candidates ignore selected tiles, dimensions and infinite flag', () => {
  const normalized = normalizeFlight(mission);
  const full = normalizePhysicalGrid(rawGrid, normalized, camera);
  const empty = normalizePhysicalGrid({ ...rawGrid, grid_origin: [100, 100, 100], rows: 1, cols: 1,
    hypergrid: { ...rawGrid.hypergrid, infinite: false }, mygrid: { ...rawGrid.mygrid, tiles: [] } }, normalized, camera);
  assert.deepEqual(empty.windows, full.windows);
  assert.deepEqual(full.origin, [0, 0, 0]);
  assert.ok(full.windows.some(w => w.row < -1));
  assert.ok(full.windows.some(w => w.row > 2));
  assert.equal(full.windows[0].cells.length, 4);
});

test('calibrated crop, dot area and mount orientation constrain physical coverage', () => {
  const normalized = normalizeFlight(mission);
  const full = normalizePhysicalGrid(rawGrid, normalized, camera);
  const cropped = normalizePhysicalGrid(rawGrid, normalized, { ...camera,
    processing_crop: { enabled: true, x: 220, y: 100, width: 200, height: 200 },
    detector: { ...camera.detector, minimum_area: 24 } });
  assert.ok(cropped.optics.halfYFactor < full.optics.halfYFactor);
  assert.equal(cropped.workingRange.max, full.workingRange.max / 2);
  const turned = normalizePhysicalGrid(rawGrid, normalized, { ...camera, camera_mount: {
    ...camera.camera_mount, camera_to_drone_rotation: [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
  } });
  const span = (g, k) => { const p = footprintForPose([0, 0, 1], 0, g).corners.map(v => v[k]); return Math.max(...p) - Math.min(...p); };
  assert.ok(Math.abs(span(full, 0) - span(turned, 1)) < 1e-10);
  assert.throws(() => physicalCameraConfig({ ...camera, calibration: {
    ...camera.calibration, distortion_coefficients: [0.1, 0, 0, 0, 0],
  } }), /zero distortion/);
  assert.throws(() => physicalTileConfig({ ...rawGrid, hypergrid: { ...rawGrid.hypergrid, tile_size: 0.5 } }), /twice/);
});

test('physical route minimum exports a complete controller/localizer grid and assigned homes', () => {
  const model = buildFlightModel(mission, rawGrid, {}, undefined, camera);
  assert.equal(model.solution.feasible, true);
  assert.equal(model.solution.optimal, true);
  assert.ok(model.requiredWindows.length > 1);
  const output = exportPhysicalTileGrid(model);
  assert.equal(output.schema, 'fls-marker-grid');
  assert.equal(output.mygrid.tiles.length, model.requiredWindows.length);
  assert.equal(output.encoding.bit_duration_s, rawGrid.encoding.bit_duration_s);
  const signatures = new Set();
  for (const tile of output.mygrid.tiles) {
    assert.equal(tile.markers.length, 4);
    assert.equal(hasRotationalSymmetry(tile.signature), false);
    signatures.add(canonicalRing(tile.signature).join(','));
    assert.ok(Math.abs(tile.center[0] - output.grid_origin[0] - tile.i * output.hypergrid.tile_size) < 1e-8);
  }
  assert.equal(signatures.size, output.mygrid.tiles.length);
  assert.ok(output.mygrid.tiles.some(t => `${t.i}:${t.j}` === model.drones[0].homeTileKey));
  assert.equal(model.coverage.supportRate, 1);
  assert.deepEqual(model.cameraOffset, camera.camera_mount.position_drone_flu_m);
  const badModel = { ...model, solution: { ...model.solution, feasible: false } };
  assert.throws(() => exportPhysicalTileGrid(badModel), /partial plan/);
});

test('editing camera offset updates the search envelope and exported calibration', () => {
  const model = buildFlightModel({ drones: { a: { target: [0, 0, 1, 0], waypoints: [] } } }, rawGrid, {}, [1, 0, 0], camera);
  assert.deepEqual(exportPhysicalTileGrid(model).flight_coverage.camera.camera_mount.position_drone_flu_m, [1, 0, 0]);
});

test('joint planner can collect per-drone constraints and validate an explicit installed set', () => {
  const model = buildFlightModel(mission, rawGrid, {}, undefined, camera, {collect:true});
  assert.ok(model.detailedRequirements.length > 0);
  assert.ok(model.detailedRequirements.every(r=>r.droneId==='a' && typeof r.phase==='string' && r.indexes.length));
  const chosen = [...new Set(model.detailedRequirements.flatMap(r=>r.indexes))];
  const overrides = {a:model.drones[0].takeoff};
  const explicit = buildFlightModel(mission,rawGrid,overrides,undefined,camera,{grid:model.grid,selected:chosen});
  assert.deepEqual(explicit.solution.selected, chosen);
  assert.equal(explicit.solution.feasible,true);
});
