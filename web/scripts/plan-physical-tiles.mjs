import fs from 'node:fs/promises';
import path from 'node:path';
import { load } from 'js-yaml';
import { buildFlightModel } from '../src/lib/flightModel.js';
import { exportPhysicalTileGrid } from '../src/lib/physicalTileCoverage.js';

const args = process.argv.slice(2);
if (args.length !== 4) {
  throw new Error('Usage: npm run plan-tiles -- mission.yaml tile-definition.json camera-config.json output-grid.json');
}
const [missionPath, gridPath, cameraPath, outputPath] = args;
const [missionText, gridText, cameraText] = await Promise.all([missionPath, gridPath, cameraPath].map(p => fs.readFile(p, 'utf8')));
const model = buildFlightModel(load(missionText), JSON.parse(gridText), {}, undefined, JSON.parse(cameraText));
const grid = exportPhysicalTileGrid(model);
const summary = {
  sources: { mission: path.resolve(missionPath), tile_definition: path.resolve(gridPath), camera: path.resolve(cameraPath) },
  selected_tiles: grid.mygrid.tiles.map(t => [t.i, t.j]),
  homes: grid.flight_coverage.homes,
  candidate_limits: model.grid.candidateLimits,
  candidate_tiles: model.grid.windows.length,
  solution: model.solution,
  coverage: model.coverage,
  frames: model.frames.length,
  duration_s: model.duration,
  warnings: model.warnings,
};
await fs.mkdir(path.dirname(outputPath), { recursive: true });
await fs.writeFile(outputPath, `${JSON.stringify(grid, null, 2)}\n`);
await fs.writeFile(`${outputPath}.coverage.json`, `${JSON.stringify(summary, null, 2)}\n`);
console.log(JSON.stringify({ tiles: grid.mygrid.tiles.length, optimal: model.solution.optimal,
  feasible: model.solution.feasible, grid: path.resolve(outputPath), summary: path.resolve(`${outputPath}.coverage.json`) }, null, 2));
