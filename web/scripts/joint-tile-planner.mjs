import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { buildFlightModel } from '../src/lib/flightModel.js';
import { exportPhysicalTileGrid } from '../src/lib/physicalTileCoverage.js';

function gurobi(data) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.env.FLS_GUROBI_PYTHON || 'python3',
      [fileURLToPath(new URL('./gurobi_joint.py', import.meta.url))], { stdio: ['pipe', 'pipe', 'pipe'], timeout: 130000 });
    let out = '', err = '';
    child.stdout.on('data', b => { out += b; });
    child.stderr.on('data', b => { err += b; });
    child.on('error', reject);
    child.on('close', code => {
      try { const result = JSON.parse(out.trim().split('\n').at(-1));
        if (code || result.error) reject(new Error(result.error || err)); else resolve(result);
      } catch { reject(new Error(err.includes('gurobipy') ? 'Gurobi is unavailable. Set FLS_GUROBI_PYTHON to a Python environment with gurobipy and a usable license.' : err || out || 'Gurobi failed to start. Set FLS_GUROBI_PYTHON to a licensed gurobipy environment.')); }
    });
    child.stdin.end(JSON.stringify(data));
  });
}

export async function planJointTiles({ mission, grid, camera }) {
  const initial = buildFlightModel(mission, grid, {}, undefined, camera, { collect: true });
  if (!initial.grid.physicalTiles) throw new Error('Joint planning requires physical HyperGrid tiles.');
  const transfer = phase => phase === 'to target' || phase === 'return to landing';
  const fixed = initial.detailedRequirements.filter(r => !transfer(r.phase));
  // This relaxed domain includes every tile that can cover a fixed-route
  // requirement. Homes outside it are excluded from this search, but NOT from
  // the lower-bound proof. Export as globally optimal only when that bound is met.
  const active = fixed.length ? [...new Set(fixed.flatMap(r => r.indexes))].sort((a,b)=>a-b) : initial.grid.windows.map(w=>w.index);
  const local = new Map(active.map((v,i)=>[v,i]));
  const tiles = active.map(i => initial.grid.windows[i]);
  const drones = initial.drones.map(d => ({ id:d.id, distances:tiles.map(t =>
    Math.hypot(t.center[0]-initial.cameraOffset[0]-d.target[0], t.center[1]-initial.cameraOffset[1]-d.target[1])) }));
  const request = { tiles:tiles.map(t=>[t.row,t.col]), drones,
    requirements:fixed.map(r=>r.indexes.map(i=>local.get(i))), cuts:[] };
  const seen = new Set();
  const started=Date.now();
  for(let iteration=0;iteration<100;iteration++) {
    if(Date.now()-started>300000) throw new Error('Joint planning time limit reached without an overall-minimum certificate.');
    const result = await gurobi(request);
    const overrides = Object.fromEntries(drones.map((d,i)=>[d.id,
      [tiles[result.homes[i]].center[0]-initial.cameraOffset[0], tiles[result.homes[i]].center[1]-initial.cameraOffset[1]]]));
    const selected = result.selected.map(t=>active[t]);
    const model = buildFlightModel(mission, grid, overrides, undefined, camera,
      {collect:true, grid:initial.grid, selected});
    let added=0;
    const installed = new Set(selected);
    for(const r of model.detailedRequirements) {
      if(r.indexes.some(i=>installed.has(i))) continue;
      const d=drones.findIndex(d=>d.id===r.droneId);
      if(d<0) throw new Error('Missing drone provenance in route requirement');
      const cut={drone:d,home:result.homes[d],visible:r.indexes.filter(i=>local.has(i)).map(i=>local.get(i))};
      const key=JSON.stringify(cut);
      if(!seen.has(key)){seen.add(key);request.cuts.push(cut);added++;}
    }
    if(!model.solution.feasible) throw new Error('An assigned route leaves the geometric candidate/range model. No global certificate produced.');
    if(added) continue;
    const certificate = { ...result, installedCount:selected.length, iterations:iteration+1,
      conditionalConstraints:request.cuts.length, overallMinimum:selected.length===result.missionLowerBound,
      scope:'Fixed world-zero lattice, level commanded-yaw whole-tile visibility; distinct homes and outbound/return routes jointly validated.' };
    if(!certificate.overallMinimum) throw new Error(`Best joint layout has ${selected.length} tiles, lower bound is ${result.missionLowerBound}. Overall minimum not proved.`);
    model.solution.optimal=true;
    const output=exportPhysicalTileGrid(model);
    output.flight_coverage.technique='joint-gurobi';
    output.flight_coverage.joint_certificate=certificate;
    return {grid:output, certificate, summary:{coverage:model.coverage,homes:output.flight_coverage.homes,selected_tiles:request.tiles.filter((_,i)=>result.selected.includes(i))}};
  }
  throw new Error('Joint constraint-generation limit reached without an overall-minimum certificate.');
}
