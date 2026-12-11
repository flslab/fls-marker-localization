import { spawn, spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Prefer an explicit environment, then existing project environments. Do not
// install packages or silently choose an unrelated interpreter.
const candidates = process.env.FLS_GUROBI_PYTHON ? [process.env.FLS_GUROBI_PYTHON] : [
  fileURLToPath(new URL('../../.venv/bin/python', import.meta.url)),
  fileURLToPath(new URL('../../../lightbender/.venv/bin/python', import.meta.url)),
  'python3',
];
const python = candidates.find(p => spawnSync(p, ['-c', 'import gurobipy'], {stdio:'ignore',timeout:10000}).status === 0);
if (!python) throw new Error('Gurobi Python was not found. Set FLS_GUROBI_PYTHON to an interpreter with gurobipy and a usable license.');
console.log('Starting Flight Coverage with Gurobi at http://localhost:5173');
console.log(`Python: ${python}`);
const child = spawn(process.execPath, [fileURLToPath(new URL('../node_modules/vite/bin/vite.js', import.meta.url)),
  '--configLoader','runner','--host','localhost','--port','5173','--strictPort'],
  {cwd:fileURLToPath(new URL('..',import.meta.url)),stdio:'inherit',env:{...process.env,FLS_GUROBI_PYTHON:python}});
child.on('exit', code => {process.exitCode=code??1;});
child.on('error', e=>{console.error(e.message);process.exitCode=1;});
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>child.kill(signal));
