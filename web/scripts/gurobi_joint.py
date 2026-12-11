"""Binary tile/home model. Simplex solves LP relaxations, MIP proves integrality."""
import json
import sys
import gurobipy as gp
from gurobipy import GRB

def solve(data):
    with gp.Env(empty=True) as env:
        env.setParam('OutputFlag', 0)
        env.start()
        m = gp.Model(env=env)
        m.Params.Method = 1
        m.Params.NodeMethod = 1
        m.Params.MIPGap = 0
        m.Params.MIPGapAbs = 0
        m.Params.TimeLimit = data.get('timeLimit', 120)
        tiles = data['tiles']
        drones = data['drones']
        x = m.addVars(len(tiles), vtype=GRB.BINARY, name='installed')
        for requirement in data['requirements']:
            m.addConstr(gp.quicksum(x[t] for t in requirement) >= 1)
        m.addConstr(x.sum() >= len(drones))
        m.setObjective(x.sum(), GRB.MINIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            raise RuntimeError('Could not prove the mission-only lower bound')
        lower = round(m.ObjVal)
        y = m.addVars(len(drones), len(tiles), vtype=GRB.BINARY, name='home')
        for d in range(len(drones)):
            m.addConstr(gp.quicksum(y[d, t] for t in range(len(tiles))) == 1)
        for t in range(len(tiles)):
            m.addConstr(gp.quicksum(y[d, t] for d in range(len(drones))) <= x[t])
        for cut in data.get('cuts', []):
            m.addConstr(gp.quicksum(x[t] for t in cut['visible']) >= y[cut['drone'], cut['home']])
        # Distance breaks ties only after minimizing installation size.
        m.setObjectiveN(x.sum(), 0, priority=2, abstol=0, reltol=0)
        m.setObjectiveN(gp.quicksum(y[d,t] * drones[d]['distances'][t]
                                  for d in range(len(drones)) for t in range(len(tiles))),
                        1, priority=1, abstol=0, reltol=0)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            raise RuntimeError('Joint solver did not finish with a proven optimum')
        return {'selected': [t for t in range(len(tiles)) if x[t].X > .5],
                'homes': [next(t for t in range(len(tiles)) if y[d,t].X > .5) for d in range(len(drones))],
                'missionLowerBound': lower, 'status': 'OPTIMAL', 'method': 'Gurobi MIP, dual simplex LP relaxations'}

if __name__ == '__main__':
    try:
        print(json.dumps(solve(json.load(sys.stdin))))
    except Exception as e:
        print(json.dumps({'error': str(e)}))
        sys.exit(1)
