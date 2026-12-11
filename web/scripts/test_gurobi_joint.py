import unittest
from gurobi_joint import solve

class JointModelTest(unittest.TestCase):
    def test_joint_assigns_distinct_installed_homes_and_proves_bound(self):
        data={'tiles':[[0,0],[1,0],[2,0]],'drones':[{'distances':[0,1,2]},{'distances':[0,1,2]}],
              'requirements':[[0,1],[1,2]]}
        r=solve(data)
        self.assertEqual(r['missionLowerBound'],2)
        self.assertEqual(len(r['selected']),2)
        self.assertEqual(len(set(r['homes'])),2)
        self.assertTrue(set(r['homes']).issubset(r['selected']))
    def test_home_conditional_cut_can_require_extra_installation(self):
        data={'tiles':[[0,0],[1,0]],'drones':[{'distances':[0,10]}],
              'requirements':[[0]],'cuts':[{'drone':0,'home':0,'visible':[1]}]}
        r=solve(data)
        self.assertEqual(r['missionLowerBound'],1)
        self.assertEqual(len(r['selected']),2)

if __name__=='__main__':unittest.main()
