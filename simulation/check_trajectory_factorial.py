import unittest,tempfile,json
from pathlib import Path
from dataclasses import replace
import numpy as np
from paddle_trajectory import PaddleTrajectory
from factorial_training import validate,design,aggregate
from skills_env import SkillsEnv,Curriculum
class Tests(unittest.TestCase):
 def test_curve_bounds_and_endpoints(self):
  for stage,final in [('setup',[0,0]),('strike',[0,1.5])]:
   p=PaddleTrajectory();p.plan([0,-.4],[0,0],[0,-.2],final,stage,1.,4.,lambda q:True)
   self.assertTrue(p.valid);np.testing.assert_allclose(p.at(0)[0],[0,-.4]);np.testing.assert_allclose(p.at(p.duration)[0],[0,-.2])
   ts=np.linspace(0,p.duration,1001);vs=np.array([p.at(t)[1] for t in ts]);acc=np.diff(vs,axis=0)/(ts[1]-ts[0])
   self.assertLessEqual(np.max(np.linalg.norm(vs,axis=1)),1.+1e-8);self.assertLessEqual(np.max(np.linalg.norm(acc,axis=1)),4.+1e-7)
   if stage=='strike':self.assertGreater(np.linalg.norm(vs[-1]),np.linalg.norm(vs[500]));self.assertGreater(np.linalg.norm(vs[-1]),.5)
   else:np.testing.assert_allclose(vs[-1],0,atol=1e-8)
 def test_unreachable_and_moving_replan(self):
  p=PaddleTrajectory();p.plan([0,0],[0,0],[1,0],[0,0],'setup',1,4,lambda q:q[0]<.5)
  self.assertFalse(p.valid)
  p.update(.3,[0,0],[0,0],[.2,0],[0,0],'setup',1,4,lambda q:True)
  self.assertTrue(p.valid);p.update(.2,[0,0],[0,0],[.4,0],[0,0],'setup',1,4,lambda q:True);np.testing.assert_allclose(p.end,[.4,0])
 def test_observation_and_disable(self):
  e=SkillsEnv('game',curriculum=Curriculum(game_drill=2,attack_stationary_fraction=1));self.addCleanup(e.close);e.reset(seed=4)
  p=e.trajectories[0];pad,_=e.paddle(0);p.plan(pad,[0,0],pad+[.01,0],[0,0],'setup',1,4,lambda q:True);p.age=.04
  o=e.observation();np.testing.assert_allclose(o[26:28],p.at()[0],rtol=1e-6);self.assertEqual(o.shape,(36,))
  age=p.age;e.observation();self.assertEqual(p.age,age)
  e.set_curriculum(replace(e.curriculum,trajectory_enabled=0));self.assertFalse(e.trajectory_state()['valid'])
 def test_design_balance_and_budget(self):
  c=validate({'factors':{'trajectory_position_cost':[.5,2],'shot_speed_m_s':[.8,1.5]},'worlds':4,'steps':512,'replicates':3})
  jobs=design(c);self.assertEqual(len(jobs),12);self.assertEqual(jobs,design(c));self.assertEqual(len({j['id'] for j in jobs}),12)
  for cell in ('00','01','10','11'):self.assertEqual(len([j for j in jobs if j['cell']==cell]),3)
  for bad in ({'worlds':5},{'worlds':4,'steps':513},{'factors':{'shot_speed_m_s':[1,1]}},{'factors':{'evil':[0,1]}}):
   with self.assertRaises(ValueError):validate(bad)
 def test_effects_and_partial_guard(self):
  c=validate({'factors':{'trajectory_position_cost':[.5,2],'shot_speed_m_s':[.8,1.5]},'worlds':4,'steps':512,'replicates':3});m={'jobs':design(c),'config':c}
  with tempfile.TemporaryDirectory() as tmp:
   self.assertIsNone(aggregate(tmp,m)['recommended_values'])
   for j in m['jobs']:
    a,b=[1 if k=='1' else -1 for k in j['cell']];p=Path(tmp)/j['id'];p.mkdir();(p/'result.json').write_text(json.dumps({'balanced_success':.5+.1*a+.05*b+.02*a*b,'failure_rate':0}))
   report=aggregate(tmp,m);self.assertTrue(report['complete']);np.testing.assert_allclose([e['success_effect'] for e in report['effects']],[.2,.1,.04]);self.assertEqual(report['ranking'][0]['cell'],'11')
if __name__=='__main__':unittest.main()
