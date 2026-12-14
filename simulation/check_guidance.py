import unittest
import numpy as np
import mujoco
from skills_env import SkillsEnv,Curriculum
from tactics import puck_path,interception
from table_demo import WIDTH,LENGTH,RADIUS
class Tests(unittest.TestCase):
 def setpuck(self,e,p,v):
  for i,a in enumerate(('x','y')):e.data.joint('puck_'+a).qpos[0]=p[i];e.data.joint('puck_'+a).qvel[0]=v[i]
  e._advice_cache={};e._prediction_cache={};mujoco.mj_forward(e.model,e.data)
 def test_defend_control_attack(self):
  e=SkillsEnv('game',curriculum=Curriculum(shot_guidance=0));self.addCleanup(e.close);e.reset(seed=1)
  self.assertTrue(e.guided())
  self.setpuck(e,[0,-.3],[0,-1]);self.assertTrue(e.advice().defending)
  self.setpuck(e,[0,-.3],[0,-.2]);self.assertTrue(e.advice().defending)
  e.sequence[0].update(*e.puck(),e.paddle(0)[0],True,.02,.45)
  self.assertEqual(e.sequence[0].stage,'control')
  self.setpuck(e,[0,-.3],[0,0])
  for _ in range(7):e.sequence[0].update(*e.puck(),e.paddle(0)[0],False,.02,.45)
  e._advice_cache={};self.assertFalse(e.advice().defending)
  self.setpuck(e,[0,-.3],[0,-2]);e.sequence[0].update(*e.puck(),e.paddle(0)[0],False,.02,.45);self.assertTrue(e.advice().defending)
  self.setpuck(e,[0,.3],[0,0]);self.assertTrue(e.advice().defending)
 def test_path_bounces_and_goal(self):
  points,t=puck_path([WIDTH/2-RADIUS-.02,0],[1,-.2],.5)
  self.assertGreater(len(points),2);self.assertTrue(np.all(abs(points[:,0])<=WIDTH/2-RADIUS+1e-8));self.assertTrue(np.all(np.diff(t)>=0))
  points,t=puck_path([0,0],[0,-2],2)
  self.assertAlmostEqual(points[-1,1],-LENGTH/2+RADIUS);self.assertLess(t[-1],2)
 def test_stationary_no_path_reward(self):
  points,t=puck_path([0,-.3],[0,0]);self.assertEqual(len(points),1)
  q,time=interception(points,t,np.array([0,-.3]),.05,1,lambda p:True);self.assertIsNone(q)
 def test_reachability_gate(self):
  points,t=puck_path([0,.1],[0,-1],1)
  q,time=interception(points,t,np.array([0,-.4]),.05,1,lambda p:False);self.assertIsNone(q)
  q,time=interception(points,t,np.array([0,-.4]),.05,1,lambda p:True);self.assertIsNotNone(q);self.assertLess(q[1],0)
 def test_interception_budget(self):
  e=SkillsEnv('game');self.addCleanup(e.close);e.reset(seed=1);pad,_=e.paddle(0)
  self.setpuck(e,pad+[0,.2],[0,-.5]);e.prediction=lambda side=0:(np.array([pad+[0,.2],pad]),np.array([0,.4]),pad.copy(),.4)
  e.intercept_budget=.01;e.begin_step();info=e.finish_step(0,0,[False,False])[4]
  self.assertAlmostEqual(info['reward_components']['interception'],.01)
  info=e.finish_step(0,0,[False,False])[4];self.assertEqual(info['reward_components']['interception'],0)
if __name__=='__main__':unittest.main()
