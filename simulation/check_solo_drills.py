import unittest,tempfile
from dataclasses import replace
import numpy as np
import mujoco
from skills_env import SkillsEnv,Curriculum
from table_demo import LENGTH,RADIUS
from episode_diagnostics import record,summary
class Tests(unittest.TestCase):
 def env(self,drill,**kw):
  e=SkillsEnv('game',curriculum=Curriculum(game_drill=drill,**kw));e.reset(seed=12);self.addCleanup(e.close);return e
 def setpuck(self,e,p,v):
  for i,a in enumerate(('x','y')):e.data.joint('puck_'+a).qpos[0]=p[i];e.data.joint('puck_'+a).qvel[0]=v[i]
  mujoco.mj_forward(e.model,e.data);e._advice_cache={}
 def test_defense_random_goal_threats(self):
  e=self.env(1,drill_speed_m_s=2);speeds=[];sources=[]
  for seed in range(30):
   e.reset(seed=seed);p,v=e.puck();speeds.append(np.linalg.norm(v));sources.append(p)
   t=(-LENGTH/2-RADIUS-p[1])/v[1];self.assertLess(abs((p+t*v)[0])+RADIUS,.127+1e-8)
  self.assertGreater(np.ptp(speeds),1);self.assertGreater(np.ptp(np.array(sources)[:,0]),.3)
 def test_no_opponent(self):
  e=self.env(4);self.assertTrue(e.solo)
  self.assertEqual(e.model.geom('opp_paddle').contype,0);self.assertEqual(e.model.geom('opp_paddle').rgba[3],0)
  class Bad:
   def predict(self,*a,**kw):raise AssertionError('Opponent must not act')
  e.opponent=Bad();e.step([0,0]);self.assertEqual(list(e.observation()[18:22]),[0,0,0,0])
 def test_attack_moving_and_stopped(self):
  e=self.env(2);moving=[]
  for i in range(40):e.reset(seed=i);moving.append(np.linalg.norm(e.puck()[1])>0)
  self.assertTrue(any(moving));self.assertFalse(all(moving))
 def test_speed_and_angle_quality(self):
  values=[]
  for velocity in ([0,.5],[0,1.5],[1.5,0]):
   e=self.env(4);self.setpuck(e,[0,-.3],[0,0]);e.sequence[0].enter('setup');e.begin_step();self.setpuck(e,[0,-.3],velocity)
   _,_,term,_,info=e.finish_step(0,0,[True,False]);values.append(info['reward_components']['shot_quality']);self.assertTrue(term);self.assertEqual(info['outcome'],'hit_complete')
  self.assertGreater(values[1],values[0]);self.assertGreater(values[0],values[2])
 def test_defense_no_free_save_and_clear(self):
  e=self.env(1);self.setpuck(e,[0,.15],[0,.5]);e.begin_step()
  result=e.finish_step(0,0,[False,False]);self.assertFalse(result[2]);self.assertFalse(result[4]['is_success'])
  result=e.finish_step(0,0,[True,False]);self.assertTrue(result[2]);self.assertEqual(result[4]['outcome'],'defense_save');self.assertTrue(result[4]['is_success'])
 def test_bank_goal_requires_bounce(self):
  for bank in (False,True):
   e=self.env(3);e.drill_touched=True;e.drill_bank=bank;self.setpuck(e,[0,LENGTH/2+RADIUS+.01],[0,1]);e.begin_step()
   info=e.finish_step(0,0,[False,False])[4];self.assertEqual(info['is_success'],bank)
 def test_tactical_switch(self):
  e=self.env(2);self.setpuck(e,[0,.2],[0,-.4]);self.assertTrue(e.advice().defending)
  self.setpuck(e,[0,-.2],[0,-.4]);self.assertTrue(e.advice().defending)
  e.sequence[0].update(*e.puck(),e.paddle(0)[0],True,.02,.45)
  self.setpuck(e,[0,-.2],[0,0])
  for _ in range(7):e.sequence[0].update(*e.puck(),e.paddle(0)[0],False,.02,.45)
  e._advice_cache={};self.assertFalse(e.advice().defending)
 def test_save_percentage(self):
  with tempfile.TemporaryDirectory() as d:
   record(d,{'dones':[True,True],'infos':[{'drill':1,'outcome':'defense_save'},{'drill':1,'outcome':'timeout'}]})
   self.assertEqual(summary(d)['save_percentage'],50)
if __name__=='__main__':unittest.main()
