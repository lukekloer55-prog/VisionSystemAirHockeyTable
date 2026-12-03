import unittest,tempfile,json
from pathlib import Path
import numpy as np
from skills_env import SkillsEnv,Curriculum
from skills_controls import controls,validate
from episode_diagnostics import record,summary
class Tests(unittest.TestCase):
 def test_braking(self):
  e=SkillsEnv();e.reset(seed=1);pad,_=e.paddle(0);e.target=pad.copy()
  e.paddle=lambda side:(pad.copy(),np.array([1.,0.]));a=e.finish_step(0,0,[False,False])[4]
  self.assertLess(a['reward_components']['braking'],0);self.assertNotIn('settling',a['reward_components'])
  e.paddle=lambda side:(pad.copy(),np.zeros(2));b=e.finish_step(0,0,[False,False])[4]
  self.assertEqual(b['reward_components']['braking'],0);self.assertGreater(b['reward_components']['settling'],0);e.close()
 def test_target_stages(self):
  for stage,radius in [(1,.18),(2,.4)]:
   e=SkillsEnv(curriculum=Curriculum(movement_stage=stage))
   for seed in range(10):
    e.reset(seed=seed);self.assertLessEqual(np.linalg.norm(e.target-e.paddle(0)[0]),radius+1e-9)
   e.close()
 def test_drills_and_evaluation(self):
  for drill in (1,2,3):
   e=SkillsEnv('game',curriculum=Curriculum(game_drill=drill,shot_guidance=1));e.reset(seed=4)
   if drill!=1:e.sequence[0].enter('setup');e._advice_cache={}
   p,v=e.puck()
   if drill==1:self.assertLess(v[1],0);self.assertLessEqual(np.linalg.norm(v),e.curriculum.drill_speed_m_s)
   else:
    self.assertLess(p[1],0);self.assertLessEqual(np.linalg.norm(v),e.curriculum.drill_speed_m_s)
    if drill==2:self.assertEqual(e.advice().kind,0)
    else:self.assertIn(e.advice().kind,(-1,1))
   e.unlimited_rally=True;e.reset(seed=4);self.assertAlmostEqual(e.puck()[0][1],0);self.assertGreater(abs(e.puck()[1][1]),.5);e.close()
 def test_legacy_controls(self):
  from dataclasses import asdict
  for mode in ('movement','league'):
   values={k:asdict(Curriculum())[k] for k in controls(mode)}
   for k in ('braking_cost','settling_reward','movement_stage','game_drill','drill_speed_m_s','center_crossing_cost'):values.pop(k,None)
   self.assertEqual(set(validate(mode,values)),set(controls(mode)))
  with self.assertRaises(ValueError):Curriculum(game_drill=1.5).validate()
 def test_diagnostics(self):
  with tempfile.TemporaryDirectory() as d:
   record(d,{'dones':[True,True,False],'infos':[{'outcome':'goal','winner':1},{'outcome':'arm_failure','failure_reasons':['table_exit',None]},{}]})
   self.assertEqual(summary(d)['recent_counts'],{'goal_conceded':1,'table_exit':1})
if __name__=='__main__':unittest.main()
