"""Behavioral checks for staged guidance and evidence-based recommendations."""
import unittest,tempfile,json
from dataclasses import asdict,replace
import numpy as np
from play_sequence import PlaySequence
from tactics import Advice
from skills_env import SkillsEnv,Curriculum
from training_analysis import analyze
from episode_diagnostics import record,summary
class Tests(unittest.TestCase):
 def advice(self):
  return Advice(np.array([0.,-.5]),np.array([0.,-.3]),np.array([0.,-.23]),np.array([0.,1.]),np.array([0.,1.]),[],valid=True,defending=False)
 def test_complete_sequence_and_commitment(self):
  s=PlaySequence();p=np.array([0.,-.23]);pad=np.array([0.,-.3]);a=self.advice()
  s.update(p,[0,-1],pad,True,.02,.45,a);self.assertEqual(s.stage,'control')
  for _ in range(7):s.update(p,[0,0],pad,False,.02,.45,a)
  self.assertEqual(s.stage,'setup')
  for _ in range(6):s.update(p,[0,0],pad,False,.02,.45,a)
  self.assertEqual(s.stage,'strike');target=s.shape(a,.05).target.copy()
  a.contact[:]=[.2,-.4]
  self.assertTrue(np.allclose(s.shape(a,.05).target,target))
  s.update(p,[0,1],pad,True,.02,.45,a);self.assertEqual(s.stage,'strike')
  for _ in range(9):s.update(p,[0,1],pad,False,.02,.45,a)
  self.assertEqual(s.stage,'recover')
  s.update(p,[0,-1],pad,False,.1,.45,a);self.assertEqual(s.stage,'intercept')
 def test_stationary_pursuit_and_safety_fallback(self):
  s=PlaySequence()
  for _ in range(8):s.update([0,-.3],[0,0],[0,-.5],False,.02,.45)
  self.assertEqual(s.stage,'setup')
  s.update([0,-.3],[0,-2],[0,-.5],False,.02,.45);self.assertEqual(s.stage,'intercept')
  s.enter('strike');s.update([0,-.3],[0,0],[0,-.5],False,.46,.45);self.assertEqual(s.stage,'recover')
 def test_observations_do_not_advance_and_snapshot_exact(self):
  e=SkillsEnv('game',curriculum=Curriculum(game_drill=2,attack_stationary_fraction=1));self.addCleanup(e.close);e.reset(seed=5)
  for _ in range(20):e.observation()
  self.assertEqual(e.sequence[0].age,0)
  a=e.advice();e.sequence[0].enter('strike');e.sequence[0].locked=a;e._advice_cache={}
  target=e.advice().target.copy();payload=e.guidance_snapshot()
  e.sequence[0].enter('intercept');e._advice_cache={};e.restore_guidance(payload)
  self.assertEqual(e.sequence[0].stage,'strike');np.testing.assert_allclose(e.advice().target,target)
 def row(self,**kw):
  return dict(steps=100,setup_steps=100,setup_idle_steps=80,contacts=1,angle_count=1,angle_error_sum=60,settings={'pursuit_cost':.2},mode='game',outcome='timeout',**kw)
 def test_minimum_evidence_and_failure_guard(self):
  self.assertFalse(analyze([self.row()]*29,{})['suggestions'])
  rows=[self.row() for _ in range(30)];rows[0]['mixed_settings']=True
  self.assertFalse(analyze(rows,{})['suggestions'])
  rows=[{**self.row(),'outcome':'linkage_separation'} for _ in range(30)]
  self.assertFalse(analyze(rows,{})['suggestions'])
 def test_recommendations_and_settings_isolation(self):
  result=analyze([self.row()]*30,{})
  self.assertEqual({s['field'] for s in result['suggestions']},{'pursuit_cost','shot_alignment_reward'})
  rows=[self.row()]*30+[{**self.row(),'settings':{'pursuit_cost':.4}}]
  result=analyze(rows,{});self.assertEqual(result['metrics']['episodes'],1);self.assertFalse(result['suggestions'])
 def test_actual_terminal_measurement_and_publication(self):
  e=SkillsEnv('game',curriculum=Curriculum(rally_seconds=.001));self.addCleanup(e.close);e.reset(seed=1)
  _,_,term,trunc,info=e.step(np.zeros(2));self.assertTrue(term or trunc)
  data=info['episode_analysis'];self.assertEqual(data['steps'],1);self.assertIn('settings',data)
  with tempfile.TemporaryDirectory() as d:
   record(d,{'dones':[True],'infos':[info]},True);out=summary(d)
   self.assertEqual(out['analysis']['metrics']['episodes'],1);json.dumps(out,allow_nan=False)
 def test_mid_episode_settings_excluded(self):
  e=SkillsEnv('game',curriculum=Curriculum(rally_seconds=.001));self.addCleanup(e.close);e.reset(seed=1)
  e.set_curriculum(replace(e.curriculum,pursuit_cost=.4))
  data=e.step(np.zeros(2))[4]['episode_analysis'];self.assertTrue(data['mixed_settings'])
  self.assertEqual(analyze([data],{})['metrics']['episodes'],0)
if __name__=='__main__':unittest.main()
