import unittest,json,math
from dataclasses import replace
import numpy as np
import mujoco
from skills_env import SkillsEnv,Curriculum
from airhockey_env import Settings
from servo_profile import nameplate
from skills_controls import controls,validate
from dataclasses import asdict
class Tests(unittest.TestCase):
 def env(self):
  settings=nameplate(Settings());settings.action_angle_rad=math.pi
  e=SkillsEnv('movement',settings,Curriculum(movement_stage=1));e.reset(seed=4);self.addCleanup(e.close);return e
 def test_timed_path_and_observation(self):
  e=self.env();t=e.trajectories[0];self.assertTrue(t.valid)
  np.testing.assert_allclose(t.at(t.duration)[0],e.target);np.testing.assert_allclose(t.at(t.duration)[1],0,atol=1e-8)
  before=t.age;e.observation();e.observation();self.assertEqual(t.age,before)
  obs,_,_,_,info=e.step([0,0]);self.assertEqual(obs.shape,(36,));self.assertIn('trajectory_position',info['reward_components']);self.assertIn('trajectory_velocity',info['reward_components'])
  np.testing.assert_allclose(obs[26:28],e.trajectory_state()['position'],atol=1e-7)
  scene=mujoco.MjvScene(e.model,maxgeom=200);e.draw_advice(scene);self.assertGreater(scene.ngeom,10)
 def test_live_sample_and_disabled(self):
  e=self.env();payload=e.guidance_snapshot();saved=json.loads(payload)[0]['trajectory'];self.assertTrue(saved['valid'])
  e.restore_guidance(payload);self.assertEqual(e.trajectory_state(),saved)
  e.restore_guidance('[]');self.assertFalse(e.trajectory_state()['valid'])
  e.set_curriculum(replace(e.curriculum,trajectory_enabled=0));self.assertFalse(e.trajectory_state()['valid'])
  info=e.step([0,0])[4];self.assertNotIn('trajectory_position',info['reward_components'])
 def test_unreachable_is_not_given_fake_path(self):
  e=self.env();e.target=np.array([9.,9.]);e.trajectories[0].stage=None;e.update_trajectories(0)
  self.assertFalse(e.trajectory_state()['valid']);self.assertTrue(np.isfinite(e.observation()).all())
 def test_finish_still_requires_settling(self):
  e=self.env();e.target=e.paddle(0)[0].copy();e.curriculum=replace(e.curriculum,target_hold_seconds=.04)
  a=e.finish_step(0,0,[False,False]);self.assertFalse(a[2]);b=e.finish_step(0,0,[False,False]);self.assertTrue(b[2]);self.assertEqual(b[4]['outcome'],'target_reached')
 def test_movement_controls_and_old_forms(self):
  fields=controls('movement');self.assertIn('trajectory_position_cost',fields)
  values={k:asdict(Curriculum())[k] for k in fields}
  for k in ('trajectory_enabled','trajectory_position_cost','trajectory_velocity_cost','paddle_speed_limit_m_s','paddle_accel_limit_m_s2'):values.pop(k)
  self.assertEqual(validate('movement',values)['trajectory_enabled'],1.)
if __name__=='__main__':unittest.main()
