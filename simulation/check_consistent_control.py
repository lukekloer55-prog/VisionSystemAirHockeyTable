import unittest,math
from dataclasses import asdict,replace
import numpy as np
from skills_env import SkillsEnv,Curriculum,SCHEMA,PREVIOUS_SCHEMA,compatible_schema
from airhockey_env import Settings
from servo_profile import nameplate
from command_guard import tip_for_commands,filter_command
from transfer_profile import inherit_arm,ARM_FIELDS
class Tests(unittest.TestCase):
 def env(self,mode='movement',stage=1):
  settings=nameplate(Settings());settings.action_angle_rad=math.pi
  e=SkillsEnv(mode,settings,Curriculum(movement_stage=stage,game_drill=2 if mode=='game' else 0));e.reset(seed=4);self.addCleanup(e.close);return e
 def test_puck_semantics_match(self):
  for mode in ('movement','game'):
   e=self.env(mode);o=e.observation();p,v=e.puck();np.testing.assert_allclose(o[:4],np.r_[p,v],atol=1e-7)
   if mode=='movement':self.assertGreater(np.linalg.norm(o[:2]-e.target),.01);np.testing.assert_allclose(o[30:32],e.target,atol=1e-7)
   self.assertEqual(o.shape,(36,))
 def test_bridge_stages(self):
  for stage in (3,4):
   e=self.env(stage=stage);p,v=e.puck();self.assertLess(e.target[1],p[1]);self.assertTrue(e.arm_target_valid(e.target))
   self.assertEqual(np.linalg.norm(v)>0,stage==4)
   self.assertEqual(e.model.geom('puck_shape').contype,2)
   for _ in range(4):obs,_,term,trunc,info=e.step([0,0]);self.assertTrue(np.isfinite(obs).all())
   if stage==4:self.assertGreater(np.linalg.norm(e.approach_velocity),0)
 def test_guard_home_and_rejection(self):
  e=self.env();home=e.commands[0].copy();pad=e.paddle(0)[0]
  np.testing.assert_allclose(tip_for_commands(home,pad,35),pad,atol=1e-6)
  candidate,blocked=filter_command(home,home,pad,e.settings,35);self.assertFalse(blocked)
  candidate,blocked=filter_command(home,np.array([20.,-20.]),pad,e.settings,35);self.assertTrue(blocked);self.assertLessEqual(max(abs(candidate)),math.pi)
  invalid,_=filter_command(home,home,pad,e.settings,175);np.testing.assert_allclose(invalid,home)
 def test_shared_command_path(self):
  e=self.env();e.begin_step();before=e.commands[0].copy();e.command_action([1,-1])
  self.assertTrue(np.all(np.abs(e.commands[0]-before)<=e.settings.target_slew_rad_s*e.settings.control_dt+1e-9))
  if not e.guard_blocks[0]:self.assertIsNotNone(tip_for_commands(e.commands[0],e.paddle(0)[0],e.curriculum.min_tip_angle_deg))
 def test_arm_inheritance_not_shot_rewards(self):
  source={'curriculum':asdict(Curriculum(closing_cost=8,min_tip_angle_deg=45,paddle_speed_limit_m_s=.6,goal_reward=90))}
  new=inherit_arm(Curriculum(game_drill=3,goal_reward=30),source)
  self.assertEqual(new.closing_cost,8);self.assertEqual(new.min_tip_angle_deg,45);self.assertEqual(new.paddle_speed_limit_m_s,.6);self.assertEqual(new.goal_reward,30);self.assertEqual(new.game_drill,3)
  self.assertTrue(compatible_schema(PREVIOUS_SCHEMA));self.assertNotEqual(SCHEMA,PREVIOUS_SCHEMA)
if __name__=='__main__':unittest.main()
