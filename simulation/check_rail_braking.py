"""CPU regression cases for the game-only rail controller and training examples."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from airhockey_env import Settings
from command_guard import brake_game_command, tip_for_commands, _depth_at
from plotclock_demo import BASE_Y, motor_targets
from progression import curriculum
from servo_profile import nameplate
from skill_teacher import SkillTeacher
from table_demo import WIDTH, LENGTH
from train_progression import cpu_world


class Braking(unittest.TestCase):
    def test_interior_and_inward_commands_retained(self):
        settings=nameplate(Settings())
        for tip,v,next_tip in [
            ([0.,-.3],[0.,-.20],[0.,-.31]),
            ([.45,-.5],[-.35,0.],[.44,-.5]),
            ([-.45,-.5],[.35,0.],[-.44,-.5]),
            ([.3,-.87],[0.,.28],[.30,-.86]),
        ]:
            old,desired=[motor_targets(np.array(q)-[0,BASE_Y]) for q in [tip,next_tip]]
            result,braked=brake_game_command(old,desired,np.array(tip),v,settings,35.,.013,1.5)
            self.assertFalse(braked)
            np.testing.assert_array_equal(result,desired)

    def test_outgoing_velocity_changes_command_without_changing_physics_state(self):
        settings=nameplate(Settings())
        self.assertGreater(_depth_at(.31),_depth_at(0.)+.10)
        for sign in (-1,1):
            p=np.array([sign*.37,-.55]);v=np.array([sign*.6,0.])
            old=motor_targets(p-[0,BASE_Y])
            desired=motor_targets(p+[sign*.01,-BASE_Y])
            stationary,braked=brake_game_command(old,desired,p,[0.,0.],settings,35.,.013,1.5)
            self.assertFalse(braked)
            np.testing.assert_array_equal(stationary,desired)
            result,braked=brake_game_command(old,desired,p,v,settings,35.,.013,1.5)
            self.assertTrue(braked)
            self.assertLess(np.max(abs(result-old)),settings.control_dt*settings.target_slew_rad_s+1e-8)
            tip=tip_for_commands(result,p,35.)
            self.assertLessEqual(np.linalg.norm(tip-p),.01300001)
            self.assertLess(sign*tip[0],abs(p[0]))
            np.testing.assert_array_equal(p,[sign*.37,-.55])
            np.testing.assert_array_equal(v,[sign*.6,0.])

    def test_actual_simulated_paddle_does_not_coast_through_back_rail(self):
        env=cpu_world('game',nameplate(Settings()),curriculum(4))
        self.addCleanup(env.close)
        for x,y in [(0.,-.84),(-.10,-.86),(.10,-.86)]:
            with self.subTest(x=x):
                env.reset(seed=8040000)
                action=motor_targets(np.array([x,y])-[0,BASE_Y])/env.settings.action_angle_rad
                blocked=False
                for _ in range(112):
                    prev=env.commands[0].copy()
                    _,_,done,trunc,info=env.step(action)
                    blocked |= info['command_blocked']
                    self.assertLessEqual(np.max(abs(env.commands[0]-prev)),env.settings.control_dt*env.settings.target_slew_rad_s+1e-9)
                    self.assertNotIn(info['outcome'],('arm_failure','invalid_physics'))
                    p,_=env.paddle(0)
                    self.assertLess(abs(p[1])+env.settings.paddle_diameter_m/2,LENGTH/2)
                    self.assertLess(abs(p[0])+env.settings.paddle_diameter_m/2,WIDTH/2)
                    if done or trunc:break
                self.assertTrue(blocked)
                self.assertLess(env.paddle(0)[0][1],-.60)

    def test_previous_defense_failures_and_reported_seeds(self):
        env=cpu_world('game',nameplate(Settings()),curriculum(4))
        self.addCleanup(env.close)
        # This is an available-action test with the geometric demonstrator,
        # independent of any user's PPO weights. Episodes end by normal rules.
        for seed in (8040002,8040007,8040030,8040031,112):
            with self.subTest(seed=seed):
                env.reset(seed=seed)
                teacher=SkillTeacher(env)
                for _ in range(1000):
                    action=teacher.action()
                    self.assertIsNotNone(action)
                    _,_,done,trunc,info=env.step(action)
                    if done or trunc:break
                self.assertEqual(info['outcome'],'defense_save')
                self.assertTrue(info['is_success'])

    def test_varied_defense_projects_fast_threat_only_without_timed_interception(self):
        env=cpu_world('game',nameplate(Settings()),curriculum(5))
        self.addCleanup(env.close)
        env.reset(seed=12)
        env.puck=lambda side=0:(np.array([.25,.30]),np.array([-.20,-1.05]))
        env.prediction=lambda side:(None,None,None,None)
        env._advice_cache={}
        np.testing.assert_allclose(env.advice().target,[.09,-.54])
        self.assertFalse(env.advice().valid)
        env.prediction=lambda side:(None,None,np.array([.02,-.51]),.85)
        env._advice_cache={}
        np.testing.assert_allclose(env.advice().target,[.02,-.51])
        self.assertTrue(env.advice().valid)
        self.assertEqual(env.advice().time,.85)

    def test_previous_demos_excluded_for_game_only(self):
        from skill_demonstrations import load_rehearsal,VERSION
        with tempfile.TemporaryDirectory() as tmp:
            for i,(mode,marker) in enumerate([('game',{}),('movement',{}),('game',{'rail_controller_version':1})]):
                meta={'mode':mode,'version':VERSION,**marker}
                np.savez(Path(tmp)/f'{i}.npz',metadata=json.dumps(meta),
                         observations=np.ones((1,36))*i,actions=np.ones((1,2)))
            features,labels=load_rehearsal(tmp)
            self.assertEqual(features[:,0].tolist(),[1.,2.])
            self.assertEqual(labels.shape,(2,2))


if __name__=='__main__':unittest.main(verbosity=2)
