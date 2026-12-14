"""Defense/attack transitions and command-speed regression checks."""
import unittest
import numpy as np
from play_sequence import PlaySequence
from command_guard import filter_command,tip_for_commands
from airhockey_env import Settings
from servo_profile import nameplate
from plotclock_demo import motor_targets,BASE_Y
from skills_env import SkillsEnv,Curriculum

class Tests(unittest.TestCase):
    def test_interception_respects_acceleration_not_instant_full_speed(self):
        from tactics import interception
        points=np.array([[.2,-.1],[.2,-.8]]);times=np.array([0.,2.])
        paddle=np.array([0.,-.3])
        target,arrival=interception(points,times,paddle,.05,.5,lambda p:True,.8)
        self.assertIsNotNone(target)
        distance=max(0.,np.linalg.norm(target-paddle)-.05)
        self.assertGreaterEqual(arrival+1e-9,max(2*distance/.5,np.sqrt(6*distance/.8)))

    def test_previous_slow_defense_table_exit(self):
        from train_progression import cpu_world
        from progression import curriculum
        from skill_teacher import SkillTeacher
        env=cpu_world('game',nameplate(Settings()),curriculum(4))
        try:
            env.reset(seed=103);teacher=SkillTeacher(env)
            for _ in range(800):
                action=teacher.action();self.assertIsNotNone(action)
                _,_,done,truncated,info=env.step(action)
                self.assertNotEqual(info['outcome'],'arm_failure')
                if done or truncated:break
            self.assertEqual(info['outcome'],'defense_save')
            self.assertTrue(info['is_success'])
        finally:env.close()

    def test_controlled_return_keeps_teacher_follow_through(self):
        from dataclasses import replace
        from train_progression import cpu_world
        from progression import curriculum
        from skill_teacher import SkillTeacher
        env=cpu_world('game',nameplate(Settings()),replace(curriculum(12),drill_min_speed_m_s=.15,drill_speed_m_s=.25))
        try:
            env.reset(seed=100);teacher=SkillTeacher(env)
            for _ in range(605):
                action=teacher.action();self.assertIsNotNone(action)
                _,_,done,truncated,info=env.step(action)
                if done or truncated:break
            self.assertTrue(env.return_controlled)
            self.assertEqual(info['outcome'],'controlled_return')
            self.assertTrue(info['is_success'])
        finally:env.close()

    def test_slow_incoming_never_becomes_attack_opportunity(self):
        for speed in (.06,.15,.3,.44):
            sequence=PlaySequence()
            for _ in range(100):
                sequence.update(np.array([0.,-.3]),np.array([0.,-speed]),np.array([0.,-.5]),False,.02,.45)
                self.assertEqual(sequence.stage,'intercept')

    def test_defense_contact_cannot_start_shot(self):
        sequence=PlaySequence()
        pad=np.array([.1,-.4])
        sequence.update(pad,np.zeros(2),pad,True,.02,.45,defense_only=True)
        self.assertEqual(sequence.stage,'control')
        for _ in range(150):
            sequence.update(pad,np.zeros(2),pad,False,.02,.45,defense_only=True)
            self.assertIn(sequence.stage,('control','recover','intercept'))

    def test_slowed_contact_can_prepare_return_despite_small_drift(self):
        sequence=PlaySequence();pad=np.array([0.,-.4]);p=np.array([0.,-.3])
        sequence.update(p,np.array([0.,-.1]),pad,True,.02,.45)
        self.assertEqual(sequence.stage,'control')
        for _ in range(7):sequence.update(p,np.array([0.,-.1]),pad,False,.02,.45)
        self.assertEqual(sequence.stage,'setup')
        sequence.update(p,np.array([0.,-.5]),pad,False,.02,.45)
        self.assertEqual(sequence.stage,'intercept')

    def test_general_play_requires_stable_puck_before_setup(self):
        sequence=PlaySequence();p=np.array([0.,-.3]);pad=np.array([0.,-.5])
        for _ in range(4):sequence.update(p,np.zeros(2),pad,False,.02,.45)
        self.assertEqual(sequence.stage,'intercept')
        sequence.update(p,np.array([0.,-.1]),pad,False,.02,.45)
        self.assertEqual(sequence.stable,0.)
        for _ in range(8):sequence.update(p,np.zeros(2),pad,False,.02,.45)
        self.assertEqual(sequence.stage,'setup')

    def test_command_speed_limit_is_not_failure_penalty(self):
        settings=nameplate(Settings());start=np.array([0.,-.3])
        previous=motor_targets(start-[0,BASE_Y]);desired=motor_targets(np.array([.05,-.3])-[0,BASE_Y])
        limited,blocked=filter_command(previous,desired,start,settings,35.,max_tip_step=.005)
        end=tip_for_commands(limited,start,35.)
        self.assertLessEqual(np.linalg.norm(end-start),.005+1e-9)
        self.assertGreater(np.linalg.norm(end-start),0.)
        self.assertFalse(blocked)

    def test_invalid_guidance_exposes_hold_not_unreachable_target(self):
        env=SkillsEnv('movement',curriculum=Curriculum(movement_stage=1))
        try:
            env.reset(seed=4);env.trajectories[0].valid=False
            env.trajectories[0].reason='path outside sampled arm workspace'
            observation=env.observation()
            np.testing.assert_allclose(observation[26:28],env.paddle(0)[0],atol=1e-7)
            np.testing.assert_equal(observation[28:30],0.)
            self.assertEqual(observation[-1],0.)
        finally:env.close()

    def test_teacher_uses_defense_reference_for_slow_incoming(self):
        from skill_teacher import SkillTeacher
        import mujoco
        env=SkillsEnv('game',curriculum=Curriculum(game_drill=2))
        try:
            env.reset(seed=7)
            env.data.joint('puck_y').qpos[0]=-.3
            env.data.joint('puck_y').qvel[0]=-.1
            env.data.joint('puck_x').qvel[0]=0
            mujoco.mj_forward(env.model,env.data)
            env.sequence[0].enter('intercept');env._advice_cache={};env._prediction_cache={}
            env.update_trajectories(.02)
            teacher=SkillTeacher(env);actual=teacher.action()
            trajectory=env.trajectories[0]
            target=trajectory.next_reference(env.settings.control_dt)[0] if trajectory.valid else env.paddle(0)[0]
            expected=motor_targets(target-[0,BASE_Y])/env.settings.action_angle_rad
            np.testing.assert_allclose(actual,expected,atol=1e-10)
            self.assertIsNone(teacher.route)
        finally:env.close()

if __name__=='__main__':unittest.main()
