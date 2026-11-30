"""Tactical geometry, reward intent, motor bounds, and old-policy migration."""
import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mujoco
from tactics import plan,advance
from skills_env import SkillsEnv,Curriculum
from airhockey_env import Settings
from servo_profile import nameplate,torque
from table_demo import WIDTH,RADIUS,LENGTH

class Tests(unittest.TestCase):
    def test_reflections(self):
        h=WIDTH/2-RADIUS
        p,v=advance([0,-.5],[.2,.1],.5)
        np.testing.assert_allclose(p,[.1,-.45]);np.testing.assert_allclose(v,[.2,.1])
        p,v=advance([h-.01,-.5],[1,0],.03)
        self.assertAlmostEqual(p[0],h-.02);self.assertEqual(v[0],-1)
    def test_defense(self):
        a=plan([.2,.6],[0,-1],[0,-.3],[0,.4],[0,0],.05)
        self.assertTrue(a.defending);self.assertLess(a.target[1],-.8)
        self.assertLessEqual(abs(a.target[0]),.127)
    def test_obstacle_and_bank(self):
        # Opponent in the centre corridor forces the planner toward a bank.
        a=plan([0,-.4],[0,0],[0,-.6],[0,.4],[0,0],.05)
        self.assertTrue(a.valid);self.assertNotEqual(a.kind,0)
        self.assertEqual(len(a.path),3);self.assertGreater(a.clearance,0)
        u=a.path[1]-a.path[0];v=a.path[2]-a.path[1]
        self.assertAlmostEqual(u[0]/u[1],-v[0]/v[1],places=9)
    def test_clear_straight(self):
        a=plan([0,-.4],[0,0],[0,-.6],[.4,.4],[0,0],.05)
        self.assertTrue(a.valid);self.assertEqual(a.kind,0)
        self.assertAlmostEqual(np.linalg.norm(a.target-a.contact),RADIUS+.05)
    def test_guidance_and_defensive_reward(self):
        e=SkillsEnv('game',curriculum=Curriculum(shot_guidance=1))
        try:
            e.reset(seed=1);e.data.joint('puck_y').qpos[0]=.6;mujoco.mj_forward(e.model,e.data);e._advice_cache={}
            self.assertEqual(e.observation().shape,(36,));self.assertGreater(np.linalg.norm(e.observation()[24:]),0)
            e.begin_step();_,_,_,_,info=e.finish_step(0,0,[False,False])
            self.assertLess(info['reward_components']['defense'],0)
            self.assertLess(info['reward_components']['idle'],0)
            target=e.advice().target.copy()
            with patch.object(e,'paddle',return_value=(target,np.zeros(2))):
                e.begin_step();_,_,_,_,info=e.finish_step(0,0,[False,False])
            self.assertAlmostEqual(info['reward_components']['defense'],0)
            self.assertNotIn('idle',info['reward_components'])
        finally:e.close()
    def test_motors(self):
        s=nameplate(Settings());self.assertEqual(s.motor_torque_nm,2.39);self.assertEqual(s.target_slew_rad_s,8.)
        self.assertLessEqual(abs(torque(s,10.,0.,0.)),2.39)
        self.assertEqual(torque(s,100.,0.,400.),0)
        self.assertLess(torque(s,-100.,0.,400.),0)
        e=SkillsEnv(settings=s)
        try:
            e.reset(seed=2);e.step([.05,.05])
            self.assertTrue(np.isfinite(e.data.qpos).all());self.assertLessEqual(np.abs(e.data.ctrl).max(),2.39)
            np.testing.assert_allclose(e.model.actuator_forcerange[:,1],2.39)
        finally:e.close()
    def test_legacy_migration(self):
        from stable_baselines3 import PPO as OldPPO
        from policy_compat import PPO
        import gymnasium as gym
        from gymnasium import spaces
        class Old(gym.Env):
            observation_space=spaces.Box(-np.inf,np.inf,(24,),np.float32)
            action_space=spaces.Box(-1,1,(2,),np.float32)
            def reset(self,seed=None,options=None):return np.zeros(24,np.float32),{}
            def step(self,a):return np.zeros(24,np.float32),0.,True,False,{}
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            old=OldPPO('MlpPolicy',Old(),n_steps=2,batch_size=2,device='cpu');old.learn(2);old.save(Path(temp)/'old.zip')
            obs=np.random.default_rng(1).normal(size=(8,24)).astype(np.float32)
            action=old.predict(obs,deterministic=True)[0]
            new=PPO.load(Path(temp)/'old.zip',device='cpu')
            np.testing.assert_allclose(action,new.predict(np.c_[obs,np.ones((8,12),np.float32)],deterministic=True)[0],atol=1e-6)
            e=SkillsEnv();new.set_env(e);new.learn(2,reset_num_timesteps=False);self.assertEqual(new.num_timesteps,4);e.close()
    def test_render_geometry(self):
        e=SkillsEnv('game',curriculum=Curriculum(shot_guidance=1));e.reset(seed=1)
        e.data.joint('puck_y').qpos[0]=-.4;mujoco.mj_forward(e.model,e.data);e._advice_cache={}
        scene=mujoco.MjvScene(e.model,maxgeom=20);e.draw_advice(scene)
        self.assertGreaterEqual(scene.ngeom,3);e.close()

if __name__=='__main__':unittest.main()
