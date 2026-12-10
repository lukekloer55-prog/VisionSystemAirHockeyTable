import unittest
import numpy as np
from paddle_trajectory import PaddleTrajectory
from progression import curriculum
from train_progression import cpu_world,validate_resume,ALL_SKILL_SOURCE
from airhockey_env import Settings
from servo_profile import nameplate

class Tests(unittest.TestCase):
    def test_all_non_strike_phases_follow_subcentimetre_updates(self):
        for phase in ('movement','intercept','setup','recover','defend'):
            with self.subTest(phase=phase):
                t=PaddleTrajectory();end=np.array([.1,0.])
                t.update(0,[0,0],[0,0],end,[0,0],phase,.65,1.5,lambda q:True)
                for _ in range(10):
                    end=end+np.array([.001,0.])
                    t.update(.02,[0,0],[0,0],end,[0,0],phase,.65,1.5,lambda q:True)
                    np.testing.assert_allclose(t.end,end)
                    np.testing.assert_allclose(t.at(t.duration+1)[1],[0.,0.])
                q,v=t.next_reference(.02)
                np.testing.assert_allclose(q,t.at(t.age+.02)[0])

    def test_committed_strike_is_not_retargeted(self):
        t=PaddleTrajectory();t.update(0,[0,0],[0,0],[.1,0],[.3,0],'strike',.65,1.5,lambda q:True)
        t.update(.02,[0,0],[0,0],[.11,0],[.3,0],'strike',.65,1.5,lambda q:True)
        np.testing.assert_allclose(t.end,[.1,0.])

    def test_small_moves_follow_without_restarting_clock(self):
        t=PaddleTrajectory();v=np.array([.06,0.]);end=np.array([.1,0.])
        t.update(0,np.zeros(2),np.zeros(2),end,v,'movement',.65,1.5,lambda q:True,tracking=True)
        generation=t.generation
        for i in range(20):
            end=end+v*.02
            t.update(.02,np.zeros(2),np.zeros(2),end,v,'movement',.65,1.5,lambda q:True,tracking=True)
            np.testing.assert_allclose(t.at(t.duration)[0],end)
            self.assertEqual(t.generation,generation)
        self.assertAlmostEqual(t.age,.4)
        np.testing.assert_allclose(t.at(t.duration+1)[1],v)
        for time in np.linspace(0,t.duration,50):self.assertLessEqual(np.linalg.norm(t.at(time)[1]),.65+1e-9)

    def test_stationary_finish_still_stops(self):
        t=PaddleTrajectory();t.update(0,[0,0],[0,0],[.1,0],[0,0],'movement',.65,1.5,lambda q:True)
        np.testing.assert_allclose(t.at(t.duration+1)[1],0)

    def test_observation_and_physics_share_current_endpoint(self):
        e=cpu_world('movement',nameplate(Settings()),curriculum(3));self.addCleanup(e.close)
        e.reset(seed=100)
        for _ in range(5):
            obs,_,done,trunc,info=e.step(e.commands[0]/e.settings.action_angle_rad)
            np.testing.assert_allclose(obs[30:32],e.target,atol=1e-7)
            np.testing.assert_allclose(e.trajectories[0].end,e.target,atol=1e-7)
            np.testing.assert_allclose(e.trajectories[0].at(e.trajectories[0].duration+1)[1],e.approach_velocity)
            self.assertTrue(np.isfinite(obs).all())
            if done or trunc:break

    def test_previous_update_can_resume(self):
        self.assertTrue(validate_resume({'geometry':{},'schema':'x','progression':{'runtime':{},'code_hash':ALL_SKILL_SOURCE}}, {},'x','new',{}))

if __name__=='__main__':unittest.main()
