import unittest,numpy as np
from puck_avoidance import PuckRouter,segment_clear,curve_clear
from paddle_trajectory import PaddleTrajectory
from skills_env import SkillsEnv,Curriculum
from table_demo import RADIUS

class Tests(unittest.TestCase):
    def test_combined_radii_and_route(self):
        r=.04+.05+.01;router=PuckRouter()
        a=np.array([-.3,0.]);b=np.array([.3,0.]);c=np.zeros(2)
        self.assertFalse(segment_clear(a,b,c,r))
        waypoint=router.waypoint(a,b,c,r,lambda p:abs(p[1])<.3)
        self.assertIsNotNone(waypoint);self.assertGreater(abs(waypoint[1]),.01)
        for nxt in router.path:
            self.assertTrue(segment_clear(a,nxt,c,r));a=nxt
        np.testing.assert_allclose(a,b)

    def test_no_route_is_not_a_straight_cut(self):
        router=PuckRouter()
        self.assertIsNone(router.waypoint(np.array([-.3,0]),np.array([.3,0]),np.zeros(2),.1,lambda p:abs(p[1])<.001))

    def test_curve_can_clip_puck_despite_clear_endpoints(self):
        t=PaddleTrajectory();t.plan([-.3,.15],[0,0],[.3,.15],[0,0],'setup',.65,1.5,lambda p:True)
        self.assertTrue(curve_clear(t,np.zeros(2),.1))
        t.control[1:3,1]=-.1
        self.assertFalse(curve_clear(t,np.zeros(2),.1))

    def test_retreat_only_from_inside_margin(self):
        self.assertTrue(segment_clear([.08,0],[.2,0],[0,0],.1))
        self.assertFalse(segment_clear([.08,0],[-.2,0],[0,0],.1))

    def test_moving_obstacle_rechecks_cached_route(self):
        router=PuckRouter();a=np.array([-.3,0.]);b=np.array([.3,0.]);c=np.zeros(2)
        first=router.waypoint(a,b,c,.1,lambda p:True)
        c=first.copy()
        second=router.waypoint(a,b,c,.1,lambda p:True)
        self.assertIsNotNone(second);self.assertTrue(segment_clear(a,second,c,.1))

    def test_real_approach_guidance_avoids_puck(self):
        e=SkillsEnv('movement',curriculum=Curriculum(movement_stage=3));self.addCleanup(e.close)
        e.reset(seed=42);pad,_=e.paddle(0)
        # Put puck between the paddle and a reachable setup target.
        center=pad+np.array([0.,-.18])
        for i,axis in enumerate('xy'):
            e.data.joint('puck_'+axis).qpos[0]=center[i];e.data.joint('puck_'+axis).qvel[0]=0
        import mujoco
        mujoco.mj_forward(e.model,e.data);e.update_approach_target();e.trajectories[0].stage=None;e.update_trajectories(0)
        t=e.trajectories[0];self.assertTrue(t.valid)
        self.assertTrue(curve_clear(t,center,RADIUS+e.settings.paddle_diameter_m/2+.01))
        np.testing.assert_allclose(t.end,e.target)
        self.assertGreater(max(abs(q[0]-pad[0]) for q in t.points),.01)

    def test_contact_stages_are_not_avoided(self):
        e=SkillsEnv('game',curriculum=Curriculum(game_drill=2));self.addCleanup(e.close);e.reset(seed=4)
        for stage in ('strike','intercept','control'):
            e.sequence[0].enter(stage);e.trajectories[0]=PaddleTrajectory();e._advice_cache={};e.update_trajectories(0)
            self.assertFalse(hasattr(e.trajectories[0],'puck_router'))

if __name__=='__main__':unittest.main()
