import unittest,numpy as np
from paddle_trajectory import PaddleTrajectory
from puck_avoidance import update_curve,curve_clear

class Tests(unittest.TestCase):
    def make(self):
        t=PaddleTrajectory()
        update_curve(t,0.,[-.3,0],[0,0],[.3,0],[0,0],'setup',.65,1.5,lambda p:True,np.zeros(2),.1)
        self.assertTrue(t.valid);return t

    def test_complete_curved_route_and_bounds(self):
        t=self.make();np.testing.assert_allclose(t.points[-1],[.3,0])
        self.assertGreater(max(abs(q[1]) for q in t.points),.1)
        self.assertTrue(curve_clear(t,np.zeros(2),.1))
        times=np.linspace(0,t.duration,2001)
        velocities=np.array([t.at(time)[1] for time in times])
        self.assertLessEqual(np.linalg.norm(velocities,axis=1).max(),.65+1e-6)
        self.assertLessEqual(np.linalg.norm(np.diff(velocities,axis=0),axis=1).max()/(times[1]-times[0]),1.5+1e-5)
        np.testing.assert_allclose(velocities[[0,-1]],0,atol=1e-9)

    def test_small_endpoint_changes_do_not_restart_clock(self):
        t=self.make();generation=t.generation;old_age=t.age
        for k in range(1,31):
            p,v=t.at();end=np.array([.3,k*.0001])
            update_curve(t,.02,p,v,end,[0,0],'setup',.65,1.5,lambda p:True,np.zeros(2),.1)
            self.assertTrue(t.valid);self.assertGreater(t.age,old_age)
            self.assertEqual(t.generation,generation)
            np.testing.assert_allclose(t.points[-1],end)
            self.assertTrue(curve_clear(t,np.zeros(2),.1));old_age=t.age

    def test_obstacle_change_is_checked_immediately(self):
        t=self.make();p,v=t.at();center=t.at(t.duration*.5)[0]
        update_curve(t,.02,p,v,[.3,0],[0,0],'setup',.65,1.5,lambda p:True,center,.1)
        self.assertTrue(t.valid);self.assertTrue(curve_clear(t,center,.1))

    def test_no_route_does_not_cut_through(self):
        t=PaddleTrajectory()
        update_curve(t,0,[-.3,0],[0,0],[.3,0],[0,0],'setup',.65,1.5,lambda p:abs(p[1])<.01,np.zeros(2),.1)
        self.assertFalse(t.valid);self.assertEqual(t.points,[])

    def test_near_edge_reachable_targets_keep_complete_curves(self):
        from skills_env import SkillsEnv,Curriculum
        from table_demo import LENGTH,WIDTH,RADIUS
        e=SkillsEnv('movement',curriculum=Curriculum(movement_stage=3));self.addCleanup(e.close)
        e.settings.action_angle_rad=np.pi;e.reset(seed=42);r=e.settings.paddle_diameter_m/2
        def reach(q):return abs(q[0])<WIDTH/2-r and -LENGTH/2+r<q[1]<-r and e.arm_target_valid(q,margin_deg=3.)
        for side in (-1,1):
            end=np.array([side*.18,-LENGTH/2+r+.01]);start=np.array([0.,end[1]+.22]);center=end+[0,RADIUS+r+.025]
            self.assertTrue(reach(end));t=PaddleTrajectory()
            update_curve(t,0,start,[0,0],end,[0,0],'movement',.65,1.5,reach,center,RADIUS+r+.01)
            self.assertTrue(t.valid);np.testing.assert_allclose(t.points[-1],end)
            self.assertTrue(curve_clear(t,center,RADIUS+r+.01))
            self.assertTrue(all(reach(t.at(time)[0]) for time in np.linspace(0,t.duration,501)))

    def test_endpoint_failure_is_reported_separately(self):
        t=PaddleTrajectory()
        update_curve(t,0,[-.3,0],[0,0],[.3,0],[0,0],'setup',.65,1.5,lambda p:p[0]<.2,np.zeros(2),.1)
        self.assertFalse(t.valid);self.assertEqual(t.reason,'target outside arm/table workspace')

if __name__=='__main__':unittest.main()
