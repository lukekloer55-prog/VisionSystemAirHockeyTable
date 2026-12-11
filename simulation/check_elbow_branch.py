import unittest,math
import numpy as np
from plotclock_demo import motor_targets,chain,P,BASE_Y
from skills_env import SkillsEnv,Curriculum
from airhockey_env import Settings
from table_demo import WIDTH,LENGTH

class Tests(unittest.TestCase):
    def test_home_pose_unchanged(self):
        np.testing.assert_allclose(motor_targets(P['tip']),[0,0],atol=1e-10)

    def test_branch_and_joint_continuity_across_front_half(self):
        for depth in (.05,.15,.3,.5,.8):
            previous=None
            for x in np.linspace(-WIDTH/2+.05,WIDTH/2-.05,101):
                target=np.array([x,-LENGTH/2+depth-BASE_Y]);q=motor_targets(target)
                for i,side in enumerate(('left','right')):
                    a,b,home,_=chain(side);elbow=P[side+'_base']+a*np.array([math.cos(home+q[i]),math.sin(home+q[i])])
                    self.assertAlmostEqual(np.linalg.norm(target-elbow),b)
                    u=elbow-P[side+'_base'];v=target-elbow
                    self.assertEqual(np.sign(u[0]*v[1]-u[1]*v[0]),-1 if i==0 else 1)
                if previous is not None:self.assertLess(np.max(np.abs(q-previous)),.1)
                previous=q

    def test_both_front_corners_pass_existing_guard_angle(self):
        e=SkillsEnv('movement',Settings(),Curriculum());self.addCleanup(e.close)
        r=e.settings.paddle_diameter_m/2
        for x in (-WIDTH/2+r+.005,WIDTH/2-r-.005):
            self.assertTrue(e.arm_target_valid(np.array([x,-LENGTH/2+r+.005])))

if __name__=='__main__':unittest.main()
