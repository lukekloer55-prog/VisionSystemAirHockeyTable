"""Center overlap penalizes the learner without resetting; outer walls still fail."""
import unittest
from unittest.mock import patch
import numpy as np
from skills_env import SkillsEnv, Curriculum
from table_demo import WIDTH, LENGTH

class Tests(unittest.TestCase):
    def evaluate(self,mode,positions,cost=20.):
        env=SkillsEnv(mode,curriculum=Curriculum(center_crossing_cost=cost))
        try:
            env.reset(seed=4)
            def paddle(side=0):return np.array(positions[side]),np.zeros(2)
            with patch.object(env,'paddle',side_effect=paddle):
                return env.finish_step(1.,0.,[False,False])
        finally:env.close()
    def test_movement_and_game_recover(self):
        for mode in ('movement','game'):
            _,_,term,trunc,info=self.evaluate(mode,[(0,.1),(0,-.3)])
            self.assertFalse(term);self.assertFalse(trunc)
            self.assertAlmostEqual(info['reward_components']['center_crossing'],-20*.02*.15)
            _,_,term,_,info=self.evaluate(mode,[(0,-.1),(0,-.3)])
            self.assertFalse(term);self.assertEqual(info['reward_components']['center_crossing'],0.)
    def test_opponent_crossing_is_not_a_win(self):
        _,_,term,_,info=self.evaluate('game',[(0,-.3),(0,.1)])
        self.assertFalse(term);self.assertIsNone(info['winner'])
        self.assertEqual(info['reward_components']['center_crossing'],0.)
    def test_perimeter_still_ends_episode(self):
        for pos in ((WIDTH,0),(0,LENGTH),(0,-LENGTH)):
            _,_,term,_,info=self.evaluate('game',[pos,(0,-.3)])
            self.assertTrue(term);self.assertEqual(info['outcome'],'arm_failure')
    def test_zero_penalty_allowed(self):
        Curriculum(center_crossing_cost=0).validate()
        _,_,term,_,info=self.evaluate('game',[(0,.1),(0,-.3)],0)
        self.assertFalse(term);self.assertEqual(info['reward_components']['center_crossing'],0.)

if __name__=='__main__':unittest.main()
