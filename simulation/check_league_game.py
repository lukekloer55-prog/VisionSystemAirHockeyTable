"""Goal-only league scoring, persistent score, adapters and servo timing checks."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from league_game import scored_game, cpu_game, gpu_game
from skills_env import SkillsEnv, Curriculum
from airhockey_env import Settings
from servo_profile import nameplate
from train_league import promotion


class Policy:
    def predict(self, obs, deterministic=True):
        return np.zeros((len(obs), 2)) if np.ndim(obs)>1 else np.zeros(2), None


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir=Path.cwd());self.path=Path(self.temp.name)/'game.json'
    def tearDown(self): self.temp.cleanup()
    def test_goals_only_and_resume(self):
        def rally(i):
            return dict(outcome='arm_failure' if i==0 else 'timeout' if i==1 else 'goal',winner=0)
        stop=lambda: self.path.exists() and json.loads(self.path.read_text())['rallies']>=5
        self.assertIsNone(scored_game(rally,self.path,'0:0',['a','b'],stop))
        self.assertEqual(json.loads(self.path.read_text())['scores'],[3,0])
        result=scored_game(rally,self.path,'0:0',['a','b'])
        self.assertEqual(result['scores'],[7,0]);self.assertEqual(result['rallies'],9)
        self.assertEqual(result['winner'],0)
        # Completed games are not replayed after a crash before snapshot commit.
        again=scored_game(lambda i:self.fail('replayed'),self.path,'0:0',['a','b'])
        self.assertEqual(again,result)
    def test_cpu_side_mapping(self):
        class Env:
            def reset(self,seed): pass
            def observation(self,s): return np.zeros(36)
            def step_pair(self,*actions): return None,0,True,False,dict(outcome='goal',winner=0)
        env=Env();result=cpu_game(env,Policy(),Policy(),1,self.path,'cpu',['a','b'],lambda:False)
        self.assertEqual(result['scores'],[7,6]);self.assertFalse(env.unlimited_rally)
    def test_gpu_side_mapping(self):
        class Env:
            num_envs=1
            envs=[SimpleNamespace(unlimited_rally=False)]
            def reset(self): return np.zeros((1,36))
            def step(self,a): return np.zeros((1,36)),np.zeros(1),[True],[dict(outcome='goal',winner=0)]
        env=Env();result=gpu_game(env,Policy(),Policy(),1,self.path,'gpu',['a','b'],lambda:False)
        self.assertEqual(result['scores'],[7,6]);self.assertFalse(env.envs[0].unlimited_rally)
    def test_motor_profile_does_not_end_league_on_time(self):
        for settings in (Settings(),nameplate(Settings())):
            env=SkillsEnv('game',settings,Curriculum(rally_seconds=.02))
            try:
                env.unlimited_rally=True;env.reset(seed=3)
                for _ in range(5):
                    _,_,term,trunc,info=env.step_pair(np.zeros(2),np.zeros(2))
                    self.assertFalse(trunc);self.assertNotEqual(info['outcome'],'timeout')
                    if term: self.fail('unexpected early termination: '+info['outcome'])
                self.assertGreater(env.data.time,.02)
                env.unlimited_rally=False;env.reset(seed=3)
                _,_,_,trunc,info=env.step_pair(np.zeros(2),np.zeros(2))
                self.assertTrue(trunc) # training episode limits still work
            finally:env.close()
    def test_promotion_counts_games_not_goals(self):
        matches=[dict(pair=['champion','a'],scores=[6,7],winner=1,goals_to_win=7)]
        result=promotion(['a'],[],matches,8)
        self.assertEqual(result['points'],{'champion':0.,'a':1.})
        self.assertEqual(result['retained'],'a')


if __name__=='__main__':unittest.main()
