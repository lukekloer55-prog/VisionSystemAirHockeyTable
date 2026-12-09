import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from dataclasses import asdict,replace
import numpy as np
import torch
import progression as rules
import train_progression as runner
from skill_demonstrations import fit_skills,successful,load_rehearsal
from movement_demonstrations import clone_policy
from check_progression import result
from airhockey_env import Settings
from servo_profile import nameplate
from train_skills import Store
from policy_compat import PPO

class Tests(unittest.TestCase):
    def test_script_coordinator_shares_cancellation_type(self):
        import runpy
        namespace=runpy.run_path(str(Path(runner.__file__)),run_name='coordinator_script_test')
        self.assertIs(namespace['StopRequested'],rules.StopRequested)

    def config(self,**kw):return rules.validate_config(dict(backend='cpu',worlds=1,block_steps=128,auto_rewards=False,**kw))
    def test_speed_levels_and_immutable_limits(self):
        for i in range(len(rules.STAGES)):
            levels=[rules.curriculum(i,speed_level=j) for j in range(3)]
            self.assertEqual([c.paddle_speed_limit_m_s for c in levels],[.65,1.075,1.5])
            self.assertEqual([c.target_tolerance_m for c in levels],[.015]*3)
            self.assertEqual([c.target_hold_seconds for c in levels],[.30]*3)
        for cfg in ({'max_paddle_speed':float('nan')},{'max_paddle_acceleration':True},{'adaptive_speed':1}):
            with self.assertRaises(ValueError):rules.validate_config(cfg)
        with self.assertRaises(ValueError):rules.curriculum(0,{'paddle_speed_limit_m_s':3.})
    def test_verified_real_examples_saved(self):
        torch.set_num_threads(1)
        e=runner.cpu_world('movement',nameplate(Settings()),rules.curriculum(0))
        try:
            model=PPO('MlpPolicy',e,n_steps=128,batch_size=64,policy_kwargs={'net_arch':[64,64]},device='cpu')
            with tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'nearby.npz'
                _,report=fit_skills(model,e,42,lambda:False,lambda **kw:None,lambda m:(1,{}),rounds=1,episodes=4,epochs=1,archive=path)
                self.assertGreater(report['successful_episodes'],0)
                x,y=load_rehearsal(temp);self.assertEqual(x.shape[1],36);self.assertEqual(y.shape[1],2)
                with np.load(path,allow_pickle=False) as data:
                    meta=json.loads(str(data['metadata']))
                    self.assertTrue(all(r['outcome']=='target_reached' for r in meta['episodes']))
                from replay_skill_example import replay
                self.assertTrue(replay(path)['is_success'])
        finally:e.close()
    def test_failure_and_rebound_are_not_successful_examples(self):
        e=runner.cpu_world('game',Settings(),rules.curriculum(6))
        try:
            self.assertFalse(successful({'is_success':False,'outcome':'hit_complete'},e,2,0,50))
            self.assertFalse(successful({'is_success':True,'outcome':'goal'},e,2,0,50))
            self.assertFalse(successful({'is_success':True,'outcome':'hit_complete'},e,.1,0,50))
            self.assertFalse(successful({'is_success':True,'outcome':'hit_complete'},e,2,20,50))
        finally:e.close()
    def test_stop_and_return_requires_both_contacts(self):
        e=runner.cpu_world('game',Settings(),rules.curriculum(12));e.reset(seed=1)
        try:
            e.puck=lambda side=0:(np.array([0.,-.3]),np.array([0.,.1]))
            e.drill_touched=True
            for _ in range(7):info=e.finish_step(0,0,[False,False])[4]
            self.assertTrue(e.return_controlled);self.assertFalse(info['is_success'])
            e.puck=lambda side=0:(np.array([0.,-.2]),np.array([0.,.8]))
            info=e.finish_step(0,0,[True,False])[4]
            self.assertTrue(e.return_struck);self.assertFalse(info['is_success'])
            e.puck=lambda side=0:(np.array([0.,.1]),np.array([0.,.8]))
            info=e.finish_step(0,0,[False,False])[4]
            self.assertEqual(info['outcome'],'controlled_return');self.assertTrue(info['is_success'])
        finally:e.close()
    def test_speed_requires_repeated_checks_and_fresh_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run';seen=[]
            def evaluation(policy,settings,stage,episodes,seed,*a,**kw):
                seen.append((episodes,seed,kw['curriculum_override'].paddle_speed_limit_m_s))
                if len(seen)==9:(run/'STOP').touch()
                return result(stage,1.)
            with patch.object(runner,'evaluate',side_effect=evaluation):
                runner.run_training(run,self.config(movement_demonstrations=False,confirmations=2))
            state,_=Store(run).load();p=state['progression']
            self.assertEqual(p['stage'],1);self.assertEqual(p['speed_levels']['0'],2)
            self.assertEqual([s[0] for s in seen],[32,32,64]*3)
            self.assertEqual([s[2] for s in seen],[.65]*3+[1.075]*3+[1.5]*3)
            self.assertEqual(sum(h['kind']=='speed_increased' for h in p['history']),2)
            self.assertEqual(len(p['passed']),1)
    def test_interrupted_teaching_preserves_committed_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run';saved=[]
            def fit(candidate,*a,**kw):
                state,folder=Store(run).load();original=PPO.load(folder/'champion.zip',device='cpu')
                saved.extend(x.detach().clone() for x in original.policy.parameters())
                with torch.no_grad():
                    for p in candidate.policy.parameters():p.add_(10)
                raise runner.StopRequested()
            with patch('skill_demonstrations.fit_skills',side_effect=fit),patch.object(runner,'evaluate',return_value=result(success=.2)):
                runner.run_training(run,self.config())
            state,folder=Store(run).load();model=PPO.load(folder/'champion.zip',device='cpu')
            for expected,actual in zip(saved,model.policy.parameters()):self.assertTrue(torch.equal(expected,actual))
            self.assertEqual(state['progression']['phase'],'stopped');self.assertEqual(state['progression']['demonstration_keys'],[])
    def test_new_release_resume_backup_is_recognized(self):
        state={'geometry':{},'schema':'test','progression':{'runtime':{},'code_hash':runner.TEACHING_SOURCE}}
        self.assertTrue(runner.validate_resume(state,{},'test','new',{}))

if __name__=='__main__':unittest.main()
