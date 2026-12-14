import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
import train_progression as runner
from progression import validate_config
from movement_demonstrations import clone_policy,teacher_action,fit_movement
from check_progression import result
from train_skills import Store

class Tests(unittest.TestCase):
    def test_small_settling_jitter_not_overshoot(self):
        previous=None;count=0
        for x in (.03,.01,-.002,.001,-.003):
            previous,n=runner.overshoot_update(previous,np.array([x,0.]),.015);count+=n
        self.assertEqual(count,0)
        previous,n=runner.overshoot_update(previous,np.array([-.03,0.]),.015)
        self.assertEqual(n,1)
    def config(self):
        return validate_config(dict(backend='cpu',worlds=1,block_steps=128,auto_rewards=False))
    def test_demonstration_acceptance_does_not_bypass_promotion(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run';calls=[]
            def fit(candidate,*args,**kwargs):
                return candidate,{'steps':123,'samples':123,'rounds':[]}
            def evaluate(*a,**kw):
                calls.append(1)
                if len(calls)==3:(run/'STOP').touch()
                return result(success=0. if len(calls)==1 else 1.)
            with patch('skill_demonstrations.fit_skills',side_effect=fit),patch.object(runner,'evaluate',side_effect=evaluate):
                runner.run_training(run,self.config())
            state,_=Store(run).load();p=state['progression']
            # STOP during the independent audit cannot promote, and the accepted
            # learned controller is preserved without an unnecessary PPO update.
            self.assertEqual(p['stage'],0);self.assertEqual(p['confirmations'],0)
            self.assertIsNotNone(p['readiness_pending'])
            self.assertEqual(p['demonstration_experiences'],123);self.assertEqual(state['total_steps'],0)
            self.assertTrue(any(x['kind']=='demonstration_accepted' for x in p['history']))
    def test_interrupted_trial_leaves_committed_policy(self):
        from policy_compat import PPO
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
            self.assertEqual(state['progression']['phase'],'stopped')
            self.assertNotIn('demonstration_cycle',state['progression'])
    def test_reject_unsafe_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run';calls=[]
            def evaluate(*a,**kw):
                calls.append(1)
                if len(calls)==2:(run/'STOP').touch()
                return result(success=.9)|{'failure_rate':.1}
            with patch('skill_demonstrations.fit_skills',side_effect=lambda p,*a,**k:(p,{'steps':12,'samples':12})),patch.object(runner,'evaluate',side_effect=evaluate):
                runner.run_training(run,self.config())
            state,_=Store(run).load()
            self.assertTrue(any(x['kind']=='demonstration_rejected' for x in state['progression']['history']))
    def test_known_release_and_config(self):
        with self.assertRaises(ValueError):validate_config({'movement_demonstrations':1})
        state={'geometry':{},'schema':'test','progression':{'runtime':{},'code_hash':runner.CONTINUOUS_SOURCE}}
        self.assertTrue(runner.validate_resume(state,{},'test','new',{}))

if __name__=='__main__':unittest.main()
