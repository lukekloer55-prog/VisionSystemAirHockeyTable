"""Simulation-only game promotion, strict comparison and saved-policy regression tests."""
from pathlib import Path
import json,tempfile,unittest
from types import SimpleNamespace
from unittest.mock import patch
import progression as rules
import train_progression as runner
from table_demo import WIDTH,LENGTH
from train_skills import Store
from policy_compat import PPO


def score(stage=4,n=32,wins=28,**counts):
    failures=sum(counts.values())
    return dict(stage=stage,episodes=n,seed=8040000,success_rate=wins/n,failure_rate=failures/n,
                guard_fraction=.142,overshoot_p90=0.,successful_time_fraction=.298,
                failure_counts=counts,measurements=[],outcomes={'success':wins,'failure':failures})


class Rules(unittest.TestCase):
    def test_classification_and_corner(self):
        radius=.05
        def measure(pos,vel,reason='table_exit'):
            env=SimpleNamespace(settings=SimpleNamespace(paddle_diameter_m=radius*2),paddle=lambda _: (pos,vel))
            return rules.classify_failure(env,dict(outcome='arm_failure',failure_reasons=[reason]),112)
        for axis,span in enumerate((WIDTH,LENGTH)):
            for sign in (-1,1):
                pos,vel=[0.,0.],[0.,0.]
                pos[axis]=sign*(span/2-radius+.002);vel[axis]=sign*.1
                record=measure(pos,vel)
                self.assertEqual(record,dict(reason='minor_table_exit',seed=112,overrun_mm=2.,outward_m_s=.1))
                vel[axis]*=1.001
                self.assertEqual(measure(pos,vel)['reason'],'table_exit')
                pos[axis]+=sign*.000001;vel[axis]=0.
                self.assertEqual(measure(pos,vel)['reason'],'table_exit')
        corner=(WIDTH/2-radius+.001,-LENGTH/2+radius-.0005)
        self.assertEqual(measure(corner,(.02,-.11))['reason'],'table_exit')
        self.assertEqual(measure(corner,(0,0),'linkage_separation')['reason'],'linkage_separation')
        self.assertEqual(measure(corner,(0,float('nan')))['reason'],'invalid_physics')
        self.assertEqual(measure((0,0),(0,0))['reason'],'unclassified')

    def test_screenshot_rates_only_pass_with_minor_exit_evidence(self):
        m=score(minor_table_exit=3)
        self.assertFalse(rules.gates(4,m))
        self.assertTrue(rules.gates(4,m,strict=True))
        self.assertTrue(rules.gate_report(4,0,m,'evaluation',1,'Pass')['training_only'])
        self.assertFalse(rules.gates(4,m,retention=True))
        self.assertTrue(rules.gates(4,m|{'guard_fraction':.251}))
        self.assertTrue(rules.gates(4,m|{'success_rate':.79}))
        self.assertTrue(rules.gates(4,m|{'failure_counts':{}}))
        self.assertTrue(rules.gates(4,m|{'failure_counts':{'minor_table_exit':2}}))
        self.assertTrue(rules.gates(4,m|{'failure_counts':{'unclassified':3}}))
        for i,(_,_,mode,*_) in enumerate(rules.STAGES):
            self.assertEqual(bool(rules.gates(i,m|{'stage':i})),mode=='movement')
            for reason in ['invalid_physics','table_exit','linkage_separation']:
                self.assertTrue(rules.gates(i,score(stage=i,**{reason:3})))

    def test_limits_include_audit_and_retention(self):
        self.assertTrue(rules.gates(4,score(minor_table_exit=4)))
        self.assertFalse(rules.gates(4,score(n=64,wins=56,minor_table_exit=5,linkage_separation=1)))
        self.assertTrue(rules.gates(4,score(n=64,wins=56,minor_table_exit=7)))
        self.assertTrue(rules.gates(4,score(n=64,wins=56,invalid_physics=1)))
        self.assertFalse(rules.gates(4,score(n=100,wins=80,minor_table_exit=8,table_exit=2)))
        self.assertTrue(rules.gates(4,score(n=100,wins=80,minor_table_exit=7,table_exit=3)))
        self.assertTrue(rules.gates(4,score(n=100,wins=80,minor_table_exit=11)))
        old=score(minor_table_exit=2)
        retained=[dict(stage=4,reasons=[],result=old)]
        verdict=rules.gate_report(5,2,score(stage=5),'promoted',3,'Pass',retained)
        self.assertTrue(verdict['training_only'])
        self.assertIn('Defend slow',verdict['strict_reasons'][0])

    def test_regression_and_checkpoint_ranking(self):
        best=score(wins=29)
        new=score(minor_table_exit=3)
        self.assertFalse(rules.regressed(best,new))
        self.assertEqual(rules.rollback_decision({},best,new),'continue')
        self.assertEqual(rules.rollback_decision({},best,score(table_exit=3)),'rollback')
        self.assertTrue(rules.regressed(best,score(wins=14,minor_table_exit=3)))
        self.assertTrue(rules.better_candidate(4,new,score(wins=30,linkage_separation=1)))
        self.assertFalse(rules.better_candidate(4,new,best))


class Resume(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        self.run=Path(t.name)/'saved'
        self.config=rules.validate_config(dict(backend='cpu',worlds=1,block_steps=128,
                        auto_rewards=False,movement_demonstrations=False,adaptive_speed=True,confirmations=3))
        with patch.object(PPO,'learn',side_effect=rules.StopRequested()):
            runner.run_training(self.run,self.config)
        state,folder=Store(self.run).load()
        p=state['progression']
        p.update(code_hash=runner.REVIEWED_SOURCE,stage=4,trained_stage=4,speed_levels={'4':2},
                 confirmations=2,best=score(wins=29),best_weights={},last=score(),measurement_version=9)
        state.update(total_steps=54000000,mode='selfplay')
        active=PPO.load(folder/'champion.zip',device='cpu')
        best=PPO.load(folder/'champion.zip',device='cpu');best.num_timesteps=777
        self.old=Store(self.run).save(state,{'champion':active,'best':best})
        self.original=(self.old/'champion.zip').read_bytes()

    def test_dec15_repeated_rail_exits_recover_without_promotion(self):
        state,folder=Store(self.run).load()
        state['progression'].update(code_hash=runner.GAME_REVIEW_SOURCE,speed_levels={'4':0},
                                    learning_rate=1e-5,mechanical_failures=0,stale_blocks=11)
        Store(self.run).save(state,{key:PPO.load(folder/(key+'.zip'),device='cpu')
                                    for key in ('champion','best')})
        # Both checkpoints fail the rail requirement. Restoring the 29/32
        # model still leaves three major exits. Never promote on percentage.
        outcomes=[score(table_exit=4),score(wins=29,table_exit=3)]+[score(table_exit=4)]*3
        with patch.object(runner,'evaluate',side_effect=outcomes) as ev, \
             patch.object(PPO,'learn',side_effect=[None,None,None,rules.StopRequested()]) as learn:
            runner.run_training(self.run)
        self.assertEqual(learn.call_count,4)
        self.assertEqual(ev.call_count,5)
        state,folder=Store(self.run).load()
        p=state['progression']
        self.assertEqual(p['stage'],4)
        self.assertEqual(p['speed_levels']['4'],0)
        self.assertEqual(p['confirmations'],0)
        self.assertEqual(p['recovery_cycle'],1)
        self.assertEqual(p['learning_rate'],3e-5)
        self.assertEqual(p['recovery_strategy'],'careful recovery')
        self.assertEqual(p['best']['failure_counts'],{'table_exit':3})
        self.assertEqual(p['gate_report']['failure_counts'],{'table_exit':4})
        self.assertEqual(p['gate_report']['mechanical_counts'],dict(major=4,max_major=0,total=4,max_total=3))
        self.assertEqual(p['rail_controller_version'],1)
        self.assertFalse(p['gate_report']['passed'])
        self.assertEqual(PPO.load(folder/'champion.zip',device='cpu').num_timesteps,777)
        self.assertEqual(next(self.run.glob('before-recovery-update-*/champion.zip')).read_bytes(),self.original)

    def test_prior_best_rechecked_and_audited_before_learning(self):
        calls=[]
        def evaluate(model,settings,stage,n,seed,*a,**kwargs):
            calls.append((model.num_timesteps,stage,n,seed))
            if stage<4:return score(stage,n,n)
            self.assertEqual(stage,4)
            if model.num_timesteps!=777:return score(linkage_separation=3)
            return score(n=n,wins=7*n//8,minor_table_exit=3*n//32)
        with patch.object(runner,'evaluate',side_effect=evaluate),patch.object(PPO,'learn',side_effect=rules.StopRequested()) as learn:
            runner.run_training(self.run)
        self.assertEqual(learn.call_count,1)
        state,folder=Store(self.run).load();p=state['progression']
        self.assertEqual(state['total_steps'],54000000)
        self.assertEqual(p['stage'],5);self.assertEqual(p['gate_report']['kind'],'promoted')
        self.assertTrue(p['gate_report']['training_only']);self.assertFalse(p['passed'][-1]['strict_passed'])
        self.assertEqual([n for _,s,n,_ in calls if s==4],[32,32,32,32,32,64])
        self.assertEqual(sum(s<4 for _,s,_,_ in calls),16)
        self.assertEqual(PPO.load(folder/'champion.zip',device='cpu').num_timesteps,777)
        self.assertEqual(next(self.run.glob('before-recovery-update-*/champion.zip')).read_bytes(),self.original)
        self.assertTrue((self.run/'milestones'/'defense_slow'/'CURRENT.json').is_file())

    def test_retention_failure_schedules_practice(self):
        def evaluate(model,settings,stage,n,seed,*a,**kwargs):
            if stage==4:return score(minor_table_exit=3)
            return score(stage,n,4 if stage==1 else n)
        with patch.object(runner,'evaluate',side_effect=evaluate),patch.object(PPO,'learn',side_effect=rules.StopRequested()):
            runner.run_training(self.run)
        p=Store(self.run).load()[0]['progression']
        self.assertEqual((p['stage'],p['trained_stage'],p['rehearsal'],p['confirmations']),(4,1,1,0))
        self.assertEqual(p['gate_report']['kind'],'retention')
        self.assertIn('Wider reachable',p['gate_report']['reasons'][0])

    def test_failed_audit_is_visible_even_when_training_resumes(self):
        def evaluate(model,settings,stage,n,seed,*a,**kwargs):
            if stage<4:return score(stage,n,n)
            return score(n=n,wins=n-4,**({'invalid_physics':1} if n==64 else {'minor_table_exit':3}))
        with patch.object(runner,'evaluate',side_effect=evaluate),patch.object(PPO,'learn',side_effect=rules.StopRequested()):
            runner.run_training(self.run)
        p=json.loads((self.run/'progression_status.json').read_text())
        self.assertEqual(p['stage'],4);self.assertEqual(p['confirmations'],0)
        self.assertEqual(p['last']['episodes'],64)
        self.assertEqual(p['gate_report']['kind'],'audit')
        self.assertIn('Invalid physics',p['gate_report']['reasons'][0])
        self.assertFalse(p['gate_report']['passed'])

    def test_ordinary_audit_resumes_same_seed_before_learning(self):
        state,folder=Store(self.run).load()
        p=state['progression']
        p.update(code_hash=runner.fingerprint(),speed_levels={'4':0},best=None,confirmations=2)
        Store(self.run).save(state,{'champion':PPO.load(folder/'champion.zip',device='cpu')})
        audits=[]
        def evaluate(model,settings,stage,n,seed,*a,**kwargs):
            if n==64:
                audits.append(seed)
                if len(audits)==1:raise rules.StopRequested()
            if stage<4:return score(stage,n,n)
            return score(n=n,wins=n-4,minor_table_exit=3)
        with patch.object(runner,'evaluate',side_effect=evaluate):
            runner.run_training(self.run)
            self.assertTrue(Store(self.run).load()[0]['progression']['promotion_pending'])
            with patch.object(PPO,'learn',side_effect=rules.StopRequested()):runner.run_training(self.run)
        p=Store(self.run).load()[0]['progression']
        self.assertEqual(audits,[audits[0]]*2)
        self.assertEqual((p['stage'],p['speed_levels']['4'],p['confirmations']),(4,1,0))
        self.assertEqual(p['gate_report']['kind'],'speed_increased')

if __name__=='__main__':unittest.main(verbosity=2)
