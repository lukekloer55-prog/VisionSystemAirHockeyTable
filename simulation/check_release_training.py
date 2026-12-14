"""Release regressions: independent promotion, cancellation, balanced evaluation and transfer."""
import tempfile,unittest,json,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from check_progression import result
import progression as rules
import train_progression as runner


class TrainingRelease(unittest.TestCase):
    def test_reward_suggestion_minimum_cannot_bypass_twenty_percent_bound(self):
        analysis={'suggestions':[{'field':'braking_cost','minimum':100,'factor':100,'reason':'overshoot'}]}
        change=rules.proposal(analysis,{},[])
        self.assertEqual(change['new'],2.4)
        self.assertLessEqual(change['new'],change['old']*1.2)

    def test_demonstrated_readiness_uses_new_seeds_and_retention(self):
        calls=[];config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128})
        def assess(policy,settings,stage,episodes,seed,stop,progress):
            calls.append((stage,episodes,seed));return result(stage)
        passed,checks=runner.verify_demonstrated_readiness(None,None,2,config,assess,lambda:False,lambda **kw:None,20000000)
        self.assertTrue(passed);self.assertEqual(len(checks),4)
        self.assertEqual([n for s,n,_ in calls if s==2],[32,32,32,64])
        self.assertEqual(len(set(seed for _,_,seed in calls)),len(calls))
        self.assertTrue(all(seed>=20000000 for _,_,seed in calls))
        self.assertEqual([s for s,_,_ in calls].count(0),4)
        def bad_previous(policy,settings,stage,*args):return result(stage,0. if stage==0 else .96)
        passed,checks=runner.verify_demonstrated_readiness(None,None,2,config,bad_previous,lambda:False,lambda **kw:None,20000000)
        self.assertFalse(passed);self.assertEqual(len(checks),1)
        with self.assertRaises(rules.StopRequested):
            runner.verify_demonstrated_readiness(None,None,0,config,assess,lambda:True,lambda **kw:None,20000000)

    def test_demonstrations_promote_without_extra_ppo_and_resume_audit(self):
        from policy_compat import PPO
        from train_skills import Store
        import skill_demonstrations
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run';calls=[]
            config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128,'adaptive_speed':False,'confirmations':2})
            def assess(*args,**kw):
                calls.append(args[4])
                return result(success=0. if len(calls)==1 else .96)
            def fit(policy,*args,**kw):return policy,{'samples':1,'steps':1}
            def interrupted(*args,**kw):raise rules.StopRequested()
            with patch.object(runner,'evaluate',side_effect=assess),patch.object(skill_demonstrations,'fit_skills',side_effect=fit),patch.object(runner,'verify_demonstrated_readiness',side_effect=interrupted),patch.object(PPO,'learn',side_effect=AssertionError('Passing demos must be audited before more PPO')):
                runner.run_training(run,config)
            state,_=Store(run).load()
            self.assertEqual(state['total_steps'],0);self.assertIsNotNone(state['progression']['readiness_pending'])
            class Child:
                returncode=0
                def __init__(self,*a,**kw):pass
                def poll(self):return 0
            with patch.object(runner,'STAGES',rules.STAGES[:1]),patch.object(runner,'evaluate',return_value=result()),patch.object(PPO,'learn',side_effect=AssertionError('Resume must finish pending audit before PPO')),patch.object(runner.subprocess,'Popen',Child):
                runner.run_training(run)
            state,folder=Store(run).load()
            self.assertEqual(state['progression']['stage'],1)
            self.assertEqual(state['total_steps'],0)
            self.assertTrue((run/'milestones'/'nearby'/'CURRENT.json').exists())
            self.assertTrue(any(x['kind']=='demonstration_readiness_passed' for x in state['progression']['history']))

    def test_mjx_evaluation_balances_odd_worker_counts(self):
        from train_gpu_league import evaluate
        class Policy:
            def __init__(self,value):self.value=value
            def predict(self,obs,deterministic=True):return np.full((len(obs),2),self.value),None
        class Arena:
            def __init__(self,count):
                self.num_envs=count;self.roles=[];self.seeds=[]
                self.envs=[SimpleNamespace(evaluation=False,curriculum=SimpleNamespace(rally_seconds=.02),settings=SimpleNamespace(control_dt=.02)) for _ in range(count)]
            def reset(self):self.seeds.extend(self._seeds);return np.zeros((self.num_envs,36))
            def step(self,actions):
                self.roles.extend(actions[:,0].tolist())
                return self.reset_obs(),np.zeros(self.num_envs),np.ones(self.num_envs,bool),[{'winner':0,'outcome':'goal'} for _ in self.envs]
            def reset_obs(self):return np.zeros((self.num_envs,36))
        for count in (1,3):
            env=Arena(count);out=evaluate(env,Policy(0),Policy(1),100,6,lambda:False)
            self.assertEqual(out['scores'],[3,3]);self.assertEqual(env.roles,[0,1,0,1,0,1])
            self.assertEqual(env.seeds,[100,100,101,101,102,102])
            self.assertTrue(all(not e.evaluation for e in env.envs))

    def test_import_preserves_proxy_and_worker_physics(self):
        from model_source import uses_planar_proxy
        from train_league import make_env
        from dataclasses import asdict
        from airhockey_env import Settings
        from skills_env import Curriculum
        import mujoco
        self.assertTrue(uses_planar_proxy({'backend':'mjx-league-v1'}))
        self.assertTrue(uses_planar_proxy({'planar_proxy':True}))
        self.assertFalse(uses_planar_proxy({}))
        env=make_env(asdict(Settings()),asdict(Curriculum()),[],False,True)
        try:self.assertEqual(env.unwrapped.model.geom('paddle').type,mujoco.mjtGeom.mjGEOM_SPHERE)
        finally:env.close()

    def test_malformed_reward_request_is_quarantined_and_training_can_continue(self):
        from skills_controls import apply_pending,read_pending_values,controls,atomic_json
        from skills_env import SkillsEnv,Curriculum
        from dataclasses import asdict
        from train_skills import Store
        env=SkillsEnv('movement')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                run=Path(tmp);store=Store(run)
                state={'mode':'movement','phase':'train_a','trained':0,'total_steps':0,'round':0,'curriculum':asdict(env.curriculum)}
                for bad in ('{broken','[]','null'):
                    (run/'pending_rewards.json').write_text(bad)
                    apply_pending(env,state,{},store)
                    self.assertEqual(state['reward_update']['status'],'rejected')
                    self.assertFalse((run/'applying_rewards.json').exists())
                    self.assertEqual((run/'rejected_rewards.json').read_text(),bad)
                    self.assertIsNone(apply_pending(env,state,{},store))
                values={k:getattr(Curriculum(),k) for k in controls('movement')};values['time_cost']=1.5
                atomic_json(run/'pending_rewards.json',{'revision':'valid','values':values})
                apply_pending(env,state,{},store)
                self.assertEqual(env.curriculum.time_cost,1.5)
                (run/'pending_rewards.json').write_text('[]')
                self.assertIsNone(read_pending_values(run/'pending_rewards.json','movement'))
                self.assertFalse((run/'pending_rewards.json').exists())
        finally:env.close()

    def test_gpu_movement_commits_and_resumes_authoritative_snapshot(self):
        from stable_baselines3.common.vec_env import DummyVecEnv
        from policy_compat import PPO
        from skills_env import SkillsEnv,Curriculum,SCHEMA
        from airhockey_env import Settings
        from dataclasses import asdict
        from train_skills import Store
        from model_source import load_source
        import train_mjx_movement,mjx_movement
        class FakeGPU(DummyVecEnv):
            def __init__(self,count,device,seed,settings):
                super().__init__([lambda:SkillsEnv('movement',settings) for _ in range(count)])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source';source.mkdir();run=root/'new'
            settings=Settings(paddle_mass_kg=.21)
            env=SkillsEnv('movement',settings)
            try:
                p=PPO('MlpPolicy',env,n_steps=2,batch_size=2,n_epochs=1,device='cpu',policy_kwargs={'net_arch':[8,8]})
                geometry=json.loads(Path(runner.__file__).with_name('plotclock_geometry.json').read_text())
                Store(source).save({'schema':SCHEMA,'mode':'movement','settings':asdict(settings),'curriculum':asdict(Curriculum()),'geometry':geometry},{'champion':p})
            finally:env.close()
            cmd=['train_mjx_movement','--run-dir',str(run),'--num-envs','2','--steps','4','--no-teach-examples']
            with patch.object(mjx_movement,'MJXMovement',FakeGPU),patch.object(sys,'argv',cmd+['--initial-run',str(source)]):train_mjx_movement.main()
            state,model=load_source(run)
            self.assertEqual(state['total_steps'],4);self.assertEqual(model.parent,Store(run).load()[1])
            self.assertTrue(state['planar_proxy'])
            # Simulate stale nontransactional viewer metadata after interruption.
            meta=dict(state);meta['settings']=dict(meta['settings']);meta['settings']['paddle_mass_kg']=.3
            (run/'mjx_run.json').write_text(json.dumps(meta))
            (run/'curriculum.json').write_text(json.dumps(asdict(Curriculum(target_tolerance_m=.03))))
            with patch.object(mjx_movement,'MJXMovement',FakeGPU),patch.object(sys,'argv',cmd+['--resume']):train_mjx_movement.main()
            state,model=load_source(run)
            self.assertEqual(state['total_steps'],8)
            self.assertEqual(state['settings']['paddle_mass_kg'],.21)
            self.assertEqual(state['curriculum']['target_tolerance_m'],Curriculum().target_tolerance_m)

    def test_checkpoint_metadata_validation(self):
        from train_skills import Store
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);store=Store(root)
            for pointer in ([],{'snapshot':None},{'snapshot':7},{'snapshot':'..'},{'snapshot':'../elsewhere'},{'snapshot':'nested\\folder'}):
                (root/'CURRENT.json').write_text(json.dumps(pointer))
                with self.assertRaises(ValueError):store.load()
            folder=root/'snapshot';folder.mkdir();(root/'CURRENT.json').write_text(json.dumps({'snapshot':'snapshot'}))
            for state in ([],None,7):
                (folder/'state.json').write_text(json.dumps(state))
                with self.assertRaises(ValueError):store.load()


if __name__=='__main__':unittest.main()
