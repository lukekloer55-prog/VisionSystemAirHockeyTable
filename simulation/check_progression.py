"""Decision, validation, checkpoint and real CPU learning checks for progression."""
import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import progression as rules
import train_progression as runner

def result(stage=0,success=.96):
    return dict(stage=stage,episodes=32,seed=8000000,success_rate=success,failure_rate=0.,guard_fraction=.01,
                overshoot_p90=0.,successful_time_fraction=.3,outcomes={'target_reached':32},measurements=[])

class Decisions(unittest.TestCase):
    def test_config(self):
        self.assertEqual(rules.validate_config({})['worlds'],256)
        for c in ({'worlds':True},{'eval_episodes':1},{'worlds':3},{'backend':'cpu','worlds':256},{'auto_rewards':1},{'unknown':4}):
            with self.assertRaises(ValueError):rules.validate_config(c)
    def test_fixed_gates(self):
        self.assertFalse(rules.gates(0,result()))
        for field,value in [('success_rate',.2),('failure_rate',.1),('guard_fraction',.6),('overshoot_p90',4),('successful_time_fraction',.95)]:
            self.assertTrue(rules.gates(0,result()|{field:value}))
        self.assertTrue(rules.regressed(result(),result(success=.5)))
    def test_bounded_reward_changes(self):
        a={'suggestions':[{'field':'braking_cost','factor':100,'minimum':0,'reason':'overshoot'}]}
        c=rules.proposal(a,{},[]);self.assertEqual(c['new'],2.4)
        self.assertIsNone(rules.proposal(a,{},[c['id']]))
        self.assertIsNone(rules.proposal(a,{'braking_cost':8},[]))
        self.assertIsNone(rules.proposal({'suggestions':[{'field':'goal_reward','factor':2}]},{},[]))
    def test_stage_contracts(self):
        from airhockey_env import Settings
        for index,_ in enumerate(rules.STAGES):
            env=runner.cpu_world(rules.STAGES[index][2],Settings(),rules.curriculum(index))
            try:
                obs,_=env.reset(seed=42);self.assertEqual(obs.shape,(36,))
                self.assertTrue(np.isfinite(obs).all());env.step(np.zeros(2))
            finally:env.close()
    def test_evaluation_stop(self):
        from airhockey_env import Settings
        with self.assertRaises(runner.StopRequested):runner.evaluate(None,Settings(),0,32,123,lambda:True)
    def test_gpu_backend_contract(self):
        import types
        from unittest.mock import MagicMock
        from airhockey_env import Settings
        fake=MagicMock();fake.num_envs=4
        ctor=MagicMock(return_value=fake)
        with patch.dict('sys.modules',{'mjx_movement':types.SimpleNamespace(MJXMovement=ctor)}):
            env=runner.make_env(6,Settings(),{}, {'backend':'gpu','worlds':4,'cpu_worlds':0},42)
        self.assertIs(env,fake);self.assertEqual(ctor.call_args.args[:2],(4,'gpu'))
        self.assertEqual(fake.env_method.call_count,4);fake.seed.assert_called_once_with(42)
    def test_real_evaluation(self):
        from airhockey_env import Settings
        class Policy:
            def predict(self,obs,deterministic=True):return np.zeros(2),None
        r=runner.evaluate(Policy(),Settings(),0,2,8123456,lambda:False)
        self.assertEqual(r['episodes'],2);self.assertTrue(0<=r['failure_rate']<=1)
        self.assertEqual(sum(r['outcomes'].values()),2)
    def test_cpu_training_stop_resume(self):
        from train_skills import Store
        from model_source import load_source
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'new';calls=[]
            def evaluation(*args,**kwargs):
                calls.append(1);(run/'STOP').touch();return result(success=.2)
            config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128})
            with patch.object(runner,'evaluate',side_effect=evaluation):runner.run_training(run,config)
            state,folder=Store(run).load();self.assertEqual(state['total_steps'],128)
            self.assertEqual(state['progression']['phase'],'stopped');self.assertEqual(state['progression']['stage'],0)
            source,model=load_source(run);self.assertTrue(model.is_file());self.assertEqual(source['schema'],state['schema'])
            with patch.object(runner,'evaluate',side_effect=evaluation):runner.run_training(run)
            state,_=Store(run).load();self.assertEqual(state['total_steps'],256)
            self.assertEqual(len(calls),2);self.assertLessEqual(len(list(run.glob('snapshot-*'))),3)
    def test_promotions_and_handoff(self):
        from train_skills import Store
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'new';config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128,'confirmations':2})
            def evaluation(policy,settings,index,*args,**kw):return result(index)
            class Child:
                returncode=0
                def __init__(self,cmd,**kw):
                    self.cmd=cmd
                    assert '--initial-run' in cmd and '--planar-proxy' in cmd
                def poll(self):return 0
            with patch.object(runner,'STAGES',rules.STAGES[:2]),patch.object(runner,'evaluate',side_effect=evaluation),patch.object(runner.subprocess,'Popen',Child):
                runner.run_training(run,config)
            state,_=Store(run).load();p=state['progression'];self.assertEqual(p['stage'],2);self.assertEqual(len(p['passed']),2)
            self.assertTrue((run/'milestones'/'nearby'/'CURRENT.json').exists());self.assertTrue(p['selfplay_run'].endswith('-selfplay'))
    def test_regression_restores_checkpoint(self):
        from train_skills import Store
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'new';config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128,'max_stage_blocks':4,'plateau_blocks':4})
            calls=[0]
            def evaluate(*args,**kw):
                calls[0]+=1
                if calls[0]==2:(run/'STOP').touch()
                return result(success=.5 if calls[0]==1 else 0.)
            with patch.object(runner,'evaluate',side_effect=evaluate):runner.run_training(run,config)
            s,folder=Store(run).load();self.assertTrue(any(e['kind']=='policy_rollback' for e in s['progression']['history']))
            from policy_compat import PPO
            self.assertEqual(PPO.load(folder/'champion.zip').num_timesteps,128)
            self.assertEqual(s['total_steps'],256)
    def test_reward_trial_rollback_and_budget(self):
        from train_skills import Store
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'new';config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128,'max_stage_blocks':4,'plateau_blocks':4})
            count=[0]
            def evaluate(*args,**kw):
                count[0]+=1
                if count[0]==2:(run/'STOP').touch()
                return result(success=.5 if count[0]==1 else 0.)
            advice={'suggestions':[{'field':'braking_cost','factor':1.2,'reason':'test controlled overshoot'}]}
            with patch.object(runner,'evaluate',side_effect=evaluate),patch('training_analysis.analyze',return_value=advice):runner.run_training(run,config)
            s,folder=Store(run).load();p=s['progression']
            self.assertTrue(any(e['kind']=='reward_rollback' for e in p['history']));self.assertNotIn('braking_cost',p['weights'])
            self.assertIn('braking_cost:2.4',p['rejected']);self.assertIsNone(p['trial'])
            from policy_compat import PPO
            self.assertEqual(PPO.load(folder/'champion.zip').num_timesteps,128)
    def test_retention_requires_rehearsal(self):
        from train_skills import Store
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'new';config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128,'confirmations':2})
            count=[0]
            def evaluate(policy,settings,stage,*args,**kw):
                count[0]+=1
                # Two checks and audit promote stage 0. Stage 1 passes, retention fails.
                if count[0]==5:(run/'STOP').touch();return result(0,0.)
                return result(stage)
            with patch.object(runner,'evaluate',side_effect=evaluate):runner.run_training(run,config)
            s,_=Store(run).load();self.assertEqual(s['progression']['stage'],1)
            self.assertEqual(s['progression']['rehearsal'],0);self.assertEqual(s['progression']['confirmations'],0)
    def test_mechanical_failures_stop_without_promotion(self):
        from train_skills import Store
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'new';config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128})
            with patch.object(runner,'evaluate',return_value=result(success=0.)|{'failure_rate':.5}):runner.run_training(run,config)
            s,_=Store(run).load();self.assertEqual(s['progression']['phase'],'needs_attention')
            self.assertEqual(s['progression']['stage_blocks'],3);self.assertEqual(s['progression']['stage'],0)
    def test_panel_guards_and_routes(self):
        import io
        from unittest.mock import MagicMock
        from training_ui import TrainingController,Dashboard
        import progression_panel
        with tempfile.TemporaryDirectory() as temp:
            c=TrainingController(Path(temp));run=c.path('example');run.mkdir()
            (run/'progression.json').write_text(json.dumps({'config':rules.DEFAULTS}))
            with self.assertRaises(ValueError):progression_panel.action(c,'start',{'name':'../escape'})
            with self.assertRaises(ValueError):c.start({'name':'example','mode':'movement'})
            progression_panel.action(c,'stop',{'name':'example'});self.assertTrue((run/'STOP').exists())
            self.assertEqual(len(progression_panel.state(c)['runs']),1)
            # Exercise real request handlers without a network connection.
            dashboard=Dashboard(c,0)
            try:
                handler=object.__new__(dashboard.server.RequestHandlerClass)
                handler.headers={'Host':'127.0.0.1:'+str(dashboard.server.server_port)};handler.path='/progression'
                captured=[];handler.send=lambda *args,**kw:captured.append(args)
                handler.do_GET();self.assertEqual(captured[-1][0],200);self.assertIn('Start fresh progression',captured[-1][1])
                handler.path='/api/progression/stop';body=json.dumps({'name':'example'}).encode()
                handler.headers['Content-Length']=str(len(body));handler.rfile=io.BytesIO(body)
                handler.do_POST();self.assertEqual(captured[-1][0],403)
                handler.headers['X-Panel-Token']=dashboard.token;handler.rfile=io.BytesIO(body)
                handler.do_POST();self.assertEqual(captured[-1][0],200)
            finally:dashboard.close()

if __name__=='__main__':unittest.main()
