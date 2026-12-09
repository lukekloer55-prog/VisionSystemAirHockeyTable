"""Continuous recovery, real process restart, explicit STOP, service contracts."""
import io,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import progression as rules
import train_progression as runner
import progression_supervisor as supervisor
from check_progression import result
from train_skills import Store
from training_service import unit_text

class Tests(unittest.TestCase):
    def test_profiles_are_bounded_and_repeatable(self):
        self.assertTrue(rules.validate_config({})['continuous'])
        with self.assertRaises(ValueError):rules.validate_config({'continuous':1})
        profiles=[rules.recovery_profile(i) for i in range(1,9)]
        self.assertEqual(profiles[:4],profiles[4:])
        self.assertTrue(all(1e-5<=p['learning_rate']<=3e-4 and 0<=p['entropy_coefficient']<=.002 for p in profiles))
        self.assertEqual(rules.recovery_profile(2,True)['entropy_coefficient'],0)

    def test_plateau_recovers_without_promotion_or_weight_loss(self):
        from policy_compat import PPO
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run';calls=[]
            config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128,
                 'max_stage_blocks':4,'plateau_blocks':4,'auto_rewards':False,'movement_demonstrations':False})
            def evaluate(policy,*a,**kw):
                calls.append(policy.lr_schedule(1.))
                if len(calls)==6:(run/'STOP').touch()
                return result(success=.25)
            with patch.object(runner,'evaluate',side_effect=evaluate):runner.run_training(run,config)
            s,folder=Store(run).load();p=s['progression']
            self.assertEqual(len(calls),6);self.assertEqual(s['total_steps'],768)
            self.assertEqual(p['stage'],0);self.assertEqual(p['recovery_cycle'],1)
            self.assertEqual(calls[4],1e-4);self.assertEqual(p['phase'],'stopped')
            best=PPO.load(folder/'best.zip',device='cpu')
            self.assertEqual(best.num_timesteps,128)
            self.assertTrue(any(e['kind']=='automatic_recovery' for e in p['history']))

    def test_mechanical_recovery_and_resume_stop_latch(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run';count=[0]
            config=rules.validate_config({'backend':'cpu','worlds':1,'block_steps':128,'auto_rewards':False,'movement_demonstrations':False})
            def evaluate(*a,**kw):
                count[0]+=1
                if count[0]==4:(run/'STOP').touch()
                return result(success=0)|{'failure_rate':.5}
            with patch.object(runner,'evaluate',side_effect=evaluate):runner.run_training(run,config)
            s,_=Store(run).load()
            self.assertEqual(s['progression']['recovery_strategy'],'careful recovery')
            self.assertEqual(s['progression']['learning_rate'],3e-5)
            pointer=(run/'CURRENT.json').read_bytes()
            runner.run_training(run,respect_stop=True)
            self.assertEqual((run/'CURRENT.json').read_bytes(),pointer)
            self.assertTrue((run/'STOP').exists())

    def test_real_supervisor_crash_retry_then_explicit_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'run';run.mkdir()
            (run/'progression.json').write_text(json.dumps({'config':rules.DEFAULTS}))
            worker=Path(temp)/'worker.py'
            worker.write_text("import sys\nfrom pathlib import Path\np=Path(sys.argv[1]);f=p/'attempts';n=int(f.read_text())+1 if f.exists() else 1;f.write_text(str(n))\nif n==2:(p/'STOP').touch()\nprint('worker',n,flush=True)\nraise SystemExit(1 if n==1 else 0)\n")
            with patch.object(supervisor,'child_command',return_value=[sys.executable,str(worker),str(run)]),patch.object(supervisor,'retry_delay',return_value=0):
                supervisor.supervise(run)
            self.assertEqual((run/'attempts').read_text(),'2')
            self.assertEqual(json.loads((run/'supervisor_status.json').read_text())['phase'],'stopped')
            supervisor.supervise(run)
            self.assertEqual((run/'attempts').read_text(),'2')

    def test_service_launches_supervisor_without_wrong_flags(self):
        s=unit_text('/sim/.venv-mjx/bin/python','/sim/progression_supervisor.py','/sim','progression','/sim/runs/run',True)
        self.assertIn('Type=simple',s);self.assertIn('progression_supervisor.py',s)
        self.assertNotIn('"--resume"',s);self.assertNotIn('"--mode"',s)
        self.assertIn('ExecCondition=/usr/bin/test ! -e',s)
        self.assertIn('Restart=on-failure',s)
        self.assertEqual([supervisor.retry_delay(x) for x in (1,2,3,4,5,99)],[30,60,120,240,300,300])

    def test_spawn_failure_retries_and_stop_cancels(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);(run/'progression.json').write_text(json.dumps({'config':rules.DEFAULTS}))
            count=[0]
            def fail(*a,**kw):
                count[0]+=1
                if count[0]==2:(run/'STOP').touch()
                raise OSError('temporary process resource shortage')
            with patch.object(supervisor.subprocess,'Popen',side_effect=fail),patch.object(supervisor,'retry_delay',return_value=0):
                supervisor.supervise(run)
            self.assertEqual(count[0],2)

    def test_stalled_process_is_terminated_and_retried(self):
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);(run/'progression.json').write_text(json.dumps({'config':rules.DEFAULTS}))
            processes=[];clock=[0]
            def now():clock[0]+=10000;return clock[0]
            class Process:
                def __init__(self,*a,**kw):
                    self.returncode=None;self.stdout=io.BytesIO();self.pid=123;self.terminated=False
                    processes.append(self)
                    if len(processes)==2:(run/'STOP').touch()
                def poll(self):return self.returncode
                def terminate(self):self.terminated=True;self.returncode=-15
                def wait(self,timeout=None):
                    if self.returncode is None:self.returncode=0
                    return self.returncode
            with patch.object(supervisor.subprocess,'Popen',Process),patch.object(supervisor.time,'time',side_effect=now),patch.object(supervisor,'retry_delay',return_value=0):
                supervisor.supervise(run,stall_seconds=60)
            self.assertEqual(len(processes),2);self.assertTrue(processes[0].terminated)

    def test_known_linux_release_migrates_without_weakening_runtime_checks(self):
        s={'geometry':{},'schema':'schema','progression':{'runtime':{},'code_hash':runner.KNOWN_LF_SOURCES[2]}}
        self.assertTrue(runner.validate_resume(s,{},'schema','current',{}))
        with self.assertRaises(ValueError):runner.validate_resume(s,{},'changed','current',{})

    def test_shutdown_signal_allows_next_boot_but_stops_child(self):
        import signal
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp);(run/'progression.json').write_text(json.dumps({'config':rules.DEFAULTS}))
            processes=[]
            class Process:
                def __init__(self,*a,**kw):
                    self.returncode=None;self.stdout=io.BytesIO();self.pid=123;self.signaled=False
                    processes.append(self)
                def poll(self):
                    if not self.signaled:
                        self.signaled=True;signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
                    return self.returncode
                def terminate(self):self.returncode=-15
                def wait(self,timeout=None):return self.returncode
            with patch.object(supervisor.subprocess,'Popen',Process):supervisor.supervise(run)
            self.assertEqual(processes[0].returncode,-15)
            self.assertFalse((run/'STOP').exists())
            text=unit_text('/python','/supervisor','/sim','progression',str(run))
            self.assertIn('KillMode=mixed',text)

    def test_progression_service_dashboard_routing(self):
        import operations_panel as op
        from types import SimpleNamespace
        import threading
        with tempfile.TemporaryDirectory() as temp:
            run=Path(temp)/'saved';run.mkdir();(run/'progression.json').write_text('{}');(run/'STOP').touch()
            c=SimpleNamespace(root=Path(temp),code=Path(temp),lock=threading.RLock(),path=lambda n:run,
                              running=lambda p:False,snapshot=lambda p:({'mode':'movement'},None))
            with patch.object(op.sys,'platform','linux'),patch.object(op,'command',side_effect=['inactive']*4+['Started']) as command:
                self.assertEqual(op.action(c,'start',{'name':'saved'})['message'],'Started')
                args=command.call_args.args[0];self.assertEqual(args[args.index('--mode')+1],'progression')

if __name__=='__main__':unittest.main()
