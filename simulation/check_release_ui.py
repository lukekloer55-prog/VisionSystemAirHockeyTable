"""Regression checks for frozen replay, coherent exports and solo replay."""
from dataclasses import asdict
import io,json,tempfile,unittest,urllib.request,zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from training_ui import TrainingController,Dashboard
from train_skills import Store,RunLock
from skills_env import SkillsEnv,Curriculum,SCHEMA
from airhockey_env import Settings
import progression_panel,gpu_panel
from progression import DEFAULTS
from watch_skills import replay_step


class Model:
    def __init__(self,value=b'first'):self.value=value
    def save(self,path):Path(path).write_bytes(self.value)


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.controller=TrainingController(self.root)
        self.run=self.root/'run';self.run.mkdir();self.store=Store(self.run)
        self.state={'schema':SCHEMA,'mode':'movement','settings':asdict(Settings()),
                    'curriculum':asdict(Curriculum()),'total_steps':123}
        self.folder=self.store.save(self.state,{'champion':Model()})

    def test_frozen_copy_keeps_selected_generation_when_current_changes(self):
        dest=self.root/'copy';dest.mkdir()
        def advancing_snapshot(path):
            selected=self.store.load()
            self.store.save({**self.state,'total_steps':999},{'champion':Model(b'second')})
            return selected
        with patch.object(self.controller,'snapshot',side_effect=advancing_snapshot):
            self.controller.copy_snapshot(self.run,dest)
        state,folder=Store(dest).load()
        self.assertEqual(state['total_steps'],123)
        self.assertEqual((folder/'champion.zip').read_bytes(),b'first')

    def test_gpu_export_aliases_match_captured_snapshot(self):
        (self.run/'mjx_run.json').write_text('{"total_steps":999}')
        (self.run/'latest.zip').write_bytes(b'uncommitted')
        with zipfile.ZipFile(io.BytesIO(gpu_panel.export(self.controller,'run'))) as z:
            current=json.loads(z.read('run/CURRENT.json'))
            base='run/'+current['snapshot']+'/'
            state=json.loads(z.read(base+'state.json'))
            self.assertEqual(z.read('run/latest.zip'),z.read(base+'champion.zip'))
            self.assertEqual(json.loads(z.read('run/mjx_run.json')),state)
            self.assertEqual(state['total_steps'],123)
            self.assertIsNone(z.testzip())

    def test_legacy_gpu_live_export_requires_stop(self):
        old=self.root/'old';old.mkdir()
        (old/'mjx_run.json').write_text('{}');(old/'latest.zip').write_bytes(b'old')
        with patch.object(self.controller,'running',return_value=True):
            with self.assertRaisesRegex(ValueError,'Stop and save'):
                gpu_panel.export(self.controller,'old')

    def test_corrupt_progression_does_not_hide_good_run(self):
        (self.run/'progression.json').write_text(json.dumps({'config':DEFAULTS}))
        for name,content in [('broken','{'),('bad_config','{"config":[]}')]:
            path=self.root/name;path.mkdir();(path/'progression.json').write_text(content)
        result=progression_panel.state(self.controller);rows=result['runs']
        self.assertIn('run',[row['name'] for row in rows])
        self.assertEqual(len(result['errors']),2)

    def test_external_experiment_blocks_another_trainer(self):
        studies=self.root/'experiments';study=studies/'sample';study.mkdir(parents=True)
        (study/'study.json').write_text('{}')
        with RunLock(study/'trainer.lock'):
            self.assertTrue(self.controller.running(studies))
        self.assertFalse(self.controller.running(studies))

    def test_solo_replay_never_accesses_nonexistent_opponent(self):
        class Policy:
            def predict(self,obs,deterministic=True):return np.zeros(2),None
        class MissingOpponent:
            def predict(self,*a,**kw):raise AssertionError('A solo drill has no opponent')
        env=SkillsEnv('game',curriculum=Curriculum(game_drill=1));self.addCleanup(env.close)
        env.reset(seed=12)
        observation,*_=replay_step(env,Policy(),MissingOpponent())
        self.assertEqual(observation.shape,(36,));self.assertTrue(np.isfinite(observation).all())

    def test_pages_and_shared_script_over_real_http(self):
        dashboard=Dashboard(self.controller);self.addCleanup(dashboard.close)
        for route in ('/','/gpu','/progression','/operations','/experiments'):
            with urllib.request.urlopen(dashboard.url+route,timeout=5) as response:
                self.assertIn(b'/panel_requests.js',response.read())
        with urllib.request.urlopen(dashboard.url+'/panel_requests.js',timeout=5) as response:
            self.assertIn('text/javascript',response.headers['Content-Type'])
            self.assertIn(b'AbortController',response.read())


if __name__=='__main__':unittest.main()
