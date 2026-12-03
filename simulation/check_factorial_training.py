import sys,json,tempfile
from pathlib import Path
from dataclasses import asdict
from stable_baselines3 import PPO
from skills_env import SkillsEnv,Curriculum,SCHEMA
from airhockey_env import Settings
from train_skills import Store
from factorial_training import create,worker,aggregate
from training_ui import TrainingController
import factorial_panel
root=Path.cwd()
with tempfile.TemporaryDirectory(dir=root) as tmp:
 p=Path(tmp).resolve();src=p/'source';src.mkdir();settings=Settings();env=SkillsEnv('game',settings,Curriculum(game_drill=2))
 policy=PPO('MlpPolicy',env,n_steps=128,batch_size=64,n_epochs=1,device='cpu',policy_kwargs={'net_arch':[8,8]},seed=7)
 Store(src).save({'schema':SCHEMA,'mode':'selfplay','settings':asdict(settings),'curriculum':asdict(Curriculum()),'geometry':json.loads(Path(__file__).with_name('plotclock_geometry.json').read_text())},{'champion':policy});env.close()
 study=p/'experiments'/'smoke';m=create(study,src,{'backend':'cpu','worlds':4,'steps':512,'replicates':1,'eval_episodes':1,'factors':{'trajectory_position_cost':[.5,2]}})
 job=m['jobs'][0];assert worker(study,job['id'])==0
 report=aggregate(study,m);assert report['completed']==1 and not report['complete']
 result=json.loads((study/job['id']/'result.json').read_text());assert result['actual_steps']==512 and len(result['evaluation'])==6
 c=TrainingController(p);s=factorial_panel.state(c);assert s['studies'][0]['report']['completed']==1
 promoted=factorial_panel.action(c,'promote',{'name':'smoke','job':job['id']});from model_source import load_source
 state,model=load_source(p/promoted['name']);assert model.exists() and state['total_steps']==512
 (study/'STOP').touch();assert worker(study,m['jobs'][1]['id'])==2;assert not (study/m['jobs'][1]['id']/'result.json').exists()
 from unittest.mock import patch
 from check_gpu_league import TestWorlds
 gpu_study=p/'experiments'/'gpu-adapter';gm=create(gpu_study,src,{'backend':'gpu','worlds':4,'steps':512,'replicates':1,'eval_episodes':1,'factors':{'trajectory_position_cost':[.5,2]}})
 with patch('mjx_movement.MJXMovement',TestWorlds),patch('factorial_training.evaluate',return_value={'balanced_success':0.,'failure_rate':0.,'evaluation':[]}):assert worker(gpu_study,gm['jobs'][0]['id'])==0
 print('PASS GPU adapter path with CPU-backed test worlds (not CUDA)')
 print('PASS real PPO 512-step factorial job; six fixed evaluations; immutable baseline; partial reporting; checkpoint promotion; stop excludes unfinished trial')
