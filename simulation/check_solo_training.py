import tempfile,json,sys
from pathlib import Path
from unittest.mock import patch
from dataclasses import asdict
from stable_baselines3 import PPO
from skills_env import SkillsEnv,Curriculum,SCHEMA
from airhockey_env import Settings
from train_skills import Store
from check_gpu_league import TestWorlds
import train_gpu_league
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);src=root/'source';src.mkdir();settings=Settings();curr=Curriculum(game_drill=1,rally_seconds=.1)
 e=SkillsEnv('movement',settings);policy=PPO('MlpPolicy',e,n_steps=2,batch_size=4,n_epochs=1,device='cpu',policy_kwargs={'net_arch':[8,8]})
 Store(src).save({'schema':SCHEMA,'mode':'movement','settings':asdict(settings),'geometry':json.loads(Path(__file__).with_name('plotclock_geometry.json').read_text())},{'champion':policy})
 config=root/'curr.json';config.write_text(json.dumps(asdict(curr)));run=root/'solo'
 args=['train_gpu_league.py','--run-dir',str(run),'--mode','selfplay','--num-envs','2','--steps-per-round','4','--rounds','1','--no-teach-examples']
 with patch('mjx_movement.MJXMovement',TestWorlds),patch.object(sys,'argv',args+['--initial-run',str(src),'--curriculum',str(config)]):train_gpu_league.main()
 first,_=Store(run).load();assert first['round']==1 and first['phase']=='train' and not first['evaluation'];assert 'last_league' not in first
 with patch('mjx_movement.MJXMovement',TestWorlds),patch.object(sys,'argv',args+['--resume']):train_gpu_league.main()
 second,_=Store(run).load();assert second['round']==2 and second['total_steps']>first['total_steps'];e.close()
 print('PASS solo GPU coordinator: one learner, no matches, checkpoint and resume (CPU-backed physics)')
