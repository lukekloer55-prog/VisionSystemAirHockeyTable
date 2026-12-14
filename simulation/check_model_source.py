"""GPU movement checkpoint import works with no JAX installation."""
import hashlib,json,tempfile,sys
from pathlib import Path
from dataclasses import asdict
from unittest.mock import patch,MagicMock
import numpy as np
from policy_compat import PPO
from skills_env import SkillsEnv,Curriculum
from skills_controls import controls
from training_ui import TrainingController
from model_source import load_source
from train_skills import Store

def main():
 import torch
 torch.set_num_threads(1)
 with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
  root=Path(tmp);src=root/'gpu-trained';src.mkdir();env=SkillsEnv()
  model=PPO('MlpPolicy',env,n_steps=8,batch_size=8,n_epochs=1,policy_kwargs={'net_arch':[64,64]},device='cpu')
  model.learn(8);model.save(src/'latest.zip');before=(src/'latest.zip').read_bytes()
  geometry=Path(__file__).with_name('plotclock_geometry.json')
  meta=dict(schema='mjx-movement-experimental-v1',geometry_hash=hashlib.sha256(geometry.read_bytes()).hexdigest(),settings=asdict(env.settings),observation_size=36,lineage={'source_run':'previous'})
  (src/'mjx_run.json').write_text(json.dumps(meta));(src/'progress.json').write_text('{"total_steps":8}')
  state,checkpoint=load_source(src);assert state['total_steps']==8
  loaded=PPO.load(checkpoint,env=env,device='cpu');obs,_=env.reset()
  np.testing.assert_array_equal(model.predict(obs,deterministic=True)[0],loaded.predict(obs,deterministic=True)[0])
  c=TrainingController(root);ui=c.state();assert not ui['runs'];assert ui['model_sources'][0]['name']=='gpu-trained'
  request=dict(name='cpu-next',mode='movement',num_envs=1,initial_run=src.name,fast_servo=False,values={k:getattr(Curriculum(),k) for k in controls('movement')})
  fake=MagicMock();fake.poll.return_value=None
  with patch('training_ui.subprocess.Popen',return_value=fake) as launch,patch('training_ui.threading.Thread'):
   c.start(request);command=launch.call_args.args[0]
  import train_skills
  old=sys.argv
  try:
   sys.argv=command[2:]+['--rounds','1','--steps-per-round','8','--checkpoint-steps','8','--no-teach-examples']
   train_skills.main()
  finally:sys.argv=old
  result,folder=Store(root/'cpu-next').load();assert result['round']==1 and result['total_steps']>=8
  assert result['lineage'][-1]['run']=='gpu-trained'
  assert (src/'latest.zip').read_bytes()==before
  meta['geometry_hash']='wrong';(src/'mjx_run.json').write_text(json.dumps(meta))
  try:load_source(src)
  except ValueError:pass
  else:raise AssertionError('Geometry mismatch accepted')
  env.close()
 print('PASS: GPU source listing, CPU launch, preserved actions, real CPU learning/save, lineage, unchanged source and geometry guard')
if __name__=='__main__':main()
