"""Reproducible two-level full factorial training studies. Simulation only."""
import argparse,hashlib,itertools,json,os,random,shutil,subprocess,sys,time
from pathlib import Path
from dataclasses import asdict,replace
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
from skills_env import Curriculum
from skills_controls import atomic_json,controls
DEFAULT_FACTORS={'trajectory_position_cost':[.5,2.], 'shot_speed_m_s':[.8,1.5], 'shot_alignment_reward':[.5,2.]}
ALLOWED={'trajectory_enabled','trajectory_position_cost','trajectory_velocity_cost','shot_speed_m_s','shot_alignment_reward','control_speed_m_s','tactical_progress_weight','defense_cost','pursuit_cost','intercept_reward'}
CODE_FILES=('factorial_training.py','skills_env.py','tactics.py','play_sequence.py','paddle_trajectory.py','puck_avoidance.py','joint_travel.py','skills_controls.py','airhockey_env.py','mjx_movement.py','hybrid_movement.py','plotclock_geometry.json','servo_profile.py','policy_compat.py','table_demo.py','plotclock_demo.py','train_skills.py','model_source.py','command_guard.py','transfer_profile.py')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def code_digest():
 return hashlib.sha256(''.join(digest(Path(__file__).with_name(n)) for n in CODE_FILES).encode()).hexdigest()
def validate(config):
 c=dict(config);f=c.get('factors',DEFAULT_FACTORS)
 if not isinstance(f,dict) or not 1<=len(f)<=6 or not set(f)<=ALLOWED:raise ValueError('Choose 1..6 supported reward/trajectory factors')
 for k,levels in f.items():
  if not isinstance(levels,list) or len(levels)!=2 or levels[0]==levels[1]:raise ValueError('Each factor needs two distinct numeric levels')
  low,high=controls('selfplay')[k][1:3]
  if any(not isinstance(v,(int,float)) or not low<=v<=high for v in levels):raise ValueError('Factor outside allowed range: '+k)
  for v in levels:replace(Curriculum(),**{k:v}).validate()
 c['factors']={k:sorted(v) for k,v in f.items()}
 for k,default,lo,hi in [('steps',262144,128,100000000),('worlds',256,1,256),('replicates',3,1,10),('eval_episodes',10,1,100),('seed',42,0,1000000)]:
  v=c.get(k,default)
  if type(v)!=int or not lo<=v<=hi:raise ValueError(f'{k} must be an integer in {lo}..{hi}')
  c[k]=v
 if c.get('backend','gpu') not in ('cpu','gpu'):raise ValueError('Backend must be cpu or gpu')
 c['backend']=c.get('backend','gpu')
 if c['worlds']%4:raise ValueError('Use a world count divisible by four for balanced training drills')
 if c['steps']%(128*c['worlds']):raise ValueError('Training steps must be a multiple of 128 times the world count')
 return {k:c[k] for k in ('factors','steps','worlds','replicates','eval_episodes','seed','backend')}
def design(config):
 keys=list(config['factors']);rows=[]
 for bits in itertools.product((0,1),repeat=len(keys)):
  values={k:config['factors'][k][b] for k,b in zip(keys,bits)};cell=''.join(map(str,bits))
  for seed in range(config['replicates']):rows.append({'id':cell+'-s'+str(seed),'cell':cell,'values':values,'seed':config['seed']+seed})
 random.Random(config['seed']).shuffle(rows);return rows

def create(study,source,config):
 from model_source import load_source
 study=Path(study);config=validate(config)
 if study.exists():raise ValueError('Study name already exists; resume it or choose a new name')
 meta,checkpoint=load_source(source)
 study.mkdir(parents=True);shutil.copy2(checkpoint,study/'baseline.zip')
 manifest={'version':1,'config':config,'source':str(Path(source).resolve()),'source_state':meta,'baseline_hash':digest(study/'baseline.zip'),'code_hash':code_digest(),'jobs':design(config),'created':time.time()}
 atomic_json(study/'study.json',manifest);return manifest

def aggregate(study,manifest):
 import statistics
 jobs=manifest['jobs'];rows=[]
 for job in jobs:
  p=Path(study)/job['id']/'result.json'
  if p.exists():rows.append({**job,**json.loads(p.read_text())})
 ranking=[]
 for cell in sorted({j['cell'] for j in jobs}):
  group=[r for r in rows if r['cell']==cell]
  if not group:continue
  scores=[r['balanced_success'] for r in group]
  ranking.append({'cell':cell,'values':group[0]['values'],'replicates':len(group),'success_mean':statistics.mean(scores),'success_sd':statistics.stdev(scores) if len(scores)>1 else None,'success_range':[min(scores),max(scores)],'failure_mean':statistics.mean(r['failure_rate'] for r in group)})
 ranking.sort(key=lambda r:(-r['success_mean'],r['failure_mean']))
 complete=len(rows)==len(jobs);effects=[]
 if complete:
  keys=list(manifest['config']['factors'])
  for order in (1,2):
   for indices in itertools.combinations(range(len(keys)),order):
    values=[]
    for seed in sorted({r['seed'] for r in rows}):
     subset=[r for r in rows if r['seed']==seed]
     values.append(2*sum(r['balanced_success']*__import__('math').prod(1 if r['cell'][i]=='1' else -1 for i in indices) for r in subset)/len(subset))
    effects.append({'factors':[keys[i] for i in indices],'success_effect':statistics.mean(values),'seed_effect_range':[min(values),max(values)]})
 report={'completed':len(rows),'total':len(jobs),'complete':complete,'ranking':ranking,'effects':effects,'notes':['Results are held-out solo drill success rates, not training reward.','Main effects: high minus low; two-factor interactions: positive-product minus negative-product contrast.','Ranges across training seeds describe variability, not confidence intervals.','Rankings are provisional until all jobs finish; validate the best settings on additional seeds before adopting.'],'recommended_values':ranking[0]['values'] if complete and manifest['config']['replicates']>=3 and len(ranking)>1 and ranking[0]['success_mean']>ranking[1]['success_mean'] else None}
 atomic_json(Path(study)/'report.json',report);return report

class Stopped(Exception):pass

def evaluate(policy,settings,curr,episodes,stop):
 import numpy as np
 from skills_env import SkillsEnv
 from hybrid_movement import apply_proxy
 cases=[('defense',1,.5),('straight_stopped',2,1.),('straight_moving',2,0.),('bank_stopped',3,1.),('bank_moving',3,0.),('hit_angle',4,.5)]
 results=[];successes=[];failures=0
 # Evaluation guidance/rewards are fixed independently of tested factor values.
 evaluation=replace(Curriculum(),game_drill=2)
 for index,(name,drill,stationary) in enumerate(cases):
  env=SkillsEnv('game',settings,replace(evaluation,game_drill=drill,attack_stationary_fraction=stationary));apply_proxy(env)
  won=0;contacts=0;angles=[];speeds=[];intercept_errors=[];ends={}
  try:
   for n in range(episodes):
    obs,_=env.reset(seed=9000000+index*1000+n);touched=False
    for step in range(int(30/settings.control_dt)+1):
     if stop():raise Stopped()
     obs,_,term,trunc,info=env.step(policy.predict(obs,deterministic=True)[0])
     touched |= env.drill_touched
     if env.sequence[0].stage=='intercept':
      _,_,target,_=env.prediction()
      if target is not None:intercept_errors.append(float(np.linalg.norm(env.paddle(0)[0]-target)))
     if info.get('shot_angle_error_deg') is not None:angles.append(info['shot_angle_error_deg']);speeds.append(info['shot_speed_m_s'])
     if term or trunc:break
    else:info={'outcome':'evaluation_limit','is_success':False}
    outcome=info['outcome'];ends[outcome]=ends.get(outcome,0)+1;won+=int(info['is_success']);contacts+=int(touched)
    failures+=int(outcome in ('arm_failure','invalid_physics'))
   successes.append(won/episodes);results.append({'case':name,'episodes':episodes,'success_rate':won/episodes,'contact_rate':contacts/episodes,'shot_angle_error_deg':float(np.mean(angles)) if angles else None,'shot_speed_m_s':float(np.mean(speeds)) if speeds else None,'intercept_error_m':float(np.mean(intercept_errors)) if intercept_errors else None,'outcomes':ends})
  finally:env.close()
 return {'balanced_success':sum(successes)/len(successes),'failure_rate':failures/(episodes*len(cases)),'evaluation':results}

def worker(study,job_id):
 import torch
 torch.set_num_threads(1)
 from policy_compat import PPO
 from airhockey_env import Settings
 from skills_env import SkillsEnv,SCHEMA
 from stable_baselines3.common.vec_env import DummyVecEnv
 from stable_baselines3.common.callbacks import BaseCallback
 from hybrid_movement import apply_proxy
 from train_skills import Store
 study=Path(study);m=json.loads((study/'study.json').read_text());c=m['config'];job=next(j for j in m['jobs'] if j['id']==job_id)
 from importlib.metadata import version,PackageNotFoundError
 runtime={'python':sys.version,'platform':sys.platform}
 for package in ['numpy','mujoco','torch','stable-baselines3']+(['jax','jaxlib'] if c['backend']=='gpu' else []):
  try:runtime[package]=version(package)
  except PackageNotFoundError:runtime[package]='unavailable'
 if (study/'runtime.json').exists() and json.loads((study/'runtime.json').read_text())!=runtime:raise ValueError('Runtime versions changed; start a new study')
 atomic_json(study/'runtime.json',runtime)
 if m['code_hash']!=code_digest() or m['baseline_hash']!=digest(study/'baseline.zip'):raise ValueError('Code or baseline changed during the study')
 folder=study/job_id;folder.mkdir(exist_ok=True);stop=lambda:(study/'STOP').exists()
 settings=Settings(**m['source_state']['settings']);curr=replace(Curriculum(**m['source_state'].get('curriculum',{})),game_drill=2,**job['values']).validate()
 env=None
 try:
  if c['backend']=='gpu':
   from mjx_movement import MJXMovement
   env=MJXMovement(c['worlds'],'gpu',job['seed'],settings,mode='game',curriculum=curr)
  else:
   def make():
    e=SkillsEnv('game',settings,curr);apply_proxy(e);return e
   env=DummyVecEnv([make for _ in range(c['worlds'])])
  for i in range(c['worlds']):env.env_method('set_curriculum',replace(curr,game_drill=[1,2,3,4][i%4]),indices=[i])
  env.seed(job['seed'])
  policy=PPO.load(study/'baseline.zip',env=env,device='cpu',seed=job['seed'],n_steps=128,batch_size=64)
  class Progress(BaseCallback):
   def _on_step(self):
    if self.n_calls%128==0:atomic_json(study/'progress.json',{'job':job_id,'phase':'training','steps':self.num_timesteps,'budget':c['steps'],'updated':time.time()})
    return not stop()
  began=time.monotonic();policy.learn(c['steps'],reset_num_timesteps=True,callback=Progress())
  if stop() or policy.num_timesteps!=c['steps']:raise Stopped()
  state={'schema':SCHEMA,'geometry':m['source_state']['geometry'],'settings':asdict(settings),'mode':'selfplay','curriculum':asdict(curr),'total_steps':int(policy.num_timesteps),'round':1,'phase':'train_a','trained':0,'seed':job['seed'],'num_envs':1,'steps_per_round':262144,'checkpoint_steps':65536,'match_rallies':8,'experiment':job,'lineage':[*m['source_state'].get('lineage',[]),{'run':Path(m['source']).name,'mode':m['source_state']['mode'],'steps':m['source_state'].get('total_steps',0)}]}
  state['planar_proxy']=True
  Store(folder).save(state,{'champion':policy})
  env.close();env=None
  atomic_json(study/'progress.json',{'job':job_id,'phase':'evaluation','steps':policy.num_timesteps,'updated':time.time()})
  result=evaluate(policy,settings,curr,c['eval_episodes'],stop)
  result.update(actual_steps=int(policy.num_timesteps),seconds=time.monotonic()-began)
  atomic_json(folder/'result.json',result)
 except Stopped:
  print('Stopped. Incomplete job will restart from the frozen baseline on resume.',flush=True);return 2
 finally:
  if env is not None:env.close()
 return 0

def run(study):
 from train_skills import RunLock
 study=Path(study);m=json.loads((study/'study.json').read_text())
 if m['code_hash']!=code_digest() or m['baseline_hash']!=digest(study/'baseline.zip'):raise ValueError('Code or baseline changed; create a new study to avoid mixing results')
 with RunLock(study/'trainer.lock'):
  (study/'STOP').unlink(missing_ok=True)
  for job in m['jobs']:
   if (study/'STOP').exists():break
   if (study/job['id']/'result.json').exists():continue
   print('Running',job['id'],job['values'],'seed',job['seed'],flush=True)
   atomic_json(study/'progress.json',{'job':job['id'],'phase':'starting','updated':time.time()})
   result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--study',str(study),'--worker',job['id']])
   aggregate(study,m)
   if result.returncode:
    atomic_json(study/'progress.json',{'job':job['id'],'phase':'stopped' if result.returncode==2 else 'failed','exit_code':result.returncode,'updated':time.time()});return
  report=aggregate(study,m);atomic_json(study/'progress.json',{'phase':'complete' if report['complete'] else 'stopped','updated':time.time()})

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--study',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--config',type=Path);p.add_argument('--worker');p.add_argument('--report',action='store_true');a=p.parse_args()
 try:
  if a.worker:raise SystemExit(worker(a.study,a.worker))
  if a.source:create(a.study,a.source,json.loads(a.config.read_text()) if a.config else {})
  if a.report:print(json.dumps(aggregate(a.study,json.loads((a.study/'study.json').read_text())),indent=2))
  else:run(a.study)
 except (ValueError,OSError,KeyError) as e:p.error(str(e))
if __name__=='__main__':main()
