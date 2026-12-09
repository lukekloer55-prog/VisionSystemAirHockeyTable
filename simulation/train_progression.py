"""Automatic, checkpointed movement-to-shot curriculum, then self-play. Simulation only."""
import argparse
from collections import Counter, deque
from dataclasses import asdict,replace
import hashlib,json,os,signal,subprocess,sys,time,threading
from pathlib import Path
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
import numpy as np
from progression import STAGES,VERSION,validate_config,curriculum,gates,quality,regressed,proposal,rollback_decision,reduce_learning_rate,recovery_profile
from skills_controls import atomic_json

class StopRequested(Exception):pass

# Exact prior release only: physics, observations and evaluation contracts are unchanged.
ROLLBACK_FIX_SOURCE='590160197ee5c46a0164e1c03d170522510d5e4c08df57bf797bbdc0e4507028'
RECOVERY_V1_SOURCE='968bb6825b020aba270e375791d52bf779a25fd90801c396746d2b28482463be'
AUDITED_SOURCE='e5f4cdbbc53e1204e29f8366211a404ef37bfeee11a5422ac8777867586b0ffc'
CONTINUOUS_SOURCE='b09dd0e4a0d3ee769d19434592534f573aa3ec5eb0d268f8289622e040a62f98'
KNOWN_LF_SOURCES=('73c08457c6176523f58bedc9fe846d7a9d7b0b461e360d970aef12e226230914',
                  '60c02676afcadcc1e431c32db829cd95878ac4fb5907479bbc76859d419aa942',
                  '2de508c483b2be436cb6eacbc05d50ee97af1361f57cba53f12d752a558b2bf6')

def apply_learning_rate(policy, rate):
    policy.learning_rate=rate
    policy.lr_schedule=lambda _:rate
    for group in policy.policy.optimizer.param_groups:group['lr']=rate

def validate_resume(state, geometry, schema, code_hash, versions):
    """Recognize only the previous release; never bypass physics/runtime checks."""
    p=state['progression']
    if state['geometry']!=geometry or state['schema']!=schema or p['runtime']!=versions:
        raise ValueError('Runtime, geometry or observation schema changed; progression cannot resume safely.')
    if p['code_hash']==code_hash:return False
    if p['code_hash'] in (ROLLBACK_FIX_SOURCE,RECOVERY_V1_SOURCE,AUDITED_SOURCE,CONTINUOUS_SOURCE,*KNOWN_LF_SOURCES):return True
    raise ValueError('Unrecognized code change. Keep this run and restore its software or import into a new manual run.')

def preserve_upgrade_snapshot(run,folder):
    """Publish the backup only after every file is copied; interrupted copies are not backups."""
    import shutil,tempfile
    backup=run/('before-recovery-update-'+hashlib.sha256((folder/'state.json').read_bytes()).hexdigest()[:12])
    if backup.exists():
        for source in folder.iterdir():
            target=backup/source.name
            if not target.is_file() or hashlib.sha256(source.read_bytes()).digest()!=hashlib.sha256(target.read_bytes()).digest():
                raise ValueError('Existing upgrade backup is incomplete or differs; preserve it and inspect before retrying.')
        return backup
    temp=Path(tempfile.mkdtemp(prefix='.upgrade-backup-',dir=run))
    try:
        shutil.copytree(folder,temp,dirs_exist_ok=True)
        for source in folder.iterdir():
            if hashlib.sha256(source.read_bytes()).digest()!=hashlib.sha256((temp/source.name).read_bytes()).digest():
                raise IOError('Upgrade backup verification failed')
        temp.rename(backup)
    finally:
        if temp.exists():shutil.rmtree(temp)
    return backup

def movement_timeout_reason(entered,slow_inside):
    if not entered:return 'never_reached_target'
    if not slow_inside:return 'reached_but_too_fast'
    return 'did_not_hold_position'

def overshoot_update(previous,error,tolerance):
    distance=float(np.linalg.norm(error))
    if distance<=tolerance:return previous,0
    crossed=previous is not None and distance<.15 and np.linalg.norm(previous)<.15 and np.dot(previous,error)<0
    return error.copy(),int(crossed)

def fingerprint():
    names=['progression.py','train_progression.py','skills_env.py','airhockey_env.py','paddle_trajectory.py',
           'play_sequence.py','command_guard.py','servo_profile.py','tactics.py','plotclock_geometry.json',
           'mjx_movement.py','hybrid_movement.py','training_analysis.py','train_skills.py','train_gpu_league.py',
           'parallel_training.py','policy_compat.py','model_source.py','transfer_profile.py','plotclock_demo.py','table_demo.py','movement_demonstrations.py']
    return hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes().replace(b'\r\n',b'\n') for n in names)).hexdigest()

def runtime():
    from importlib.metadata import version,PackageNotFoundError
    result={'python':sys.version.split()[0]}
    for n in ('numpy','mujoco','stable-baselines3','torch','jax','jaxlib'):
        try:result[n]=version(n)
        except PackageNotFoundError:result[n]=None
    return result

def make_env(stage, settings, weights, config, seed):
    curr=curriculum(stage,weights);mode=STAGES[stage][2]
    if config['backend']=='gpu':
        from mjx_movement import MJXMovement
        env=MJXMovement(config['worlds'],'gpu',seed,settings,mode=mode,curriculum=curr)
        if config['cpu_worlds']:
            from hybrid_movement import HybridMovement
            env=HybridMovement(env,config['cpu_worlds'],settings,curr,seed)
    else:
        from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv
        from functools import partial
        factories=[partial(cpu_world,mode,settings,curr) for _ in range(config['worlds'])]
        env=DummyVecEnv(factories) if len(factories)==1 else SubprocVecEnv(factories,start_method='spawn')
    if curr.game_drill==4:
        # Teach several desired outgoing directions, not a single fixed strike.
        for i in range(env.num_envs):env.env_method('set_curriculum',replace(curr,attack_angle_deg=(-45,-22.5,0,22.5,45)[(i+seed)%5]),indices=[i])
    env.seed(seed);return env

def cpu_world(mode,settings,curr):
    from skills_env import SkillsEnv
    from hybrid_movement import apply_proxy
    e=SkillsEnv(mode,settings,curr);apply_proxy(e);return e

def update_shaping(env,stage,weights):
    """Reward-only changes do not change MJX physics or require another compilation."""
    curr=curriculum(stage,weights)
    if curr.game_drill==4:
        previous=env.get_attr('curriculum')
        for i,old in enumerate(previous):
            env.env_method('set_curriculum',replace(curr,attack_angle_deg=old.attack_angle_deg),indices=[i])
    else:env.env_method('set_curriculum',curr)

def evaluate(policy,settings,stage,episodes,seed,stop,progress=lambda **kw:None):
    """CPU reference physics, fixed rewards/difficulty, unseen seeds, no learning."""
    env=cpu_world(STAGES[stage][2],settings,curriculum(stage))
    won=failed=steps=blocked=0;times=[];crossings=[];outcomes=Counter();measurements=[]
    timeout_reasons=Counter();closest_distances=[];final_distances=[]
    try:
        for n in range(episodes):
            if stop():raise StopRequested()
            if env.curriculum.game_drill==4:env.set_curriculum(replace(curriculum(stage),attack_angle_deg=(-45,-22.5,0,22.5,45)[n%5]))
            obs,_=env.reset(seed=seed+n);previous=None;cross=0;info={}
            closest=float('inf');entered=slow_inside=False
            # Defense may use a longer physical travel time than rally_seconds.
            limit=max(30.,2*2.0/max(env.curriculum.drill_min_speed_m_s,.1)+2)
            for step in range(int(limit/settings.control_dt)):
                if stop():raise StopRequested()
                obs,_,term,trunc,info=env.step(policy.predict(obs,deterministic=True)[0])
                steps+=1;blocked+=int(info.get('command_blocked',False))
                if env.mode=='movement':
                    error=env.paddle(0)[0]-env.target
                    distance=float(np.linalg.norm(error));closest=min(closest,distance)
                    inside=distance<=env.curriculum.target_tolerance_m;entered|=inside
                    slow_inside|=inside and np.linalg.norm(env.paddle(0)[1]-env.approach_velocity)<=env.curriculum.target_speed_limit_m_s
                    # A sign change within the accepted target disk is settling
                    # jitter, not another overshoot. Retain the last outside error.
                    previous,increment=overshoot_update(previous,error,env.curriculum.target_tolerance_m);cross+=increment
                if term or trunc:break
            else:info={'outcome':'evaluation_limit','is_success':False}
            success=bool(info.get('is_success'));won+=success
            failed+=int(info.get('outcome') in ('arm_failure','invalid_physics'))
            outcomes[info.get('outcome','unknown')]+=1;crossings.append(cross)
            if env.mode=='movement':
                closest_distances.append(closest);final_distances.append(float(np.linalg.norm(env.paddle(0)[0]-env.target)))
                if info.get('outcome') in ('timeout','evaluation_limit'):
                    timeout_reasons[movement_timeout_reason(entered,slow_inside)]+=1
            if success:times.append(float(env.data.time)/env.curriculum.movement_seconds)
            if info.get('episode_analysis'):measurements.append(info['episode_analysis'])
            progress(evaluation_stage=STAGES[stage][1],episode=n+1,episodes=episodes)
    finally:env.close()
    return dict(stage=stage,episodes=episodes,seed=seed,success_rate=won/episodes,failure_rate=failed/episodes,
                guard_fraction=blocked/max(steps,1),overshoot_p90=float(np.percentile(crossings,90)),
                successful_time_fraction=float(np.mean(times)) if times else 1.,outcomes=dict(outcomes),
                measurements=measurements,timeout_reasons=dict(timeout_reasons),
                mean_closest_distance_m=float(np.mean(closest_distances)) if closest_distances else None,
                mean_final_distance_m=float(np.mean(final_distances)) if final_distances else None)

def compact(result):return {k:v for k,v in result.items() if k!='measurements'}

def selfplay_command(run,config,child):
    script='train_gpu_league.py' if config['backend']=='gpu' else 'train_skills.py'
    cmd=[sys.executable,'-u',str(Path(__file__).with_name(script)),'--mode','selfplay','--run-dir',str(child),
         '--num-envs',str(config['worlds']),'--steps-per-round',str(config['block_steps'])]
    if config['backend']=='gpu':cmd+=['--cpu-envs',str(config['cpu_worlds'])]
    else:cmd+=['--planar-proxy']
    if (child/'CURRENT.json').exists():cmd+=['--resume']
    else:cmd+=['--initial-run',str(run),'--curriculum',str(run/'selfplay_curriculum.json')]
    return cmd

def child_logs(process,path):
    with process.stdout:
        for line in iter(process.stdout.readline,b''):
            if path.exists() and path.stat().st_size>10000000:os.replace(path,path.with_suffix('.previous.log'))
            with path.open('ab') as f:f.write(line)

def stop_child(process,child):
    # Repeat STOP because a child may still be initializing and clearing an old request.
    started=time.monotonic()
    while process.poll() is None:
        if child.exists():(child/'STOP').touch()
        elapsed=time.monotonic()-started
        if elapsed>90:
            if os.name!='nt':os.killpg(process.pid,signal.SIGKILL)
            else:process.kill()
            process.wait();break
        if elapsed>60:
            if os.name!='nt':os.killpg(process.pid,signal.SIGTERM)
            else:process.terminate()
        time.sleep(.5)

def run_training(run, config=None, respect_stop=False):
    import torch
    torch.set_num_threads(1)
    from policy_compat import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from airhockey_env import Settings
    from skills_env import SCHEMA
    from servo_profile import nameplate
    from train_skills import Store,RunLock
    from training_analysis import analyze
    from latest_model import remember
    from episode_diagnostics import record
    run=Path(run).resolve();halt=[False];env=None;env_key=None;child_process=None
    def stop(*_):halt[0]=True
    signal.signal(signal.SIGINT,stop);signal.signal(signal.SIGTERM,stop)
    def stopping():return halt[0] or (run/'STOP').exists()
    if config is not None:
        config=validate_config(config)
        if run.exists() and any(p.name not in ('supervisor_status.json','worker.log','worker.previous.log') for p in run.iterdir()):
            raise ValueError('New progression directory must be empty apart from supervisor diagnostics')
        run.mkdir(parents=True,exist_ok=True)
        atomic_json(run/'progression.json',{'version':VERSION,'config':config,'created':time.time()})
    manifest=json.loads((run/'progression.json').read_text())
    if manifest.get('version')!=VERSION:raise ValueError('Unsupported progression manifest version')
    config=validate_config(manifest['config'])
    geometry=json.loads(Path(__file__).with_name('plotclock_geometry.json').read_text())
    with RunLock(run/'trainer.lock'):
        if respect_stop and (run/'STOP').exists():return
        (run/'STOP').unlink(missing_ok=True)
        store=Store(run);models={};last_status=[0.]
        def publish(force=False,**extra):
            if not force and time.monotonic()-last_status[0]<2:return
            last_status[0]=time.monotonic();(run/'heartbeat').touch()
            atomic_json(run/'progression_status.json',dict(updated=time.time(),**state['progression'],total_steps=state['total_steps'],**extra))
        def save():
            import shutil
            if shutil.disk_usage(run).free<512*1024*1024:raise RuntimeError('Less than 512 MiB free; stopping to preserve checkpoints')
            active=state['progression'].get('trained_stage',0)
            state['curriculum']=asdict(curriculum(active,state['progression']['weights']))
            state['mode']='movement' if STAGES[active][2]=='movement' else 'selfplay'
            store.save(state,models);remember(run.parent,run.name);publish(True)
        def event(kind,**data):
            store.event({'kind':kind,**data});p['history']=(p['history']+[{'time':time.time(),'kind':kind,**data}])[-80:]
        def budget_reached():
            return p['mechanical_failures']>=3 or p['stage_blocks']>=config['max_stage_blocks'] or p['stale_blocks']>=config['plateau_blocks']
        def recover_or_stop(metric):
            nonlocal models
            if not config['continuous']:
                p['phase']='needs_attention';p['reason']='Bounded training attempt stopped; resume to continue.'
                event('needs_attention',result=metric);save();return False
            mechanical=p['mechanical_failures']>=3
            # Protect best weights and optimizer from aliasing with the active candidate.
            if 'best' in models:
                models['champion']=models['best'];p['weights']=p['best_weights'].copy()
            elif p['trial'] and 'rollback' in models:
                models['champion']=models['rollback'];p['weights']=p['trial']['weights'].copy()
            models.pop('rollback',None);p['trial']=None
            p['recovery_cycle']=p.get('recovery_cycle',0)+1
            profile=recovery_profile(p['recovery_cycle'],mechanical)
            p.update(learning_rate=profile['learning_rate'],entropy_coefficient=profile['entropy_coefficient'],
                     recovery_strategy=profile['name'],stage_blocks=0,stale_blocks=0,mechanical_failures=0,
                     regression_streak=0,confirmations=0,phase='recovering')
            p['reason']=f"Recovery {p['recovery_cycle']}: {profile['name']}; continuing this skill without relaxing success gates."
            event('automatic_recovery',result=metric,profile=profile,cycle=p['recovery_cycle'])
            save();_,folder=store.load();models={f.stem:PPO.load(f,device='cpu') for f in folder.glob('*.zip')}
            return True
        try:
            if (run/'CURRENT.json').exists():
                state,folder=store.load();p=state['progression']
                if validate_resume(state,geometry,SCHEMA,fingerprint(),runtime()):
                    backup=preserve_upgrade_snapshot(run,folder)
                    p['code_hash']=fingerprint()
                    event('rollback_recovery_update',backup=backup.name)
                models={f.stem:PPO.load(f,device='cpu') for f in folder.glob('*.zip')}
            else:
                settings=nameplate(Settings());settings.action_angle_rad=np.pi;settings.validate()
                state=dict(schema=SCHEMA,geometry=geometry,settings=asdict(settings),curriculum=asdict(curriculum(0)),
                           mode='movement',planar_proxy=True,total_steps=0,num_envs=config['worlds'],round=0,phase='train_a',trained=0,
                           seed=config['seed'],steps_per_round=config['block_steps'],checkpoint_steps=65536,match_rallies=8)
                p=state['progression']=dict(version=VERSION,code_hash=fingerprint(),runtime=runtime(),stage=0,phase='starting',
                    stage_blocks=0,block=0,weights={},confirmations=0,passed=[],history=[],rejected=[],trial=None,
                    best=None,last=None,stale_blocks=0,rehearsal=None,mechanical_failures=0,reason='Starting a fresh policy')
                env=make_env(0,settings,{},config,config['seed'])
                models['champion']=PPO('MlpPolicy',env,device='cpu',n_steps=128,batch_size=64,n_epochs=5,learning_rate=3e-4,
                                       seed=config['seed'],policy_kwargs={'net_arch':[64,64]})
                save();env.close();env=None
            p=state['progression'];settings=Settings(**state['settings']).validate()
            p.setdefault('learning_rate',3e-4);p.setdefault('rollback_count',0);p.setdefault('regression_streak',0)
            p.setdefault('entropy_coefficient',0.);p.setdefault('recovery_cycle',0)
            p['continuous']=config['continuous']
            # Explicit resume authorizes another bounded attempt, not weaker gates.
            if p['phase']=='needs_attention':p['stage_blocks']=0;p['stale_blocks']=0;p['mechanical_failures']=0
            while p['stage']<len(STAGES) and not stopping():
                index=p['stage'];training_stage=p['rehearsal'] if p['rehearsal'] is not None else index
                if p.get('measurement_version')!=2:
                    p['phase']='evaluation';p['reason']='Rechecking saved best with tolerance-aware overshoot measurement';publish(True)
                    if 'best' in models:
                        p['best']=compact(evaluate(models['best'],settings,index,config['eval_episodes'],8000000+index*10000,stopping,lambda **kw:publish(**kw)))
                    p['measurement_version']=2;p['confirmations']=0;save()
                if (config['continuous'] and config['movement_demonstrations'] and index==0
                        and p.get('demonstration_cycle',-1)!=p['recovery_cycle']):
                    from movement_demonstrations import clone_policy,fit_movement
                    p['phase']='demonstrations';p['reason']='Learning approach and hold from simulated examples, then correcting learner mistakes';save()
                    teacher_env=cpu_world('movement',settings,curriculum(0))
                    # The saved champion and fallback stay untouched throughout the trial.
                    candidate=clone_policy(models.get('best',models['champion']))
                    demo_seed=config['seed']+100000+p['recovery_cycle']*10000
                    def score_demo(model):
                        result=compact(evaluate(model,settings,0,32,6000000,stopping,lambda **kw:publish(**kw)))
                        return quality(result),result
                    def demo_status(**kw):
                        p.update(kw);publish()
                    try:
                        candidate,report=fit_movement(candidate,teacher_env,demo_seed,stopping,demo_status,score_demo)
                    finally:teacher_env.close()
                    measured=compact(evaluate(candidate,settings,0,config['eval_episodes'],8000000,stopping,lambda **kw:publish(**kw)))
                    accepted=(measured['failure_rate']<=.02 and measured['guard_fraction']<=.25
                              and (p['best'] is None or quality(measured)>quality(p['best'])+.005))
                    p['demonstration_cycle']=p['recovery_cycle']
                    p['demonstration_experiences']=p.get('demonstration_experiences',0)+report['steps']
                    event('demonstration_accepted' if accepted else 'demonstration_rejected',result=measured,report=report)
                    if accepted:
                        models['champion']=candidate;models['best']=clone_policy(candidate);models.pop('rollback',None)
                        p.update(best=measured,last=measured,best_weights={},weights={},trial=None,confirmations=0,
                                 stale_blocks=0,regression_streak=0,learning_rate=3e-5,entropy_coefficient=0.)
                        p['recovery_strategy']='demonstration-assisted refinement'
                        p['reason']='Demonstration candidate improved held-out movement; continuing PPO and normal promotion checks'
                    else:p['reason']='Demonstration candidate did not improve held-out movement; saved policy retained'
                    save()
                p['trained_stage']=training_stage
                p['block']+=1;p['stage_blocks']+=1;p['phase']='training';p['reason']='Collecting experience; promotion uses separate tests'
                state['mode']='movement' if STAGES[training_stage][2]=='movement' else 'selfplay'
                state['curriculum']=asdict(curriculum(training_stage,p['weights']))
                policy=models['champion'];key=(training_stage,json.dumps(p['weights'],sort_keys=True))
                apply_learning_rate(policy,p['learning_rate'])
                policy.ent_coef=p['entropy_coefficient']
                if config['continuous']:policy.target_kl=.02
                if env is None or env_key is None or env_key[0]!=training_stage:
                    if env is not None:env.close()
                    env=None;env=make_env(training_stage,settings,p['weights'],config,config['seed']+p['block']*1000);env_key=key
                else:
                    if env_key!=key:update_shaping(env,training_stage,p['weights']);env_key=key
                    env.seed(config['seed']+p['block']*1000)
                policy.set_env(env,force_reset=True);policy.set_random_seed(config['seed']+p['block']*1000)
                base=state['total_steps'];start_steps=policy.num_timesteps;began=time.monotonic();measurements=deque(maxlen=500);last_save=[began]
                class Progress(BaseCallback):
                    def _on_step(self):
                        state['total_steps']=base+self.num_timesteps-start_steps
                        record(run,self.locals)
                        for done,info in zip(self.locals.get('dones',[]),self.locals.get('infos',[])):
                            if done and info.get('episode_analysis'):measurements.append(info['episode_analysis'])
                        publish(training_stage=STAGES[training_stage][1],block_steps=self.num_timesteps-start_steps,
                                block_budget=config['block_steps'],experience_per_second=(self.num_timesteps-start_steps)/max(time.monotonic()-began,.001))
                        # Checkpoints only after completed PPO updates, never half an update.
                        return not stopping()
                    def _on_rollout_start(self):
                        if time.monotonic()-last_save[0]>60 or (run/'SAVE').exists():save();last_save[0]=time.monotonic()
                save();policy.learn(config['block_steps'],reset_num_timesteps=False,callback=Progress())
                state['total_steps']=base+policy.num_timesteps-start_steps
                record(run,{},force=True)
                p['phase']='evaluation';save()
                if stopping():raise StopRequested()
                result=evaluate(policy,settings,index,config['eval_episodes'],8000000+index*10000,stopping,lambda **kw:publish(**kw))
                metric=compact(result);old=p['best'];p['last']=metric;p['rehearsal']=None
                p['mechanical_failures']=p['mechanical_failures']+1 if metric['failure_rate']>.20 or metric['guard_fraction']>.5 else 0
                # Trial changes are evaluated against the policy that preceded them.
                trial=p['trial']
                if trial and regressed(trial['baseline'],metric):
                    models['champion']=models.pop('rollback');p['weights']=trial['weights'];p['rejected'].append(trial['change']['id'])
                    p['trial']=None;p['confirmations']=0;p['stale_blocks']+=1
                    before,after=reduce_learning_rate(p);apply_learning_rate(models['champion'],after)
                    event('reward_rollback',change=trial['change'],result=metric,learning_rate_before=before,learning_rate=after)
                    p['reason']=f'Reward trial regressed; restored checkpoint. Next learning rate {after:g} (was {before:g}).'
                    if budget_reached():
                        if not recover_or_stop(metric):return
                    save();continue
                if trial:
                    models.pop('rollback',None);p['trial']=None;event('reward_trial_retained',change=trial['change'],result=metric)
                decision=rollback_decision(p,old,metric)
                if decision=='observe':
                    p['confirmations']=0;p['stale_blocks']+=1
                    p['reason']='Moderate evaluation dip: keeping current policy for one recovery block; reward trials paused.'
                    event('regression_observed',result=metric)
                elif decision=='rollback':
                    models['champion']=models['best'];p['weights']=p['best_weights'].copy();p['confirmations']=0
                    before,after=reduce_learning_rate(p);apply_learning_rate(models['champion'],after)
                    p['stale_blocks']+=1;event('policy_rollback',result=metric,learning_rate_before=before,learning_rate=after)
                    p['reason']=f'Restored stage best; next learning rate {after:g} (was {before:g}). Success gates unchanged.'
                    # Reload separate objects: future learning must not mutate the fallback.
                    save();_,folder=store.load();models={f.stem:PPO.load(f,device='cpu') for f in folder.glob('*.zip')}
                else:
                    if old is None or quality(metric)>quality(old)+.005:
                        p['best']=metric;p['best_weights']=p['weights'].copy();p['stale_blocks']=0
                        # Save/reload isolates optimizer and weights from subsequent updates.
                        models['best']=policy;save();_,folder=store.load();models['best']=PPO.load(folder/'best.zip',device='cpu')
                    else:p['stale_blocks']+=1
                    reasons=gates(index,metric);p['reason']='; '.join(reasons) or 'Current skill passed; checking retained skills'
                    retention=[]
                    if not reasons:
                        for previous in range(index):
                            r=evaluate(policy,settings,previous,config['eval_episodes'],8000000+previous*10000,stopping,lambda **kw:publish(**kw))
                            why=gates(previous,r,retention=True);retention.append({'stage':previous,'result':compact(r),'reasons':why})
                            if why and p['rehearsal'] is None:p['rehearsal']=previous
                        if p['rehearsal'] is not None:reasons=['Earlier skill regressed; next block rehearses '+STAGES[p['rehearsal']][1]]
                    p['retention']=retention;p['confirmations']=p['confirmations']+1 if not reasons else 0
                    if reasons:p['reason']='; '.join(reasons)
                    if p['confirmations']>=config['confirmations']:
                        # A fresh seed set is used once per promotion attempt, never for reward suggestions.
                        p['phase']='promotion_audit';publish(True)
                        audit=evaluate(policy,settings,index,config['eval_episodes']*2,12000000+p['block']*10000,stopping,lambda **kw:publish(**kw))
                        reasons=gates(index,audit)
                        if not reasons:
                            milestone=run/'milestones'/STAGES[index][0];milestone.mkdir(parents=True,exist_ok=True)
                            from train_skills import Store as MilestoneStore
                            MilestoneStore(milestone).save(state,{'champion':policy})
                            p['passed'].append({'stage':index,'result':metric,'audit':compact(audit),'steps':state['total_steps']})
                            event('promoted',stage=index,audit=compact(audit));p['stage']+=1;p['stage_blocks']=0;p['confirmations']=0
                            p['best']=None;p['stale_blocks']=0;p['rejected']=[];models.pop('best',None);p['last']=None
                            p['reason']='Skill passed repeated tests and a fresh-seed audit';save();continue
                        p['confirmations']=0;p['reason']='Fresh-seed audit failed: '+'; '.join(reasons);event('audit_failed',result=compact(audit))
                    if config['auto_rewards'] and reasons and p['rehearsal'] is None and p['mechanical_failures']==0 and not p['trial'] and (not p['recovery_cycle'] or p['stage_blocks']>2):
                        analysis=analyze(list(measurements),{});change=proposal(analysis,p['weights'],p['rejected'])
                        if change:
                            p['trial']={'change':change,'weights':p['weights'].copy(),'baseline':metric}
                            p['weights'][change['field']]=change['new'];models['rollback']=policy
                            event('reward_trial_started',change=change);save();_,folder=store.load();models['rollback']=PPO.load(folder/'rollback.zip',device='cpu')
                if budget_reached():
                    if not recover_or_stop(metric):return
                save()
            if stopping():raise StopRequested()
            if env is not None:env.close();env=None
            p['phase']='selfplay';p['reason']='All solo gates passed. Continuing open-ended self-play; this is not a hardware-readiness certification.'
            child=run.with_name(run.name+'-selfplay');p['selfplay_run']=child.name
            atomic_json(run/'selfplay_curriculum.json',asdict(curriculum(len(STAGES)-1,p['weights'])) | {'game_drill':0})
            save()
            if child.exists() and not (child/'CURRENT.json').exists():raise ValueError('Incomplete self-play directory exists; inspect it before restarting')
            if (child/'STOP').exists():(child/'STOP').unlink()
            child_process=subprocess.Popen(selfplay_command(run,config,child),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                start_new_session=os.name!='nt',creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            if getattr(child_process,'stdout',None) is not None:
                threading.Thread(target=child_logs,args=(child_process,run/'selfplay.log'),daemon=True).start()
            child_started=time.time()
            while child_process.poll() is None:
                publish()
                if stopping():stop_child(child_process,child);raise StopRequested()
                activity=child_started
                for path in (child/'heartbeat',child/'CURRENT.json',run/'selfplay.log'):
                    try:activity=max(activity,path.stat().st_mtime)
                    except OSError:pass
                if time.time()-activity>1800:raise RuntimeError('Self-play stalled for 30 minutes; supervisor will retry its committed checkpoint')
                time.sleep(.5)
            if child_process.returncode:raise RuntimeError(f'Self-play exited with code {child_process.returncode}; see selfplay.log')
            if (child/'STOP').exists():(run/'STOP').touch()
            p['phase']='stopped';p['reason']='Self-play stopped; resume continues its checkpoint';save()
        except StopRequested:
            p['phase']='stopped';p['reason']='Saved. Resume continues learned weights; interrupted evaluations are repeated.';save()
        except Exception as error:
            if 'state' in locals():
                state['progression']['phase']='failed';state['progression']['reason']=str(error);publish(True)
            raise
        finally:
            if env is not None:env.close()
            if child_process is not None and child_process.poll() is None:
                stop_child(child_process,child)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--config',type=Path,help='New run only; omit to resume')
    parser.add_argument('--respect-stop',action='store_true',help='Supervisor must not clear a user STOP request')
    args=parser.parse_args()
    run_training(args.run_dir,json.loads(args.config.read_text()) if args.config else None,args.respect_stop)

if __name__=='__main__':main()
