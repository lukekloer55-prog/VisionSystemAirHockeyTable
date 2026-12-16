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

from progression import (StopRequested, classify_failure, gate_report, mechanical_checks,
                         better_candidate, needs_mechanical_recovery, improves_mechanical_blocker)

# Prior release with the same 13 drills, observation schema and physics.
REVIEWED_SOURCE='5cdf586d993ef2d6273aa2ab5bab64c88f89b104720e59d1f2cb5bf48c0b2864'
GAME_REVIEW_SOURCE='d87202c76340d0230ac8966b74034dc2dd7153fd658c542108efe615d2a5e487'
ROLLBACK_FIX_SOURCE='590160197ee5c46a0164e1c03d170522510d5e4c08df57bf797bbdc0e4507028'
RECOVERY_V1_SOURCE='968bb6825b020aba270e375791d52bf779a25fd90801c396746d2b28482463be'
AUDITED_SOURCE='e5f4cdbbc53e1204e29f8366211a404ef37bfeee11a5422ac8777867586b0ffc'
TEACHING_SOURCE='304217f112178eec9462b624d80bd9daefb35b2f34da9713e9c9c3d493c83f6b'
ALL_SKILL_SOURCE='6afc10d9ea9aea53c719c8efdaf2d8f241faa28a02a912d6456e74d13b717709'
TRACKING_SOURCE='b34ea36fd87da12b7ea712655230af99fe7f178ab8590a1b7d5dee982d79d041'
CURVED_ROUTE_SOURCE='31f79c6ee4b5ca8f2394ed1349fe7c2854aab3d7b89b200c5f3b65eab6bae224'
NEAR_EDGE_SOURCE='4c02882fc455506c1c970db946b76961de710d441a515866c70b34350cb188b2'
PUCK_CLEARANCE_SOURCE='ce81d3393311ccd5797e7b2cdf800a14fed0debe12ed8c22fbf45a0597e18c68'
FRONT_REACH_SOURCE='80fa388f3ec0859dd7778c5421c9d2ebabfaff12926649de0eaa8982fca839c0'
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
    if p['code_hash'] in (GAME_REVIEW_SOURCE,REVIEWED_SOURCE,ROLLBACK_FIX_SOURCE,RECOVERY_V1_SOURCE,AUDITED_SOURCE,CONTINUOUS_SOURCE,TEACHING_SOURCE,ALL_SKILL_SOURCE,TRACKING_SOURCE,FRONT_REACH_SOURCE,PUCK_CLEARANCE_SOURCE,CURVED_ROUTE_SOURCE,NEAR_EDGE_SOURCE,*KNOWN_LF_SOURCES):return True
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
           'play_sequence.py','command_guard.py','servo_profile.py','tactics.py','plotclock_geometry.json','puck_avoidance.py',
           'mjx_movement.py','hybrid_movement.py','training_analysis.py','train_skills.py','train_gpu_league.py',
           'parallel_training.py','policy_compat.py','model_source.py','transfer_profile.py','plotclock_demo.py','table_demo.py','movement_demonstrations.py','skill_teacher.py','skill_demonstrations.py','teach_bootstrap.py']
    return hashlib.sha256(b''.join(Path(__file__).with_name(n).read_bytes().replace(b'\r\n',b'\n') for n in names)).hexdigest()

def runtime():
    from importlib.metadata import version,PackageNotFoundError
    result={'python':sys.version.split()[0]}
    for n in ('numpy','mujoco','stable-baselines3','torch','jax','jaxlib'):
        try:result[n]=version(n)
        except PackageNotFoundError:result[n]=None
    return result

def make_env(stage, settings, weights, config, seed):
    curr=curriculum(stage,weights,config.get('_speed_level',0),config);mode=STAGES[stage][2]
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

def update_shaping(env,stage,weights,speed_level=0,config=None):
    """Reward-only changes do not change MJX physics or require another compilation."""
    curr=curriculum(stage,weights,speed_level,config)
    if curr.game_drill==4:
        previous=env.get_attr('curriculum')
        for i,old in enumerate(previous):
            env.env_method('set_curriculum',replace(curr,attack_angle_deg=old.attack_angle_deg),indices=[i])
    else:env.env_method('set_curriculum',curr)

def evaluate(policy,settings,stage,episodes,seed,stop,progress=lambda **kw:None,curriculum_override=None):
    """CPU reference physics, fixed rewards/difficulty, unseen seeds, no learning."""
    test_curr=curriculum_override or curriculum(stage)
    env=cpu_world(STAGES[stage][2],settings,test_curr)
    won=failed=steps=blocked=0;times=[];crossings=[];outcomes=Counter();measurements=[]
    timeout_reasons=Counter();closest_distances=[];final_distances=[]
    failure_counts=Counter();failure_examples=[]
    try:
        for n in range(episodes):
            if stop():raise StopRequested()
            if env.curriculum.game_drill==4:env.set_curriculum(replace(test_curr,attack_angle_deg=(-45,-22.5,0,22.5,45)[n%5]))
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
            if info.get('outcome') in ('arm_failure','invalid_physics'):
                failed+=1
                example=classify_failure(env,info,seed+n)
                failure_counts[example['reason']]+=1
                if failure_counts[example['reason']]<=8:failure_examples.append(example)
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
                failure_counts=dict(failure_counts),failure_examples=failure_examples,
                guard_fraction=blocked/max(steps,1),overshoot_p90=float(np.percentile(crossings,90)),
                successful_time_fraction=float(np.mean(times)) if times else 1.,outcomes=dict(outcomes),
                measurements=measurements,timeout_reasons=dict(timeout_reasons),
                mean_closest_distance_m=float(np.mean(closest_distances)) if closest_distances else None,
                mean_final_distance_m=float(np.mean(final_distances)) if final_distances else None)

def compact(result):return {k:v for k,v in result.items() if k!='measurements'}


def verify_demonstrated_readiness(policy,settings,stage,config,assess,stop,progress,seed):
    """A learned controller may pass without destructive extra PPO updates.

    All normal gates apply. These seeds are separate from demonstration fitting,
    round selection and ordinary rollback evaluation. No teacher acts here.
    """
    checks=[]
    for check in range(config['confirmations']+1):
        if stop():raise StopRequested()
        episodes=config['eval_episodes']*(2 if check==config['confirmations'] else 1)
        result=assess(policy,settings,stage,episodes,seed+check*1000,stop,progress)
        reasons=gates(stage,result);retained=[]
        if not reasons:
            for previous in range(stage):
                value=assess(policy,settings,previous,config['eval_episodes'],seed+100000+check*1000+previous*100,stop,progress)
                why=gates(previous,value,retention=True)
                retained.append({'stage':previous,'result':compact(value),'reasons':why})
                if why:reasons.append('Earlier skill failed retention: '+STAGES[previous][1])
        checks.append({'result':compact(result),'retention':retained,'reasons':reasons})
        if reasons:return False,checks
    return True,checks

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
        def level(stage):return state['progression'].get('speed_levels',{}).get(str(stage),0)
        def task_curr(stage,weights=None):return curriculum(stage,weights,level(stage),config)
        def assess(policy,settings,stage,episodes,seed,stop,progress=lambda **kw:None):
            return evaluate(policy,settings,stage,episodes,seed,stop,progress,curriculum_override=task_curr(stage))
        def publish(force=False,**extra):
            if not force and time.monotonic()-last_status[0]<2:return
            last_status[0]=time.monotonic();(run/'heartbeat').touch()
            atomic_json(run/'progression_status.json',dict(updated=time.time(),**state['progression'],total_steps=state['total_steps'],**extra))
        def save():
            import shutil
            if shutil.disk_usage(run).free<512*1024*1024:raise RuntimeError('Less than 512 MiB free; stopping to preserve checkpoints')
            active=state['progression'].get('trained_stage',0)
            state['curriculum']=asdict(task_curr(active,state['progression']['weights']))
            state['mode']='movement' if STAGES[active][2]=='movement' else 'selfplay'
            store.save(state,models);remember(run.parent,run.name);publish(True)
        def event(kind,**data):
            store.event({'kind':kind,**data});p['history']=(p['history']+[{'time':time.time(),'kind':kind,**data}])[-80:]
        def report_gate(index,metric,kind,message,retained=(),extra=()):
            p['gate_report']=gate_report(index,level(index),metric,kind,p['confirmations'],message,retained,extra)
            p['retention']=list(retained)
            if kind in ('evaluation','retention'):
                event('evaluation_passed' if p['gate_report']['passed'] else 'evaluation_failed',
                      stage=index,speed_level=level(index),reasons=p['gate_report']['reasons'],
                      result=metric,failure_counts=p['gate_report']['failure_counts'])
        def advance_stage(index,policy,metric,audit,source='ppo',retained=()):
            """Commit the exact evaluated policy before changing task difficulty."""
            suffix=f'-speed-{level(index)}' if config['adaptive_speed'] and level(index)<2 else ''
            decision='speed_increased' if suffix else 'promoted'
            message=('Passed the audit. Practicing this drill at the next speed.' if suffix else
                     'Passed the audit. Advancing to the next drill.' if index+1<len(STAGES) else
                     'Solo simulation checks complete. Starting self-play.')
            p['confirmations']=config['confirmations']
            report_gate(index,audit,decision,message,retained)
            milestone=run/'milestones'/(STAGES[index][0]+suffix);milestone.mkdir(parents=True,exist_ok=True)
            Store(milestone).save(state,{'champion':policy})
            if config['adaptive_speed'] and level(index)<2:
                old_level=level(index);p['speed_levels'][str(index)]=old_level+1
                event('speed_increased',stage=index,from_level=old_level,to_level=old_level+1,audit=compact(audit),source=source)
                p['reason']='Skill passed independent tests; practising the next speed level before promotion'
            else:
                p['passed'].append({'stage':index,'speed_level':level(index),'result':metric,'audit':compact(audit),
                                    'strict_passed':p['gate_report']['strict_passed'],'steps':state['total_steps']})
                event('promoted',stage=index,audit=compact(audit),source=source);p['stage']+=1
                p['reason']='Skill passed repeated tests and a fresh-seed audit'
            p.update(stage_blocks=0,confirmations=0,best=None,last=None,retention=[],stale_blocks=0,rejected=[],trial=None,
                     regression_streak=0,learning_rate=3e-5,entropy_coefficient=0.,mechanical_failures=0,rehearsal=None,readiness_pending=None)
            models.pop('best',None);models.pop('rollback',None)
            save()
        def budget_reached():
            return p['mechanical_failures']>=3 or p['stage_blocks']>=config['max_stage_blocks'] or p['stale_blocks']>=config['plateau_blocks']
        def finish_audit(index):
            pending=p['promotion_pending']
            p['phase']='promotion_audit';publish(True)
            audit=compact(assess(models['champion'],settings,index,config['eval_episodes']*2,
                                 pending['seed'],stopping,lambda **kw:publish(**kw)))
            p['promotion_pending']=None
            reasons=gates(index,audit)
            if not reasons:
                advance_stage(index,models['champion'],pending['metric'],audit,retained=p['retention'])
            else:
                p['last']=audit;p['confirmations']=0
                p['reason']='Fresh-seed audit failed. '+'; '.join(reasons)
                report_gate(index,audit,'audit',p['reason'],p['retention'])
                event('audit_failed',result=audit)
                save()
            return not reasons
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
                    previous_hash=p['code_hash']
                    p['code_hash']=fingerprint()
                    if previous_hash not in (GAME_REVIEW_SOURCE,REVIEWED_SOURCE) and p.get('stage',0)>=12 and (run.with_name(run.name+'-selfplay')/'CURRENT.json').exists():
                        p['selfplay_suffix']='-selfplay-v2';p['previous_selfplay_run']=run.name+'-selfplay'
                    if p['stage']<len(STAGES) and STAGES[p['stage']][2]=='game':
                        p.update(review_pending=True,confirmations=0,regression_streak=0,readiness_pending=None,promotion_pending=None,
                                 retention=[],rehearsal=None,last=None,mechanical_failures=0,stage_blocks=0,stale_blocks=0)
                        # Allow fresh demonstrations with the new controller.
                        # Recheck saved policies before the next PPO block.
                        p['demonstration_keys']=[]
                    event('progression_update',backup=backup.name,previous_hash=previous_hash)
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
            p['rail_controller_version']=1
            p.setdefault('speed_levels',{});p.setdefault('demonstration_keys',[])
            p['speed_target_m_s']=config['max_paddle_speed'];p['speed_target_accel_m_s2']=config['max_paddle_acceleration']
            # Explicit resume authorizes another bounded attempt, not weaker gates.
            if p['phase']=='needs_attention':p['stage_blocks']=0;p['stale_blocks']=0;p['mechanical_failures']=0
            while p['stage']<len(STAGES) and not stopping():
                index=p['stage'];training_stage=p['rehearsal'] if p['rehearsal'] is not None else index
                p['trained_stage']=training_stage
                p['speed_level']=level(training_stage);p['planned_speed_m_s']=task_curr(training_stage).paddle_speed_limit_m_s
                p['planned_acceleration_m_s2']=task_curr(training_stage).paddle_accel_limit_m_s2
                if p.get('promotion_pending'):
                    finish_audit(index)
                    continue
                if p.get('measurement_version')!=9:
                    p['phase']='evaluation';p['reason']='Rechecking saved skills after demonstration and setup updates';publish(True)
                    if 'best' in models and not p.get('review_pending'):
                        p['best']=compact(assess(models['best'],settings,index,config['eval_episodes'],8000000+index*10000,stopping,lambda **kw:publish(**kw)))
                    p['demonstration_keys']=[]
                    p['measurement_version']=9;p['confirmations']=0;p['trial']=None;models.pop('rollback',None);save()
                if p.get('review_pending'):
                    # Never compare scores from different command controllers.
                    p.update(phase='evaluation',reason='Checking saved policies for rail, linkage and physics failures')
                    publish(True)
                    def recheck(which):
                        return compact(assess(models[which],settings,index,config['eval_episodes'],
                                       8000000+index*10000,stopping,lambda **kw:publish(**kw)))
                    measured=recheck('champion')
                    best=recheck('best') if 'best' in models else None
                    selected='champion'
                    if best and better_candidate(index,best,measured,margin=0.):
                        from movement_demonstrations import clone_policy
                        models['champion']=clone_policy(models['best'])
                        p['weights']=p['best_weights'].copy()
                        measured=best;selected='best'
                    if better_candidate(index,measured,best,margin=0.):
                        from movement_demonstrations import clone_policy
                        models['best']=clone_policy(models['champion'])
                        best=measured;p['best_weights']=p['weights'].copy()
                    if p.get('trial') and 'rollback' in models:
                        baseline=recheck('rollback')
                        if better_candidate(index,baseline,measured,margin=0.):
                            from movement_demonstrations import clone_policy
                            models['champion']=models['rollback']
                            p['weights']=p['trial']['weights'].copy()
                            measured=best=baseline;selected='rollback'
                            models['best']=clone_policy(models['champion'])
                            p['best_weights']=p['weights'].copy()
                    p['trial']=None;models.pop('rollback',None)
                    p.update(review_pending=False,last=measured,best=best)
                    report_gate(index,measured,'evaluation','Saved policy rechecked on the reference episodes.')
                    event('saved_policy_rechecked',selected=selected,result=measured)
                    if not gates(index,measured):
                        p['readiness_pending']={'stage':index,'speed_level':level(index),'metric':measured,'source':'resume'}
                    save()
                demo_key=f"{training_stage}:{level(training_stage)}:{p['recovery_cycle']}"
                if config['movement_demonstrations'] and not p.get('readiness_pending') and demo_key not in p['demonstration_keys']:
                    from movement_demonstrations import clone_policy
                    from skill_demonstrations import fit_skills,load_rehearsal
                    p['phase']='demonstrations';p['reason']='Collecting successful examples and learner recoveries for '+STAGES[training_stage][1];save()
                    teacher_env=cpu_world(STAGES[training_stage][2],settings,task_curr(training_stage))
                    candidate=clone_policy(models['champion'])
                    demo_seed=config['seed']+100000+training_stage*100000+level(training_stage)*30000+p['recovery_cycle']*1000
                    baseline=compact(assess(candidate,settings,index,config['eval_episodes'],8000000+index*10000,stopping,lambda **kw:publish(**kw)))
                    def score_demo(model):
                        result=compact(assess(model,settings,training_stage,32,6000000+training_stage*10000,stopping,lambda **kw:publish(**kw)))
                        return quality(result),result
                    def demo_status(**kw):p.update(kw);publish()
                    archive=run/'demonstrations'/f'{STAGES[training_stage][0]}-speed-{level(training_stage)}.npz'
                    try:
                        candidate,report=fit_skills(candidate,teacher_env,demo_seed,stopping,demo_status,score_demo,
                            archive=archive,rehearsal=load_rehearsal(archive.parent,exclude=archive))
                    finally:teacher_env.close()
                    measured=compact(assess(candidate,settings,index,config['eval_episodes'],8000000+index*10000,stopping,lambda **kw:publish(**kw)))
                    accepted=(report['samples']>0 and (all(c['passed'] for c in mechanical_checks(index,measured))
                              or improves_mechanical_blocker(index,baseline,measured))
                              and measured['guard_fraction']<=.25 and better_candidate(index,measured,baseline))
                    retention=[]
                    if accepted:
                        for previous in range(index):
                            retained=assess(candidate,settings,previous,config['eval_episodes'],8000000+previous*10000,stopping,lambda **kw:publish(**kw))
                            why=gates(previous,retained,retention=True)
                            retention.append(dict(stage=previous,result=compact(retained),reasons=why))
                            if why:accepted=False;report['retention_failed']=previous;break
                    p['demonstration_keys'].append(demo_key)
                    p['demonstration_experiences']=p.get('demonstration_experiences',0)+report['steps']
                    p['demonstration_report']=report
                    event('demonstration_accepted' if accepted else 'demonstration_rejected',result=measured,report=report)
                    if accepted:
                        models['champion']=candidate;models.pop('rollback',None)
                        if better_candidate(index,measured,p['best'],margin=0.):
                            models['best']=clone_policy(candidate);p.update(best=measured,best_weights={})
                        p.update(last=measured,weights={},trial=None,confirmations=0,stale_blocks=0,
                                 regression_streak=0,learning_rate=3e-5,entropy_coefficient=0.)
                        p['recovery_strategy']='demonstration-assisted refinement'
                        p['reason']='Successful examples improved independent tests; continuing PPO and normal promotion checks'
                        if training_stage==index and not gates(index,measured):
                            p['readiness_pending']={'stage':index,'speed_level':level(index),'metric':measured}
                    else:
                        p['reason']='Examples did not improve independent tests; saved policy retained and PPO continues'
                        if training_stage==index and not gates(index,baseline):
                            p['readiness_pending']={'stage':index,'speed_level':level(index),'metric':baseline}
                    report_gate(index,measured,'demonstration',p['reason'],retention,
                                [] if accepted or 'retention_failed' in report else ['Demonstration candidate was not accepted'])
                    save()
                pending=p.get('readiness_pending')
                if pending and pending['stage']==index and pending['speed_level']==level(index):
                    source=pending.get('source','demonstrations')
                    p['phase']='demonstration_audit';p['reason']='Checking new seeds and retained skills before further PPO';publish(True)
                    seed=20000000+index*1000000+level(index)*200000+p['recovery_cycle']*10000
                    ready,checks=verify_demonstrated_readiness(models['champion'],settings,index,config,assess,stopping,lambda **kw:publish(**kw),seed)
                    prefix='saved_policy' if source=='resume' else 'demonstration'
                    event(prefix+('_readiness_passed' if ready else '_readiness_failed'),checks=checks)
                    p['readiness_pending']=None
                    last=checks[-1];p['last']=last['result']
                    if ready:
                        advance_stage(index,models['champion'],pending['metric'],last['result'],source,last['retention']);continue
                    p['confirmations']=0
                    p['rehearsal']=next((r['stage'] for r in last['retention'] if r['reasons']),None)
                    p['reason']='Independent check failed. '+'; '.join(last['reasons'])
                    report_gate(index,last['result'],'retention' if p['rehearsal'] is not None else 'audit',
                                p['reason'],last['retention'])
                    save()
                    if p['rehearsal'] is not None:continue
                p['trained_stage']=training_stage
                p['block']+=1;p['stage_blocks']+=1;p['phase']='training';p['reason']='Collecting experience; promotion uses separate tests'
                state['mode']='movement' if STAGES[training_stage][2]=='movement' else 'selfplay'
                state['curriculum']=asdict(task_curr(training_stage,p['weights']))
                policy=models['champion'];key=(training_stage,json.dumps(p['weights'],sort_keys=True),level(training_stage))
                p['speed_level']=level(training_stage);p['planned_speed_m_s']=task_curr(training_stage).paddle_speed_limit_m_s
                p['planned_acceleration_m_s2']=task_curr(training_stage).paddle_accel_limit_m_s2
                apply_learning_rate(policy,p['learning_rate'])
                policy.ent_coef=p['entropy_coefficient']
                if config['continuous']:policy.target_kl=.02
                if env is None or env_key is None or env_key[0]!=training_stage:
                    if env is not None:env.close()
                    env=None;env=make_env(training_stage,settings,p['weights'],config|{'_speed_level':level(training_stage)},config['seed']+p['block']*1000);env_key=key
                else:
                    if env_key!=key:update_shaping(env,training_stage,p['weights'],level(training_stage),config);env_key=key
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
                result=assess(policy,settings,index,config['eval_episodes'],8000000+index*10000,stopping,lambda **kw:publish(**kw))
                metric=compact(result);old=p['best'];p['last']=metric;p['rehearsal']=None
                p['mechanical_failures']=p['mechanical_failures']+1 if needs_mechanical_recovery(index,metric) else 0
                # Trial changes are evaluated against the policy that preceded them.
                trial=p['trial']
                if trial and regressed(trial['baseline'],metric):
                    models['champion']=models.pop('rollback');p['weights']=trial['weights'];p['rejected'].append(trial['change']['id'])
                    p['trial']=None;p['confirmations']=0;p['stale_blocks']+=1
                    before,after=reduce_learning_rate(p);apply_learning_rate(models['champion'],after)
                    event('reward_rollback',change=trial['change'],result=metric,learning_rate_before=before,learning_rate=after)
                    p['reason']=f'Reward trial regressed; restored checkpoint. Next learning rate {after:g} (was {before:g}).'
                    report_gate(index,metric,'rollback',p['reason'],extra=['Reward trial regressed'])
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
                    report_gate(index,metric,'evaluation',p['reason'],extra=['Regression under observation'])
                elif decision=='rollback':
                    models['champion']=models['best'];p['weights']=p['best_weights'].copy();p['confirmations']=0
                    before,after=reduce_learning_rate(p);apply_learning_rate(models['champion'],after)
                    p['stale_blocks']+=1;event('policy_rollback',result=metric,learning_rate_before=before,learning_rate=after)
                    p['reason']=f'Restored stage best; next learning rate {after:g} (was {before:g}). Success gates unchanged.'
                    report_gate(index,metric,'rollback',p['reason'],extra=['Policy regressed'])
                    # Reload separate objects: future learning must not mutate the fallback.
                    save();_,folder=store.load();models={f.stem:PPO.load(f,device='cpu') for f in folder.glob('*.zip')}
                else:
                    if better_candidate(index,metric,old):
                        p['best']=metric;p['best_weights']=p['weights'].copy();p['stale_blocks']=0
                        # Save/reload isolates optimizer and weights from subsequent updates.
                        models['best']=policy;save();_,folder=store.load();models['best']=PPO.load(folder/'best.zip',device='cpu')
                    else:p['stale_blocks']+=1
                    reasons=gates(index,metric);p['reason']='; '.join(reasons) or 'Current skill passed; checking retained skills'
                    retention=[]
                    if not reasons:
                        for previous in range(index):
                            r=assess(policy,settings,previous,config['eval_episodes'],8000000+previous*10000,stopping,lambda **kw:publish(**kw))
                            why=gates(previous,r,retention=True);retention.append({'stage':previous,'result':compact(r),'reasons':why})
                            if why and p['rehearsal'] is None:p['rehearsal']=previous
                        if p['rehearsal'] is not None:reasons=['Earlier skill regressed; next block rehearses '+STAGES[p['rehearsal']][1]]
                    p['confirmations']=p['confirmations']+1 if not reasons else 0
                    if reasons:p['reason']='; '.join(reasons)
                    else:p['reason']=f"Passed {p['confirmations']} of {config['confirmations']} checks including earlier skills."
                    report_gate(index,metric,'retention' if p['rehearsal'] is not None else 'evaluation',p['reason'],retention)
                    if p['confirmations']>=config['confirmations']:
                        # Commit the actual candidate and seed before a stop can interrupt the audit.
                        p['promotion_pending']={'metric':metric,'seed':12000000+p['block']*10000}
                        p['phase']='promotion_audit';save()
                        if finish_audit(index):continue
                        # No proposal may depend on held-out results.
                        if budget_reached() and not recover_or_stop(metric):return
                        continue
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
            child=run.with_name(run.name+p.get('selfplay_suffix','-selfplay'));p['selfplay_run']=child.name
            atomic_json(run/'selfplay_curriculum.json',asdict(task_curr(len(STAGES)-1,p['weights'])) | {'game_drill':0})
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
