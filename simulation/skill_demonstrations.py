"""Verified successful state/action sequences for every movement and game mode.

Only teacher-executed labels from successful physical episodes are fitted.
Later rounds start with learner actions to collect successful recovery examples.
Demonstrations never replace on-policy PPO rollouts or independent evaluation.
"""
from collections import Counter
from dataclasses import asdict,replace
import hashlib,json,os
from pathlib import Path
import numpy as np
import torch
from movement_demonstrations import clone_policy
from skill_teacher import SkillTeacher

VERSION=7

def successful(info,env,peak_outgoing,blocked,steps):
    if not info.get('is_success') or info.get('outcome') in ('arm_failure','invalid_physics','timeout'):return False
    if blocked/max(steps,1)>.10:return False
    if env.mode=='game' and env.curriculum.game_drill in (2,3,4,5):
        if peak_outgoing<env.curriculum.shot_speed_m_s*.5:return False
        if env.curriculum.game_drill==4 and info.get('outcome')!='hit_complete':return False
    return True

def identity(env):
    from skills_env import SCHEMA
    payload={'schema':SCHEMA,'settings':asdict(env.settings),'curriculum':asdict(env.curriculum),'mode':env.mode}
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()

def write_examples(path,x,y,records,env):
    """Atomic numeric-only artifact; never pickle arbitrary demonstration objects."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,observations=np.asarray(x,dtype=np.float32),actions=np.asarray(y,dtype=np.float32),
            metadata=np.asarray(json.dumps({'version':VERSION,'moving_tracking_version':1,'rail_controller_version':1,'identity':identity(env),'episodes':records,
                                           'curriculum':asdict(env.curriculum),'settings':asdict(env.settings),'mode':env.mode,
                                           'planar_proxy':getattr(env,'demonstration_proxy',True)})))
    os.replace(tmp,path)

def fit_skills(policy,env,seed,stop,progress,score,rounds=3,episodes=32,epochs=30,archive=None,rehearsal=None):
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    actor=list(policy.policy.mlp_extractor.policy_net.parameters())+list(policy.policy.action_net.parameters())
    optimizer=torch.optim.Adam(actor,lr=.0005)
    xs=[];ys=[];records=[];failures=Counter();steps=0;best=clone_policy(policy);best_score=-float('inf');reports=[]
    initial_curr=env.curriculum
    def check(**kw):
        if stop():
            from progression import StopRequested
            raise StopRequested()
        progress(demonstration_steps=steps,demonstration_successes=len(records),demonstration_rejections=dict(failures),**kw)
    try:
        for iteration in range(rounds):
            check(demonstration_round=iteration+1,demonstration_rounds=rounds,demonstration_phase='collecting successful examples')
            for episode in range(episodes):
                check(demonstration_episode=episode+1,demonstration_episodes=episodes)
                teaching_curr=initial_curr;scaffold=False
                # Easier, still-physical examples in the first collection round.
                # Evaluation and PPO retain the requested task distribution.
                if iteration==0 and episode%2==0:
                    if initial_curr.game_drill in (2,3,4) and initial_curr.attack_stationary_fraction==0:
                        teaching_curr=replace(initial_curr,drill_min_speed_m_s=.02,drill_speed_m_s=.06);scaffold=True
                    elif initial_curr.game_drill==5:
                        teaching_curr=replace(initial_curr,drill_min_speed_m_s=.15,drill_speed_m_s=.25);scaffold=True
                if initial_curr.game_drill==4:
                    teaching_curr=replace(teaching_curr,attack_angle_deg=(-45,-22.5,0,22.5,45)[episode%5])
                env.set_curriculum(teaching_curr)
                episode_seed=seed+iteration*10000+episode
                obs,_=env.reset(seed=episode_seed);teacher=SkillTeacher(env);ex=[];ey=[];prefix_actions=[];opponent_actions=[];blocked=0;peak=0.;info={}
                prefix=0 if iteration==0 else int(rng.integers(0,31))
                limit=int(max(initial_curr.movement_seconds if env.mode=='movement' else initial_curr.rally_seconds,
                              2*2/max(initial_curr.drill_min_speed_m_s,.1) if initial_curr.game_drill==1 else 0)/env.settings.control_dt)+2
                for step in range(limit):
                    check()
                    action=teacher.action() if step>=prefix else policy.predict(obs,deterministic=True)[0]
                    if action is None:info={'outcome':'teacher_unreachable'};break
                    if step>=prefix:ex.append(obs.copy());ey.append(action.copy())
                    else:prefix_actions.append(np.asarray(action).tolist())
                    if env.mode=='game' and not env.solo:
                        other=env.opponent.predict(env.observation(1),deterministic=True)[0] if env.opponent is not None else np.zeros(2)
                        opponent_actions.append(np.asarray(other).tolist())
                        obs,_,term,trunc,info=env.step_pair(action,other)
                    else:obs,_,term,trunc,info=env.step(action)
                    steps+=1;blocked+=int(info.get('command_blocked',False))
                    if env.mode=='game' and env.drill_touched and env.puck()[1][1]>0:peak=max(peak,float(np.linalg.norm(env.puck()[1])))
                    if term or trunc:break
                if ex and successful(info,env,peak,blocked,step+1):
                    start=len(xs);xs.extend(ex);ys.extend(ey)
                    records.append({'seed':episode_seed,'start':start,'stop':len(xs),'outcome':info['outcome'],
                                    'angle':env.curriculum.attack_angle_deg,'recovery_prefix_steps':prefix,
                                    'prefix_actions':prefix_actions,'opponent_actions':opponent_actions,'curriculum':asdict(env.curriculum),'foundation_example':scaffold,
                                    'peak_outgoing_speed_m_s':peak,'duration_s':float(env.data.time)})
                else:failures[info.get('outcome','collection_limit')]+=1
            if not xs:
                # A weak teacher must not teach failure or destroy a saved policy.
                check(demonstration_phase='no successful examples; continuing PPO')
                continue
            if archive:write_examples(archive,xs,ys,records,env)
            train_x=np.asarray(xs,dtype=np.float32);train_y=np.asarray(ys,dtype=np.float32)
            if rehearsal is not None and len(rehearsal[0]):
                n=min(len(rehearsal[0]),max(1,len(train_x)//3));ids=rng.choice(len(rehearsal[0]),n,replace=False)
                train_x=np.concatenate([train_x,rehearsal[0][ids]]);train_y=np.concatenate([train_y,rehearsal[1][ids]])
            x=torch.as_tensor(train_x,device=policy.device);y=torch.as_tensor(train_y,device=policy.device)
            loss=torch.tensor(0.)
            for epoch in range(epochs):
                check(demonstration_phase='fitting successful examples',demonstration_epoch=epoch+1,demonstration_epochs=epochs)
                for ids in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
                    mean=policy.policy.get_distribution(x[ids]).distribution.mean
                    loss=(mean-y[ids]).square().mean()
                    if not torch.isfinite(loss):raise ValueError('Non-finite demonstration loss')
                    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(actor,1.);optimizer.step()
            with torch.no_grad():policy.policy.log_std.clamp_(max=-5.)
            for param in actor+[policy.policy.log_std]:policy.policy.optimizer.state.pop(param,None)
            check(demonstration_phase='independent validation')
            value,result=score(policy);reports.append({'round':iteration+1,'samples':len(xs),'loss':float(loss),'validation':result})
            if value>best_score:best=clone_policy(policy);best_score=value
    finally:env.set_curriculum(initial_curr)
    return best,{'version':VERSION,'steps':steps,'samples':len(xs),'successful_episodes':len(records),
                 'rejected_episodes':dict(failures),'rounds':reports,'archive':str(archive) if archive and xs else None}

def load_rehearsal(directory,exclude=None,max_samples=6000):
    """Bounded mix of earlier verified examples; evaluation still checks retention."""
    xs=[];ys=[];rng=np.random.default_rng(321)
    files=[p for p in sorted(Path(directory).glob('*.npz')) if p!=exclude]
    for path in files:
        with np.load(path,allow_pickle=False) as data:
            x=data['observations'];y=data['actions'];meta=json.loads(str(data['metadata']))
            if meta.get('version')!=VERSION or x.ndim!=2 or x.shape[1]!=36 or y.shape!=(len(x),2):continue
            # Pre-braking game labels came from a different action-to-motion mapping.
            if meta.get('mode')=='game' and meta.get('rail_controller_version')!=1:continue
            if meta.get('mode')=='movement' and meta.get('curriculum',{}).get('movement_stage')==4 and meta.get('moving_tracking_version')!=1:continue
            if not np.isfinite(x).all() or not np.isfinite(y).all():continue
            ids=rng.choice(len(x),min(len(x),max(1,max_samples//max(len(files),1))),replace=False)
            xs.extend(x[ids]);ys.extend(y[ids])
    return np.asarray(xs,dtype=np.float32).reshape(-1,36),np.asarray(ys,dtype=np.float32).reshape(-1,2)
