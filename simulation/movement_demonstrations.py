"""Teach the existing policy motor commands from simulation-only IK demonstrations.

No teacher is used during evaluation or deployment. Observations, action meanings,
physics and task success conditions remain unchanged.
"""
import io
import numpy as np
import torch
from plotclock_demo import motor_targets, BASE_Y

VERSION=1

def clone_policy(policy):
    from policy_compat import PPO
    stream=io.BytesIO();policy.save(stream);stream.seek(0)
    return PPO.load(stream,device='cpu')

def teacher_action(env):
    trajectory=env.trajectories[0]
    target=trajectory.next_reference(env.settings.control_dt)[0] if trajectory.valid else env.paddle(0)[0] if env.curriculum.movement_stage>=3 else env.target
    try:angles=motor_targets(target-[0,BASE_Y])
    except ValueError:return None
    if not np.isfinite(angles).all() or np.max(np.abs(angles))>env.settings.action_angle_rad:return None
    return angles/env.settings.action_angle_rad

def fit_movement(policy,env,seed,stop,progress,score,rounds=3,episodes=48,epochs=60):
    """Aggregate expert labels on teacher and learner states; keep best validation round.

    score must use separate simulation episodes. STOP aborts through the caller's
    callback; the caller retains its untouched, committed policy.
    """
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    actor=list(policy.policy.mlp_extractor.policy_net.parameters())+list(policy.policy.action_net.parameters())
    optimizer=torch.optim.Adam(actor,lr=.001)
    xs=[];ys=[];best=None;best_score=-float('inf');steps=0;records=[]
    def check(**status):
        if stop():
            from train_progression import StopRequested
            raise StopRequested()
        progress(demonstration_steps=steps,**status)
    for iteration in range(rounds):
        check(demonstration_round=iteration+1,demonstration_rounds=rounds,demonstration_phase='collecting')
        for episode in range(episodes):
            obs,_=env.reset(seed=seed+iteration*1000+episode)
            for _ in range(int(env.curriculum.movement_seconds/env.settings.control_dt)+2):
                check(demonstration_episode=episode+1,demonstration_episodes=episodes)
                expert=teacher_action(env)
                if expert is None:break
                xs.append(obs.copy());ys.append(expert.copy())
                action=expert if iteration==0 else policy.predict(obs,deterministic=True)[0]
                obs,_,terminated,truncated,_=env.step(action);steps+=1
                if terminated or truncated:break
        if not xs:raise ValueError('Movement demonstration generator produced no valid commands')
        x=torch.as_tensor(np.asarray(xs),dtype=torch.float32,device=policy.device)
        y=torch.as_tensor(np.asarray(ys),dtype=torch.float32,device=policy.device)
        for epoch in range(epochs):
            check(demonstration_phase='fitting',demonstration_epoch=epoch+1,demonstration_epochs=epochs)
            for ids in np.array_split(rng.permutation(len(x)),max(1,int(np.ceil(len(x)/256)))):
                mean=policy.policy.get_distribution(x[ids]).distribution.mean
                loss=(mean-y[ids]).square().mean()
                if not torch.isfinite(loss):raise ValueError('Non-finite demonstration loss')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(actor,1.);optimizer.step()
        # Small exploration around a learned controller, rather than full-range
        # random absolute joint angles. The standard deviation remains trainable.
        with torch.no_grad():policy.policy.log_std.clamp_(max=-5.)
        for parameter in actor:policy.policy.optimizer.state.pop(parameter,None)
        policy.policy.optimizer.state.pop(policy.policy.log_std,None)
        check(demonstration_phase='validating')
        value,result=score(policy)
        records.append(dict(round=iteration+1,samples=len(xs),loss=float(loss),validation=result))
        if value>best_score:
            best=clone_policy(policy);best_score=value
        progress(demonstration_results=records,demonstration_steps=steps)
    return best,dict(version=VERSION,steps=steps,samples=len(xs),rounds=records)
