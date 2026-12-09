"""Optional one-time verified teaching for manual movement, solo, self-play and league runs."""
import time,json
from pathlib import Path
from dataclasses import replace
from collections import Counter
from movement_demonstrations import clone_policy
from skill_demonstrations import fit_skills
from skills_env import SkillsEnv
from progression import StopRequested

def bootstrap(policy,settings,curr,mode,run,seed,stop,proxy=True):
    run=Path(run);opponent=clone_policy(policy) if mode=='game' and not curr.game_drill else None
    def world():
        e=SkillsEnv(mode,settings,curr)
        if proxy:
            from hybrid_movement import apply_proxy
            apply_proxy(e)
        e.demonstration_proxy=proxy
        e.opponent=opponent;return e
    def score(model,seed_offset=6000000,episodes=32):
        e=world();won=failed=0;outcomes=Counter()
        try:
            for n in range(episodes):
                if stop():
                    raise StopRequested()
                if curr.game_drill==4:e.set_curriculum(replace(curr,attack_angle_deg=(-45,-22.5,0,22.5,45)[n%5]))
                obs,_=e.reset(seed=seed_offset+n)
                for _ in range(int(max(40.,curr.rally_seconds,curr.movement_seconds)/settings.control_dt)+2):
                    if stop():
                        raise StopRequested()
                    obs,_,term,trunc,info=e.step(model.predict(obs,deterministic=True)[0])
                    if term or trunc:break
                won+=bool(info.get('is_success'));failed+=info.get('outcome') in ('arm_failure','invalid_physics')
                outcomes[info.get('outcome','unknown')]+=1
            return won/episodes-2*failed/episodes,{'success_rate':won/episodes,'failure_rate':failed/episodes,'outcomes':dict(outcomes)}
        finally:e.close()
    last=[0.]
    def status(**data):
        if time.monotonic()-last[0]<5:return
        last[0]=time.monotonic();(run/'heartbeat').touch()
        print('Verified teaching:',json.dumps(data),flush=True)
    teacher=world()
    try:
        baseline,before=score(policy,8000000,32)
        candidate,report=fit_skills(clone_policy(policy),teacher,seed+100000,stop,status,score,
                                    archive=run/'demonstrations'/'manual-skill.npz')
        value,after=score(candidate,8000000,32)
        report.update(before=before,after=after,accepted=report['samples']>0 and value>baseline+.03 and after['failure_rate']<=.02)
        # A fresh audit also compares against the original, never the training teacher.
        if report['accepted']:
            old,a=score(policy,12000000,64);new,b=score(candidate,12000000,64)
            report.update(audit_before=a,audit_after=b,accepted=new>old and b['failure_rate']<=.02)
        return (candidate if report['accepted'] else policy),report
    except StopRequested:
        return policy,{'interrupted':True,'accepted':False}
    finally:teacher.close()
