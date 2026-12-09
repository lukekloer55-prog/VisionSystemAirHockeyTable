"""Replay an actual verified demonstration, including its learner recovery prefix."""
import argparse,json,time
from pathlib import Path
import numpy as np
from airhockey_env import Settings
from skills_env import Curriculum
from train_progression import cpu_world

def replay(path,episode=0,show=False):
    with np.load(path,allow_pickle=False) as data:
        meta=json.loads(str(data['metadata']));record=meta['episodes'][episode]
        actions=data['actions'][record['start']:record['stop']].copy()
    curr=Curriculum(**record.get('curriculum',meta['curriculum']))
    if meta.get('planar_proxy',True):env=cpu_world(meta['mode'],Settings(**meta['settings']),curr)
    else:
        from skills_env import SkillsEnv
        env=SkillsEnv(meta['mode'],Settings(**meta['settings']),curr)
    if show:env.render_mode='human'
    try:
        env.reset(seed=record['seed'])
        info={};done=False
        for i,action in enumerate(list(record.get('prefix_actions',[]))+list(actions)):
            if record.get('opponent_actions'):
                _,_,term,trunc,info=env.step_pair(action,record['opponent_actions'][i])
            else:_,_,term,trunc,info=env.step(action)
            done=term or trunc
            if show:
                env.render();time.sleep(env.settings.control_dt)
                if env.viewer is not None and not env.viewer.is_running():return info
            if done:break
        if not done or not info.get('is_success') or info.get('outcome')!=record['outcome']:
            raise ValueError('Recorded example did not reproduce its successful outcome with this simulator')
        print(json.dumps({'outcome':info['outcome'],'success':info['is_success'],'seconds':float(env.data.time)}),flush=True)
        if show:
            while env.viewer is not None and env.viewer.is_running():env.render();time.sleep(.05)
        return info
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--episode',type=int,default=0);p.add_argument('--check',action='store_true')
    a=p.parse_args();replay(a.archive,a.episode,not a.check)
