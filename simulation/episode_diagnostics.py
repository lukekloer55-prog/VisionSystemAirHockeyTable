"""Bounded recent episode diagnostics, published at most once every five seconds."""
from collections import Counter,deque
from pathlib import Path
import json,os,time
from skills_controls import atomic_json
_trackers={}
def record(run,local,force=False):
    key=str(Path(run).resolve())
    if key not in _trackers:_trackers[key]={'episodes':deque(maxlen=500),'last':0.,'total':0}
    t=_trackers[key]
    for done,info in zip(local.get('dones',[]),local.get('infos',[])):
        if not done:continue
        outcome=info.get('outcome','unknown')
        if outcome=='goal':outcome='goal_scored' if info.get('winner')==0 else 'goal_conceded'
        if outcome=='arm_failure':outcome=next((x for x in info.get('failure_reasons',[]) if x),'arm_failure')
        t['episodes'].append(outcome);t['total']+=1
    if not force and time.monotonic()-t['last']<5:return
    t['last']=time.monotonic()
    folder=Path(run)/'diagnostics';folder.mkdir(exist_ok=True)
    atomic_json(folder/(str(os.getpid())+'.json'),{'updated':time.time(),'total':t['total'],'counts':dict(Counter(t['episodes']))})
def summary(run):
    counts=Counter();total=0;updated=0
    # Only currently reporting optimizers. Old sessions do not pollute recent rates.
    for p in (Path(run)/'diagnostics').glob('*.json'):
        try:
            d=json.loads(p.read_text())
            if time.time()-d['updated']>120:continue
            counts.update(d['counts']);total+=d['total'];updated=max(updated,d['updated'])
        except (OSError,ValueError,KeyError):continue
    return {'recent_counts':dict(counts),'recent_episodes':sum(counts.values()),'session_episodes':total,'updated':updated}
