"""Bounded recent episode diagnostics, published at most once every five seconds."""
from collections import Counter,deque
from pathlib import Path
import json,os,time,math
from skills_controls import atomic_json
_trackers={}

def finite_data(value):
    if isinstance(value,dict):return {k:finite_data(v) for k,v in value.items()}
    if isinstance(value,list):return [finite_data(v) for v in value]
    if isinstance(value,float) and not math.isfinite(value):return 0.
    return value

def record(run,local,force=False):
    key=str(Path(run).resolve())
    if key not in _trackers:_trackers[key]={'episodes':deque(maxlen=500),'measurements':deque(maxlen=500),'last':0.,'total':0}
    t=_trackers[key]
    for done,info in zip(local.get('dones',[]),local.get('infos',[])):
        if not done:continue
        outcome=info.get('outcome','unknown')
        if outcome=='goal':outcome='goal_scored' if info.get('winner')==0 else 'goal_conceded'
        if outcome=='arm_failure':outcome=next((x for x in info.get('failure_reasons',[]) if x),'arm_failure')
        if info.get('drill')==1 and outcome!='defense_save':outcome='defense_'+outcome
        t['measurements'].append(finite_data(info.get('episode_analysis') or {}))
        t['episodes'].append(outcome);t['total']+=1
    if not force and time.monotonic()-t['last']<5:return
    t['last']=time.monotonic()
    folder=Path(run)/'diagnostics';folder.mkdir(exist_ok=True)
    atomic_json(folder/(str(os.getpid())+'.json'),{'updated':time.time(),'total':t['total'],'counts':dict(Counter(t['episodes'])),'measurements':list(t['measurements'])})
def summary(run):
    counts=Counter();total=0;updated=0;measurements=[];records=[]
    # Only currently reporting optimizers. Old sessions do not pollute recent rates.
    for p in (Path(run)/'diagnostics').glob('*.json'):
        try:
            d=json.loads(p.read_text())
            # A partial/copied/older diagnostics document must not break the
            # dashboard or inject nonfinite rates into its JSON response.
            if not isinstance(d,dict):continue
            if any(isinstance(d.get(k),bool) or not isinstance(d.get(k),(int,float)) or not math.isfinite(d[k]) or d[k]<0 for k in ('updated','total')):continue
            if not isinstance(d.get('counts'),dict) or any(not isinstance(k,str) or isinstance(v,bool) or not isinstance(v,int) or v<0 for k,v in d['counts'].items()):continue
            if not isinstance(d.get('measurements',[]),list):continue
            d['measurements']=[finite_data(v) for v in d.get('measurements',[]) if isinstance(v,dict)]
            records.append(d)
        except (OSError,ValueError,KeyError):continue
    newest=max((d['updated'] for d in records),default=0)
    for d in sorted(records,key=lambda d:d['updated']):
        if newest-d['updated']>120:continue
        counts.update(d['counts']);total+=d['total'];updated=max(updated,d['updated']);measurements+=d.get('measurements',[])
    from training_analysis import analyze
    analysis=analyze(measurements,dict(counts))
    defense_total=sum(v for k,v in counts.items() if k.startswith('defense_'))
    return {'analysis':analysis,'stale':time.time()-updated>120,'defense_attempts':defense_total,'save_percentage':100*counts.get('defense_save',0)/defense_total if defense_total else None,'recent_counts':dict(counts),'recent_episodes':sum(counts.values()),'session_episodes':total,'updated':updated}
