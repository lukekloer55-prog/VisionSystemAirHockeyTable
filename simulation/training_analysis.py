"""Conservative, explainable reward suggestions. Never changes settings itself."""
from collections import Counter

def analyze(episodes,outcomes):
    rows=[e for e in episodes if e.get('steps',0)>0 and not e.get('mixed_settings')]
    latest=rows[-1].get('settings') if rows else None
    mode=rows[-1].get('mode') if rows else None
    rows=[e for e in rows if e.get('settings')==latest and e.get('mode')==mode]
    outcomes=Counter(e.get('outcome','unknown') for e in rows) if any('outcome' in e for e in rows) else outcomes
    n=len(rows);counts=Counter();rewards=Counter();totals=Counter()
    for e in rows:
        counts.update(e.get('stage_counts',{}));rewards.update(e.get('reward_totals',{}))
        for k,v in e.items():
            if isinstance(v,(int,float)):totals[k]+=v
    steps=max(totals['steps'],1);setup=max(totals['setup_steps'],1)
    metrics={'episodes':n,'mode':mode,'settings':latest,'steps':totals['steps'],'contact_attempt_rate':sum(e.get('contacts',0)>0 for e in rows)/max(n,1),'guard_fraction':totals['guard_steps']/steps,'idle_fraction':totals['idle_steps']/steps,'setup_idle_fraction':totals['setup_idle_steps']/setup,'mean_shot_error_deg':totals['angle_error_sum']/totals['angle_count'] if totals['angle_count'] else None,'trajectory_position_error_m':totals['trajectory_position_error_sum']/totals['trajectory_steps'] if totals['trajectory_steps'] else None,'trajectory_velocity_error_m_s':totals['trajectory_velocity_error_sum']/totals['trajectory_steps'] if totals['trajectory_steps'] else None,'stage_steps':dict(counts),'mean_reward_components':{k:v/max(n,1) for k,v in rewards.items()}}
    suggestions=[];notes=[]
    if metrics['guard_fraction']>.25:notes.append('More than 25% of commands were restricted by the arm guard. Inspect trajectory feasibility and lower speed demands before increasing pursuit rewards.')
    if n<30:return {'metrics':metrics,'suggestions':[],'notes':['Collect at least 30 completed episodes with this update before changing rewards.']}
    failures=sum(v for k,v in outcomes.items() if any(x in k for x in ('table_exit','linkage','invalid_physics','arm_failure')))/max(sum(outcomes.values()),1)
    if failures>.2:
        notes.append('More than 20% of episodes end in arm/physics failures. Inspect geometry, commands and controller behavior before increasing pursuit rewards.')
        return {'metrics':metrics,'suggestions':[],'notes':notes}
    if totals['intercept_steps']>=100 and totals['covered_intercept_steps']/totals['intercept_steps']<.2 and metrics['contact_attempt_rate']<.5:
        suggestions.append({'field':'tactical_progress_weight','factor':1.2,'minimum':.1,'reason':'Under 20% coverage of reachable intercept targets and contact in fewer than half of episodes; trial stronger progress toward the tactical target.'})
    if totals['near_target_steps']>=100 and totals['near_target_fast_steps']/totals['near_target_steps']>.4:
        suggestions.append({'field':'braking_cost','factor':1.2,'minimum':.1,'reason':'Speed exceeds the settle limit in more than 40% of steps within 15 cm of the movement target; trial stronger braking.'})
    if totals['setup_steps']>=100 and metrics['setup_idle_fraction']>.4:
        suggestions.append({'field':'pursuit_cost','factor':1.2,'minimum':.1,'reason':f"Idle away from setup target during {metrics['setup_idle_fraction']:.0%} of setup steps; trial a modestly stronger approach penalty."})
    if totals['angle_count']>=20 and metrics['mean_shot_error_deg']>30:
        suggestions.append({'field':'shot_alignment_reward','factor':1.2,'minimum':.2,'reason':f"Mean outgoing direction error {metrics['mean_shot_error_deg']:.1f} degrees across {int(totals['angle_count'])} contacts; trial more alignment reward."})
    if totals['recovery_steps']>=100 and totals['recovery_distance_sum']/totals['recovery_steps']>.2:
        suggestions.append({'field':'defense_cost','factor':1.2,'minimum':.1,'reason':'Mean recovery distance exceeds 20 cm; trial a stronger defensive-position penalty.'})
    if not suggestions:notes.append('No strong reward-change signal in this sample. Keep settings and collect more trials.')
    notes.append('Heuristic suggestions, not proof of cause. Change one reward at a time, compare the same drill/speed settings, and keep the prior checkpoint.')
    return {'metrics':metrics,'suggestions':suggestions,'notes':notes}
