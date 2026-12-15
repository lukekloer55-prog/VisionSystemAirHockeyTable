"""Ground-up curriculum decisions. Gates use task outcomes, never training reward."""
from dataclasses import asdict, replace
import math
from skills_env import Curriculum

VERSION = 1
class StopRequested(Exception):
    """Shared cancellation type for imported and command-line coordinators."""
    pass

STAGES = [
    ('nearby', 'Nearby movement and settling', 'movement', {'movement_stage': 1}, .90),
    ('wider', 'Wider reachable movement', 'movement', {'movement_stage': 2}, .85),
    ('approach', 'Approach a stationary puck', 'movement', {'movement_stage': 3}, .85),
    ('moving_approach', 'Approach a slowly moving puck', 'movement', {'movement_stage': 4}, .85),
    ('defense_slow', 'Defend slow incoming pucks', 'game', {'game_drill': 1, 'drill_speed_m_s': .6}, .80),
    ('defense_fast', 'Defend varied incoming pucks', 'game', {'game_drill': 1, 'drill_speed_m_s': 1.5}, .80),
    ('contact', 'Controlled contact: stationary puck', 'game', {'game_drill': 4, 'attack_stationary_fraction': 1.}, .80),
    ('contact_moving', 'Controlled contact: moving puck', 'game', {'game_drill': 4, 'attack_stationary_fraction': 0., 'drill_min_speed_m_s':.1,'drill_speed_m_s':.3}, .75),
    ('straight', 'Straight shots: stationary puck', 'game', {'game_drill': 2, 'attack_stationary_fraction': 1.}, .70),
    ('straight_moving', 'Straight shots: moving puck', 'game', {'game_drill': 2, 'attack_stationary_fraction': 0.,'drill_min_speed_m_s':.1,'drill_speed_m_s':.3}, .70),
    ('bank', 'Bank shots: stationary puck', 'game', {'game_drill': 3, 'attack_stationary_fraction': 1.}, .70),
    ('bank_moving', 'Bank shots: moving puck', 'game', {'game_drill': 3, 'attack_stationary_fraction': 0.,'drill_min_speed_m_s':.1,'drill_speed_m_s':.3}, .70),
    ('control_return', 'Stop an incoming puck and return it', 'game', {'game_drill':5,'drill_min_speed_m_s':.2,'drill_speed_m_s':.6}, .75),
]
# Only shaping weights may adapt. Goal definitions, physics and gates are immutable.
ADAPT = {'braking_cost': (.5, 8.), 'tactical_progress_weight': (1., 8.),
         'pursuit_cost': (.1, 2.), 'shot_alignment_reward': (.5, 4.), 'defense_cost': (.5, 8.)}
DEFAULTS = dict(backend='gpu', worlds=256, cpu_worlds=0, block_steps=262144,
                eval_episodes=32, confirmations=3, max_stage_blocks=40,
                plateau_blocks=12, seed=42, auto_rewards=True, continuous=True, movement_demonstrations=True,
                adaptive_speed=True,max_paddle_speed=1.5,max_paddle_acceleration=4.)

def validate_config(value):
    if not isinstance(value, dict) or set(value)-set(DEFAULTS):raise ValueError('Unknown progression setting')
    c={**DEFAULTS, **value}
    if c['backend'] not in ('cpu','gpu'):raise ValueError('Choose CPU or GPU physics')
    for k,lo,hi in [('worlds',1,256),('cpu_worlds',0,32),('block_steps',128,10000000),
                    ('eval_episodes',32,128),('confirmations',2,5),('max_stage_blocks',4,200),
                    ('plateau_blocks',4,100),('seed',0,1000000)]:
        if type(c[k]) is not int or not lo<=c[k]<=hi:raise ValueError(f'{k} must be an integer from {lo} to {hi}')
    if type(c['auto_rewards']) is not bool:raise ValueError('auto_rewards must be boolean')
    if type(c['continuous']) is not bool:raise ValueError('continuous must be boolean')
    if type(c['movement_demonstrations']) is not bool:raise ValueError('movement_demonstrations must be boolean')
    if type(c['adaptive_speed']) is not bool:raise ValueError('adaptive_speed must be boolean')
    for key,lo,hi in [('max_paddle_speed',.65,3.),('max_paddle_acceleration',1.5,10.)]:
        if type(c[key]) not in (float,int) or not math.isfinite(c[key]) or not lo<=c[key]<=hi:raise ValueError(f'{key} must be in {lo}..{hi}')
    if c['backend']=='cpu' and (c['worlds']>32 or c['cpu_worlds']):raise ValueError('CPU mode supports 1..32 worlds and no extra GPU workers')
    if c['plateau_blocks']>c['max_stage_blocks']:raise ValueError('Plateau budget must not exceed stage budget')
    if c['block_steps']%(128*(c['worlds']+c['cpu_worlds'])):raise ValueError('Block steps must be a multiple of 128 times total worlds')
    return c

def curriculum(stage, weights=None, speed_level=0, config=None):
    # Fixed physical task difficulty; shaping weights cannot make tests easier.
    c=replace(Curriculum(), target_hold_seconds=.30, paddle_speed_limit_m_s=.65,
              paddle_accel_limit_m_s2=1.5, shot_speed_m_s=1., approach_speed_m_s=.65,
              **STAGES[stage][3])
    if type(speed_level) is not int or not 0<=speed_level<=2:raise ValueError('Speed level must be 0..2')
    cfg=DEFAULTS | (config or {})
    fraction=speed_level/2
    c=replace(c,paddle_speed_limit_m_s=.65+fraction*(cfg['max_paddle_speed']-.65),
              paddle_accel_limit_m_s2=1.5+fraction*(cfg['max_paddle_acceleration']-1.5),
              approach_speed_m_s=.65+fraction*(cfg['max_paddle_speed']-.65))
    if c.game_drill in (2,3,4) and c.attack_stationary_fraction==0:
        c=replace(c,drill_speed_m_s=.3+fraction*.7)
    # Reward trials cannot silently change task difficulty or limits.
    if set(weights or {})-set(ADAPT):raise ValueError('Only approved shaping weights may adapt')
    return replace(c, **(weights or {})).validate()

STRICT_FAILURE_LIMIT=.02
GAME_FAILURE_LIMIT=.10
MINOR_EXIT_M=.002
MINOR_OUTWARD_M_S=.10

def classify_failure(env,info,seed):
    """Characterize a terminal simulated failure without modifying its reward or outcome."""
    from table_demo import WIDTH,LENGTH
    example={'seed':int(seed),'reason':'unclassified'}
    if info['outcome']=='invalid_physics':
        return {**example,'reason':'invalid_physics'}
    reasons=[r for r in info.get('failure_reasons',[]) if r]
    if 'linkage_separation' in reasons:
        return {**example,'reason':'linkage_separation'}
    if reasons!=['table_exit']:return example
    position,velocity=env.paddle(0)
    radius=env.settings.paddle_diameter_m/2
    if not all(math.isfinite(v) for v in (*position,*velocity,radius)):
        return {**example,'reason':'invalid_physics'}
    # Use the same disk/rail boundaries as SkillsEnv.finish_step. For a corner
    # both the largest penetration and the fastest outward component must qualify.
    edges=[(abs(float(x))+radius-span/2,float(v) if x>0 else -float(v))
           for x,v,span in zip(position,velocity,(WIDTH,LENGTH)) if abs(x)>span/2-radius]
    if not edges:return example
    over=max(a for a,_ in edges);speed=max(0.,max(b for _,b in edges))
    small=over<=MINOR_EXIT_M+1e-12 and speed<=MINOR_OUTWARD_M_S
    return {**example,'reason':'minor_table_exit' if small else 'table_exit',
            'overrun_mm':round(over*1000,5),'outward_m_s':round(speed,6)}

def _check(label,value,limit,minimum=False,percent=True):
    valid=math.isfinite(value) and value>=0 and (not percent or value<=1)
    passed=valid and (value>=limit if minimum else value<=limit)
    fmt=lambda x:format(x,'.1%') if percent else format(x,'.2f')
    return dict(label=label,actual=fmt(value) if valid else 'invalid',
                limit=('≥ ' if minimum else '≤ ')+fmt(limit),passed=bool(passed))

def mechanical_checks(stage,r,strict=False):
    """Only measured small rail exits qualify for the game training allowance."""
    game=not strict and STAGES[stage][2]=='game'
    count=r.get('failure_counts',{});n=r.get('episodes',0)
    total=r['failure_rate']
    checks=[_check('Arm / physics failures',total,GAME_FAILURE_LIMIT if game else STRICT_FAILURE_LIMIT)]
    valid=(isinstance(count,dict) and type(n) is int and n>0 and
           all(k in ('minor_table_exit','table_exit','linkage_separation','invalid_physics')
               and type(v) is int and v>=0 for k,v in count.items()) and
           math.isclose(sum(count.values())/n,total,abs_tol=1e-12))
    if not valid:
        checks.append(dict(label='Failure classification',actual='Incomplete',limit='All failures classified',passed=False))
        return checks
    checks.append(_check('Invalid physics',count.get('invalid_physics',0)/max(n,1),0.))
    if game:
        major=count.get('linkage_separation',0)+count.get('table_exit',0)
        checks.append(_check('Linkage or larger rail exits',major/max(n,1),STRICT_FAILURE_LIMIT))
    return checks

def gate_checks(stage,result,retention=False,strict=False):
    required=round(STAGES[stage][4]-(.10 if retention else 0.),8)
    checks=[_check('Success',result['success_rate'],required,minimum=True),
            *mechanical_checks(stage,result,strict),
            _check('Restricted commands',result['guard_fraction'],.25)]
    if STAGES[stage][2]=='movement':
        checks.extend([_check('Overshoot crossings (90th percentile)',result['overshoot_p90'],2.,percent=False),
                       _check('Successful movement time / limit',result['successful_time_fraction'],.8)])
    return checks

def _reasons(checks):
    return [f"{c['label']} {c['actual']} (requires {c['limit']})" for c in checks if not c['passed']]

def gates(stage,result,retention=False,*,strict=False):
    return _reasons(gate_checks(stage,result,retention,strict))

def gate_report(stage,level,result,kind,confirmations,message,retained=(),extra=()):
    """Store the decision independently of the transient training status line."""
    checks=gate_checks(stage,result)
    strict=gates(stage,result,strict=True)
    retained_failures=[]
    for row in retained:
        previous=row['stage'];title=STAGES[previous][1]
        checks.append(dict(label='Retain '+title,actual=', '.join(row['reasons']) or 'Retained',
                           limit='Pass',passed=not row['reasons']))
        strict.extend(title+' — '+why for why in gates(previous,row['result'],True,strict=True))
        if row['result'].get('failure_counts'):
            retained_failures.append(dict(stage=previous,counts=row['result']['failure_counts'],
                                           examples=row['result'].get('failure_examples',[])))
    reasons=_reasons(checks)+list(extra)
    return dict(stage=stage,speed_level=level,kind=kind,checks=checks,passed=not reasons,
                reasons=reasons,strict_passed=not strict,strict_reasons=strict,
                training_only=bool(strict and not reasons),message=message,confirmations=confirmations,
                episodes=result['episodes'],seed=result.get('seed'),failure_counts=result.get('failure_counts',{}),
                failure_examples=result.get('failure_examples',[]),retained_failures=retained_failures)

def better_candidate(stage,new,old,margin=.005):
    if old is None:return True
    # Prefer a passing policy over a higher-scoring policy that failed a gate.
    before=not gates(stage,old);after=not gates(stage,new)
    if before!=after:return after
    return quality(new)>quality(old)+margin

def quality(r):
    return r['success_rate']-2*r['failure_rate']-.1*r['guard_fraction']-.02*min(r['overshoot_p90'],10)

def _comparison(old,new):
    # Small rail excursions still cost reward, a miss and checkpoint quality.
    # Don't count them a second time as severe mechanical regressions when the
    # game policy passes all its current-skill gates. Preserve success-dip checks.
    stage=new.get('stage')
    if stage is not None and STAGES[stage][2]=='game' and not gates(stage,new):
        if gates(stage,old):return new,new
        def without_minor(r):
            minor=r.get('failure_counts',{}).get('minor_table_exit',0)
            return dict(r,failure_rate=max(0.,r['failure_rate']-minor/r['episodes']))
        old,new=without_minor(old),without_minor(new)
    return old,new

def regressed(old,new):
    old,new=_comparison(old,new)
    return (new['success_rate']<old['success_rate']-.10 or
            new['failure_rate']>old['failure_rate']+.02 or quality(new)<quality(old)-.10)


def rollback_decision(state, old, new):
    """Allow one moderate dip to recover, but never defer a mechanical regression."""
    if old is None or not regressed(old,new):
        state['regression_streak']=0
        return 'continue'
    state['regression_streak']=state.get('regression_streak',0)+1
    old,new=_comparison(old,new)
    severe=(new['failure_rate']>old['failure_rate']+.02 or new['guard_fraction']>.5 or
            new['success_rate']<old['success_rate']-.30 or quality(new)<quality(old)-.30)
    return 'rollback' if severe or state['regression_streak']>=2 else 'observe'


def reduce_learning_rate(state):
    old=state.get('learning_rate',3e-4)
    state['learning_rate']=max(1e-5,old*.5)
    state['rollback_count']=state.get('rollback_count',0)+1
    state['regression_streak']=0
    return old,state['learning_rate']


def recovery_profile(cycle, mechanical=False):
    """Bounded sequential optimization trials; not a claim of optimal hyperparameters."""
    if mechanical:return {'name':'careful recovery','learning_rate':3e-5,'entropy_coefficient':0.0}
    profiles=[('steady refinement',1e-4,0.),('gentle exploration',1e-4,.002),
              ('fine adjustment',3e-5,0.),('renewed learning',3e-4,.001)]
    name,rate,entropy=profiles[(cycle-1)%len(profiles)]
    return {'name':name,'learning_rate':rate,'entropy_coefficient':entropy}

def proposal(analysis, weights, rejected):
    for item in analysis.get('suggestions',[]):
        k=item['field']
        if k not in ADAPT:continue
        old=weights.get(k,getattr(Curriculum(),k));lo,hi=ADAPT[k]
        if not lo<=old<=hi:continue
        # A recommendation's minimum cannot bypass the advertised 20% bound.
        new=round(min(hi,old*1.2,max(lo,old*min(1.2,item.get('factor',1.2)),item.get('minimum',0))),5)
        identity=f'{k}:{new}'
        if new<=old or identity in rejected:continue
        return {'field':k,'old':old,'new':new,'id':identity,'reason':item['reason']}
    return None

def plan():
    return [{'id':s[0],'title':s[1],'mode':s[2],'success_required':s[4],
             'settings':asdict(curriculum(i))} for i,s in enumerate(STAGES)]
