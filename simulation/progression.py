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

def gates(stage, result, retention=False):
    required=STAGES[stage][4]-(.10 if retention else 0.)
    reasons=[]
    if result['success_rate']<required:reasons.append(f"Success {result['success_rate']:.0%}; needs {required:.0%}")
    if result['failure_rate']>.02:reasons.append('Arm/physics failures exceed 2%')
    if result['guard_fraction']>.25:reasons.append('More than 25% of commands restricted')
    if STAGES[stage][2]=='movement':
        if result['overshoot_p90']>2:reasons.append('Repeated overshoot: 90th percentile exceeds two crossings')
        if result['successful_time_fraction']>.8:reasons.append('Successful approaches consume over 80% of the time limit on average')
    return reasons

def quality(r):
    return r['success_rate']-2*r['failure_rate']-.1*r['guard_fraction']-.02*min(r['overshoot_p90'],10)

def regressed(old,new):
    return (new['success_rate']<old['success_rate']-.10 or
            new['failure_rate']>old['failure_rate']+.02 or quality(new)<quality(old)-.10)


def rollback_decision(state, old, new):
    """Allow one moderate dip to recover, but never defer a mechanical regression."""
    if old is None or not regressed(old,new):
        state['regression_streak']=0
        return 'continue'
    state['regression_streak']=state.get('regression_streak',0)+1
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
