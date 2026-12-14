"""Validated reward controls shared by the dashboard and training process."""
from dataclasses import asdict,replace
import json
import math
import os
from pathlib import Path
import uuid
from skills_env import Curriculum

COMMON={
 'command_guard_cost':('Rejected unsafe joint command / second',0,10,.1),
 'trajectory_enabled':('Smooth paddle trajectory guidance: 0 off / 1 on',0,1,1),
 'trajectory_position_cost':('Paddle trajectory position error / metre / second',0,10,.1),
 'trajectory_velocity_cost':('Paddle trajectory velocity error / second',0,5,.1),
 'paddle_speed_limit_m_s':('Planned paddle speed limit (m/s)',.1,3,.1),
 'paddle_accel_limit_m_s2':('Planned paddle acceleration limit (m/s squared)',.1,20,.1),
 'time_cost':('Elapsed time penalty / second',0,5,.05),
 'joint_travel_cost':('Arm travel penalty / radian',0,5,.05),
 'closing_cost':('Narrow-link penalty strength',0,30,.25),
 'min_tip_angle_deg':('Start narrow-link penalty below (degrees)',5,120,1),
 'failure_cost':('Arm / physics failure penalty',0,100,1),
 'center_crossing_cost':('Paddle beyond center line / metre / second',0,100,1),
}
MOVEMENT={
 'movement_stage':('Movement stage: 0 full / 1 nearby / 2 wider / 3 puck approach / 4 moving approach',0,4,1),
 'braking_cost':('Excess speed near movement target penalty',0,20,.1),
 'settling_reward':('Holding still at movement target / second',0,10,.1),
 'reach_reward':('Reach and settle at target',0,100,1),
 'progress_weight':('Progress toward target / metre',0,50,.5),
}
GAME={
 'game_drill':('Solo practice: 0 full play / 1 defense / 2 straight / 3 bank / 4 hit angle / 5 stop and return',0,5,1),
 'drill_min_speed_m_s':('Minimum launch speed (m/s)',.1,5,.1),
 'attack_stationary_fraction':('Attacking pucks stationary fraction (0 all moving, 1 all stopped)',0,1,.05),
 'attack_angle_deg':('Hit drill direction: degrees from forward',-80,80,1),
 'shot_quality_reward':('Shot speed and direction reward',0,30,.5),
 'save_reward':('Defensive clearance reward',0,50,1),
 'drill_speed_m_s':('Maximum launch speed (m/s)',.1,5,.1),
 'intercept_reward':('Reachable puck-path interception reward / second',0,10,.1),
 'intercept_reward_budget':('Maximum interception reward per attempt',0,10,.5),
 'control_speed_m_s':('Attack only below puck speed (m/s)',.05,1,.05),
 'defense_cost':('Distance from goal-cover position / metre / second',0,20,.1),
 'behind_cost':('Puck behind paddle penalty / metre / second',0,20,.1),
 'idle_cost':('Idle away from tactical target / second',0,10,.1),
 'tactical_progress_weight':('Movement toward tactical target / metre',0,20,.1),
 'shot_alignment_reward':('Contact matching suggested shot (shared hit budget)',0,5,.1),
 'shot_progress_weight':('Own shot forward progress / metre',0,10,.1),
 'bank_goal_bonus':('Bank shot goal bonus',0,20,.5),
 'shot_speed_m_s':('Planned outgoing puck speed (m/s)',.2,5,.1),
 'approach_speed_m_s':('Estimated paddle approach speed (m/s)',.1,3,.1),
 'planning_horizon_s':('Intercept look-ahead (seconds)',.1,1.5,.05),
 'goal_reward':('Goal scored reward / conceded penalty',0,100,1),
 'contact_reward':('Useful contact reward',0,5,.1),
 'pursuit_cost':('Distance from attack target penalty',0,5,.05),
 'hit_bonus_budget':('Maximum contact bonuses per rally',0,20,.5),
}

def controls(mode):
 if mode not in ('movement','selfplay','league'):raise ValueError('Unknown training mode')
 return {**COMMON,**(MOVEMENT if mode=='movement' else GAME)}

def validate(mode,values):
 fields=controls(mode)
 if isinstance(values,dict):values={k:v for k,v in values.items() if k!='shot_guidance'}
 # Accept older complete forms, filling only fields introduced by later versions.
 added={'command_guard_cost','trajectory_enabled','trajectory_position_cost','trajectory_velocity_cost','paddle_speed_limit_m_s','paddle_accel_limit_m_s2','intercept_reward','intercept_reward_budget','control_speed_m_s','drill_min_speed_m_s','attack_stationary_fraction','attack_angle_deg','shot_quality_reward','save_reward','center_crossing_cost','braking_cost','settling_reward','movement_stage','game_drill','drill_speed_m_s'}
 if isinstance(values,dict) and set(fields)-added <= set(values) <= set(fields):
  defaults=asdict(Curriculum());values={**{k:defaults[k] for k in set(fields)-set(values)},**values}
 if not isinstance(values,dict) or set(values)!=set(fields):raise ValueError('Send every visible reward field together')
 for name,value in values.items():
  _,low,high,_=fields[name]
  if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not low<=value<=high:raise ValueError(f'{name} must be between {low} and {high}')
 if mode=='league' and values.get('game_drill',0):raise ValueError('Solo drills use Self-play / solo practice, not League')
 Curriculum(**values).validate()
 return values

def atomic_json(path,data):
 path=Path(path);tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
 try:
  with tmp.open('w') as f:
   json.dump(data,f,allow_nan=False);f.flush();os.fsync(f.fileno())
  os.replace(tmp,path)
 finally:
  if tmp.exists():tmp.unlink()

def read_pending_values(path,mode):
 """Malformed queued requests are quarantined, never retried on every resume."""
 path=Path(path)
 try:
  change=json.loads(path.read_text())
  return validate(mode,change['values'])
 except (ValueError,KeyError,TypeError) as error:
  os.replace(path,path.with_name('rejected_rewards.json'))
  atomic_json(path.with_name('reward_update.json'),{'status':'rejected','message':str(error)})
  return None

def apply_pending(env,state,models,store):
 """Training-thread transaction. Self-play waits until BOTH candidates can use new weights."""
 if state['mode']=='league' and state['phase']!='league_start':return None
 if state['mode']=='selfplay' and not (state['phase']=='train_a' and state['trained']==0 and 'a' not in models):return None
 pending=store.path/'pending_rewards.json';processing=store.path/'applying_rewards.json'
 if not processing.exists():
  if not pending.exists():return None
  os.replace(pending,processing)
 previous=env.curriculum;change={};rejected=False
 try:
  change=json.loads(processing.read_text())
  if not isinstance(change,dict):raise ValueError('Reward request must be an object')
  if not isinstance(change.get('revision'),str) or not change['revision']:raise ValueError('Reward request needs a revision')
  if state.get('reward_update',{}).get('revision')==change['revision']:
   processing.unlink();return None
  values=validate(state['mode'],change['values'])
  new=replace(previous,**values).validate()
  env.set_curriculum(new)
  state['curriculum']=asdict(new)
  state['reward_update']={'revision':change['revision'],'status':'applied','values':values,'steps':state['total_steps'],'round':state['round']}
 except (ValueError,KeyError,TypeError) as error:
  env.curriculum=previous
  state['curriculum']=asdict(previous);rejected=True
  state['reward_update']={'revision':change.get('revision') if isinstance(change,dict) else None,'status':'rejected','message':str(error)}
 folder=store.save(state,models)
 store.event({'event':'reward_update',**state['reward_update']})
 if rejected:os.replace(processing,store.path/'rejected_rewards.json')
 else:processing.unlink()
 return folder
