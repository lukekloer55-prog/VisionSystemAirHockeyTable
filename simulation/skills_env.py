"""Movement curriculum and two physical PlotClock players. Simulation only."""
from dataclasses import dataclass, asdict
from copy import deepcopy
import math
import xml.etree.ElementTree as ET
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
from airhockey_env import AirHockeyEnv, Settings, training_model
from plotclock_demo import P, BASE_Y, chain, motor_targets, wrap, TORQUE
from table_demo import WIDTH, LENGTH, RADIUS
from servo_profile import torque as servo_torque

SCHEMA = 'plotclock-consistent-v3-obs36'
PREVIOUS_SCHEMA = 'plotclock-tactical-v2-obs36'
LEGACY_SCHEMA = 'plotclock-movement-selfplay-v1-obs24'
def compatible_schema(value):return value in (SCHEMA,PREVIOUS_SCHEMA,LEGACY_SCHEMA)

@dataclass
class Curriculum:
    target_tolerance_m: float = .015
    target_hold_seconds: float = .12
    target_speed_limit_m_s: float = .12
    movement_seconds: float = 5.0
    rally_seconds: float = 12.0
    reach_reward: float = 15.0
    progress_weight: float = 12.0
    time_cost: float = .5
    joint_travel_cost: float = .3
    closing_cost: float = 4.0
    min_tip_angle_deg: float = 35.0
    failure_cost: float = 20.0
    center_crossing_cost: float = 20.0
    braking_cost: float = 2.0
    settling_reward: float = 2.0
    movement_stage: float = 0.0
    game_drill: float = 0.0
    drill_speed_m_s: float = 1.5
    drill_min_speed_m_s: float = .2
    attack_stationary_fraction: float = .5
    shot_quality_reward: float = 10.0
    save_reward: float = 15.0
    attack_angle_deg: float = 0.0
    goal_reward: float = 30.0
    contact_reward: float = .5
    pursuit_cost: float = .2
    hit_bonus_budget: float = 4.0
    shot_guidance: float = 1.0
    intercept_reward: float = 2.0
    intercept_reward_budget: float = 2.0
    control_speed_m_s: float = .45
    defense_cost: float = 2.0
    behind_cost: float = 2.0
    idle_cost: float = .5
    tactical_progress_weight: float = 3.0
    shot_alignment_reward: float = 1.0
    shot_progress_weight: float = 2.0
    bank_goal_bonus: float = 2.0
    shot_speed_m_s: float = 1.5
    approach_speed_m_s: float = 1.0
    planning_horizon_s: float = .6
    command_guard_cost: float = 1.0
    trajectory_enabled: float = 1.0
    trajectory_position_cost: float = 2.0
    trajectory_velocity_cost: float = .2
    paddle_speed_limit_m_s: float = 1.5
    paddle_accel_limit_m_s2: float = 4.0
    def validate(self):
        weights={'command_guard_cost','trajectory_enabled','trajectory_position_cost','trajectory_velocity_cost','intercept_reward','intercept_reward_budget','attack_stationary_fraction','shot_quality_reward','save_reward','attack_angle_deg','braking_cost','settling_reward','movement_stage','game_drill','center_crossing_cost','reach_reward','progress_weight','time_cost','joint_travel_cost','closing_cost','failure_cost','goal_reward','contact_reward','pursuit_cost','hit_bonus_budget','shot_guidance','defense_cost','behind_cost','idle_cost','tactical_progress_weight','shot_alignment_reward','shot_progress_weight','bank_goal_bonus'}
        for k,v in asdict(self).items():
            if not math.isfinite(v) or (v<0 and k!='attack_angle_deg') or (v==0 and k not in weights):
                raise ValueError(f'{k} must be finite and nonnegative (timing/geometry must be positive)')
        if self.trajectory_enabled not in (0,1):raise ValueError('Trajectory guidance must be 0 or 1')
        if self.movement_stage not in (0,1,2,3,4):raise ValueError('Movement stage must be 0..4')
        if self.game_drill not in (0,1,2,3,4,5):raise ValueError('Game drill must be 0..5')
        if not 0<=self.attack_stationary_fraction<=1:raise ValueError('Stationary fraction must be 0..1')
        if not -80<=self.attack_angle_deg<=80:raise ValueError('Attack angle must be -80..80 degrees')
        if self.drill_min_speed_m_s>self.drill_speed_m_s:raise ValueError('Minimum launch speed exceeds maximum')
        if self.shot_guidance not in (0,1):raise ValueError('Shot guidance must be 0 or 1')
        if self.target_hold_seconds>self.movement_seconds:raise ValueError('Target hold must fit within a movement episode')
        if not 5<=self.min_tip_angle_deg<=150: raise ValueError('Tip angle must be 5..150 degrees')
        return self


def arena_model(settings, mode, solo=False):
    root=ET.fromstring(training_model(settings, return_xml=True));world=root.find('worldbody')
    if mode=='game':
        # Rotate the complete second linkage 180 degrees, preserving its handedness.
        wrapper=ET.SubElement(world,'body',name='opponent_frame',quat='0 0 0 1')
        def clone(element):
            element=deepcopy(element)
            for node in element.iter():
                for attr in ('name','joint','site1','site2','body1','body2'):
                    if attr in node.attrib: node.set(attr,'opp_'+node.get(attr))
            return element
        for name in ('left_upper','right_upper'):
            wrapper.append(clone(world.find(f"body[@name='{name}']")))
        wrapper.append(clone(world.find("geom[@name='fixed_base']")))
        for section in ('actuator','equality'):
            for node in list(root.find(section)):root.find(section).append(clone(node))
    else:
        puck=world.find("body[@name='puck']/geom")
        puck.set('contype','2');puck.set('conaffinity','2');puck.set('rgba','.15 .15 .15 1')
        for geom in world.findall('geom'):
            if geom.get('name') in ('left','right','near','far'):geom.set('contype','3');geom.set('conaffinity','3')
    if solo:
        # Keep the checkpoint/state layout, but remove the opponent from play.
        wrapper=world.find("body[@name='opponent_frame']")
        wrapper.set('pos','0 0 -10')
        for geom in wrapper.iter('geom'):
            geom.set('contype','0');geom.set('conaffinity','0');geom.set('rgba','0 0 0 0')
    marker=ET.SubElement(world,'body',name='movement_target',mocap='true',pos='0 0 .025')
    ET.SubElement(marker,'site',name='movement_target_site',type='sphere',size='.015',rgba='1 0 .8 1' if mode=='movement' else '0 0 0 0')
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


class SkillsEnv(gym.Env):
    metadata={'render_modes':['human'],'render_fps':50}
    def __init__(self, mode='movement', settings=None, curriculum=None, render_mode=None):
        if mode not in ('movement','game'):raise ValueError('mode must be movement or game')
        self.mode=mode;self.settings=(settings or Settings()).validate()
        self.curriculum=(curriculum or Curriculum()).validate()
        self.render_mode=render_mode;self.viewer=None;self.opponent=None
        self.solo=bool(mode=='game' and self.curriculum.game_drill)
        self.model=arena_model(self.settings,mode,self.solo);self.data=mujoco.MjData(self.model)
        self.action_space=spaces.Box(-1,1,(2,),np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(36,),np.float32)
        self.workspace=self.target_workspace()
        self.commands=np.zeros((2,2));self.target=np.zeros(2);self.done=True
        self.joints=['left_motor','left_elbow','right_motor','right_elbow']
        self.guard_blocks=[False,False];self.approach_velocity=np.zeros(2)
        self.active=[False,False];self.hit_budget=[self.curriculum.hit_bonus_budget]*2;self.hold=0.

    def set_curriculum(self, curriculum):
        if self.mode=='game' and bool(curriculum.game_drill)!=self.solo and not getattr(self,'evaluation',False):raise ValueError('Create a new run to switch between solo drills and full play')
        previous=self.curriculum
        self.curriculum=curriculum.validate()
        try:
            workspace=self.target_workspace()
        except Exception:
            self.curriculum=previous
            raise
        self.workspace=workspace
        if previous!=self.curriculum and hasattr(self,'trajectories'):
            from paddle_trajectory import PaddleTrajectory
            self.trajectories=[PaddleTrajectory(),PaddleTrajectory()];self._sampled_trajectories=None
        if hasattr(self,'episode_analysis') and previous!=self.curriculum:self.episode_analysis['mixed_settings']=True
        self._advice_cache={}

    def target_workspace(self):
        if self.mode=='movement':
            # Targets cover the whole own half, even outside current motor reach.
            r=self.settings.paddle_diameter_m/2
            return np.array([[x,y] for x in (-WIDTH/2+r,WIDTH/2-r)
                             for y in (-LENGTH/2+r,-r)])
        samples=AirHockeyEnv._workspace_samples(self)
        workspace=np.array([p for p in samples if self.target_valid(p)])
        if len(workspace)<2:raise ValueError('No reachable targets at that angle threshold')
        return workspace

    def target_valid(self, point):
        if self.mode=='movement':
            r=self.settings.paddle_diameter_m/2
            point=np.asarray(point)
            return bool(point.shape==(2,) and np.isfinite(point).all()
                        and abs(point[0])<WIDTH/2-r and -LENGTH/2+r<point[1]<-r)
        return self.arm_target_valid(point)

    def arm_target_valid(self,point,margin_deg=0.):
        try:q=motor_targets(np.asarray(point)-[0,BASE_Y])
        except ValueError:return False
        if np.max(np.abs(q))>self.settings.action_angle_rad:return False
        elbows=[]
        for i,side in enumerate(('left','right')):
            length,_,home,_=chain(side)
            elbows.append(P[side+'_base']+length*np.array([math.cos(home+q[i]),math.sin(home+q[i])])+[0,BASE_Y])
        a,b=[e-point for e in elbows]
        angle=math.degrees(math.acos(float(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
        return self.curriculum.min_tip_angle_deg+margin_deg<angle<175-margin_deg

    def _prefix(self,side):return '' if side==0 else 'opp_'
    def _q(self,side,velocity=False):
        return np.array([getattr(self.data.joint(self._prefix(side)+n),'qvel' if velocity else 'qpos')[0] for n in self.joints])
    def paddle(self,side):
        site=self.model.site(self._prefix(side)+'left_tip').id
        jac=np.zeros((3,self.model.nv));mujoco.mj_jacSite(self.model,self.data,jac,None,site)
        sign=1 if side==0 else -1
        return self.data.site_xpos[site,:2].copy()*sign,(jac@self.data.qvel)[:2]*sign
    def tip_angle(self,side):
        prefix=self._prefix(side);tip=self.data.site(prefix+'left_tip').xpos[:2]
        vectors=[self.data.body(prefix+s+'_lower').xpos[:2]-tip for s in ('left','right')]
        a,b=vectors;den=np.linalg.norm(a)*np.linalg.norm(b)
        return math.degrees(math.acos(float(np.clip(a@b/max(den,1e-12),-1,1))))
    def puck(self,side=0):
        sign=1 if side==0 else -1
        return np.array([self.data.joint('puck_'+a).qpos[0] for a in ('x','y')])*sign,np.array([self.data.joint('puck_'+a).qvel[0] for a in ('x','y')])*sign
    def guided(self):return self.mode=='game'

    def defending(self,side=0):
        return self.sequence[side].stage in ('intercept','control','recover') if hasattr(self,'sequence') else True

    def prediction(self,side=0):
        from tactics import puck_path,interception
        cache=getattr(self,'_prediction_cache',{})
        if side not in cache:
            p,v=self.puck(side);pad,_=self.paddle(side)
            points,times=puck_path(p,v,max(1.5,self.curriculum.planning_horizon_s))
            target,arrival=interception(points,times,pad,self.settings.paddle_diameter_m/2,
                                        min(self.curriculum.approach_speed_m_s,self.curriculum.paddle_speed_limit_m_s),
                                        lambda q:self.arm_target_valid(q,margin_deg=8.),self.curriculum.paddle_accel_limit_m_s2)
            cache[side]=(points,times,target,arrival)
        self._prediction_cache=cache
        return cache[side]

    def advice(self,side=0):
        from tactics import plan
        cache=getattr(self,'_advice_cache',{})
        if side in cache:return cache[side]
        if side not in cache:
            p,v=self.puck(side);pad,_=self.paddle(side);other,ov=self.paddle(1-side)
            if self.solo:other,ov=np.array([-100.,-100.]),np.zeros(2)
            cache[side]=plan(p,v,pad,-other,-ov,self.settings.paddle_diameter_m/2,
                self.curriculum.shot_speed_m_s,self.curriculum.approach_speed_m_s,self.curriculum.planning_horizon_s,
                defending=self.defending(side),shot_kinds=([0] if self.curriculum.game_drill==2 else [-1,1] if self.curriculum.game_drill==3 else None) if not (getattr(self,'unlimited_rally',False) or getattr(self,'evaluation',False)) else None)
        if cache[side].defending and v[1]<-.02:
            points,times,target,arrival=self.prediction(side)
            if target is not None:
                cache[side].target=target.copy();cache[side].contact=target.copy();cache[side].time=arrival;cache[side].valid=True
        if self.solo and self.curriculum.game_drill==4 and not cache[side].defending:
            a=cache[side];theta=math.radians(self.curriculum.attack_angle_deg)
            direction=np.array([math.sin(theta),math.cos(theta)])
            a.direction=direction;a.strike_velocity=direction*self.curriculum.shot_speed_m_s
            normal=self.curriculum.shot_speed_m_s*direction-v
            normal/=max(np.linalg.norm(normal),1e-9)
            a.target=a.contact-(RADIUS+self.settings.paddle_diameter_m/2)*normal
            a.path=[a.contact.copy(),a.contact+.5*direction];a.valid=True;a.kind=0
        if hasattr(self,'sequence'):cache[side]=self.sequence[side].shape(cache[side],self.settings.paddle_diameter_m/2)
        a=cache[side]
        if self.solo and self.curriculum.game_drill==1 and a.defending:
            # A waiting position needs room to brake before the linkage
            # straightens. A timed interception or a post-contact hold is
            # different: retain its actual position.
            stage=self.sequence[side].stage
            if stage=='recover' or (stage=='intercept' and not a.valid):
                a.target[1]=max(a.target[1],-.70)
                a.defend[1]=max(a.defend[1],-.70)
                if stage=='recover':a.contact=a.target.copy()
                elif (self.curriculum.drill_speed_m_s>.6 and v[1]<-.02
                      and np.linalg.norm(v)>.6 and p[1]>-.54):
                    # In varied-speed defense, a fast shot can reach the
                    # goal before a trip back to the goal mouth finishes.
                    # Cover its earlier crossing if no timed intercept exists.
                    from tactics import advance
                    x=advance(p,v,(-.54-p[1])/v[1])[0][0]
                    cover=np.array([np.clip(x,-.32,.32),-.54])
                    if self.arm_target_valid(cover,margin_deg=8.):
                        a.target=cover
                        a.defend=cover.copy()
        if a.defending and not self.arm_target_valid(a.target,margin_deg=8.):
            # Goal cover must not demand the near-straight bottom-centre pose.
            for y in np.linspace(a.target[1],-.45,41):
                q=np.array([a.target[0],y])
                if self.arm_target_valid(q,margin_deg=8.):a.target=q;a.time=0.;break
        self._advice_cache=cache
        return cache[side]

    def update_trajectories(self,dt):
        if not self.curriculum.trajectory_enabled:return
        for side in range(1 if self.mode=='movement' or self.solo else 2):
            a=self.advice(side) if self.mode=='game' else None
            p,v=self.paddle(side);stage=self.sequence[side].stage if a is not None else 'movement'
            destination=a.target if a is not None else self.target
            end_velocity=a.strike_velocity if stage=='strike' else self.approach_velocity if self.mode=='movement' and self.curriculum.movement_stage==4 else np.zeros(2)
            radius=self.settings.paddle_diameter_m/2
            def reachable(q):
                return bool(abs(q[0])<WIDTH/2-radius and -LENGTH/2+radius<q[1]<-radius and self.arm_target_valid(q,margin_deg=8. if stage in ('intercept','control','recover') else 3.))
            generation=getattr(self.trajectories[side],'generation',0)
            trajectory=self.trajectories[side]
            vmax=self.curriculum.paddle_speed_limit_m_s
            amax=self.curriculum.paddle_accel_limit_m_s2
            if (self.solo and self.curriculum.game_drill==1 and destination[1]<-.54
                    and (stage=='recover' or (stage=='intercept' and a.time==0.))):
                # No deadline on the return to goal cover. Full stage speed
                # is available as soon as there is a timed interception.
                vmax=min(vmax,.65)
                amax=min(amax,1.5)
            avoid=(self.mode=='movement' and self.curriculum.movement_stage>=3) or (self.mode=='game' and stage in ('setup','recover'))
            if avoid:
                from puck_avoidance import update_curve,CLEARANCE_M
                puck,puck_velocity=self.puck(side)
                center=puck+.05*puck_velocity
                clearance=RADIUS+radius+CLEARANCE_M+.05*np.linalg.norm(puck_velocity)
                update_curve(trajectory,dt,p,v,destination,end_velocity,stage,
                             vmax,amax,
                             reachable,center,clearance)
            else:
                if getattr(trajectory,'smooth_clock',False):trajectory.stage=None
                trajectory.update(dt,p,v,destination,end_velocity,stage,vmax,amax,reachable,a.time if stage=='intercept' else 0.,tracking=self.mode=='movement' and self.curriculum.movement_stage==4)
            if trajectory.valid and generation!=trajectory.generation:
                joints=[motor_targets(q-[0,BASE_Y]) for q in trajectory.points]
                trajectory.limit_joint_slew(joints,self.settings.target_slew_rad_s)
                trajectory.deadline_missed=bool(stage=='intercept' and a.time>0 and trajectory.duration>a.time)
            if stage=='strike' and self.trajectories[side].valid:self.sequence[side].strike_limit=max(.45,self.trajectories[side].duration+.18)

    def trajectory_state(self,side=0,include_points=True):
        if not self.curriculum.trajectory_enabled:return {'valid':False,'points':[]}
        if self._sampled_trajectories is not None:return self._sampled_trajectories[side] if side<len(self._sampled_trajectories) else {'valid':False,'points':[],'reason':'older live sample has no trajectory'}
        return self.trajectories[side].snapshot(include_points=include_points)

    def begin_step(self):
        # Freeze the previous target for progress credit: moving the target cannot
        # itself generate a reward. Used by BOTH CPU and MJX paths.
        self._advice_cache={};self._prediction_cache={}
        self.wall_contact=False
        self.guard_blocks=[False,False]
        if self.mode=='movement' and self.curriculum.movement_stage>=3:self.update_approach_target()
        self._trajectory_goal=None
        if self.curriculum.trajectory_enabled and self.trajectories[0].valid:
            self._trajectory_goal=self.trajectories[0].next_reference(self.settings.control_dt)
        self._old_puck=self.puck()[0].copy()
        if self.mode=='game':
            self._old_advice=self.advice(0)
            self._old_target_distance=float(np.linalg.norm(self.paddle(0)[0]-self._old_advice.target))

    def observation(self,side=0):
        p,v=self.puck(side)
        pad,padv=self.paddle(side)
        if self.mode=='game' and not self.solo:
            other,otherv=self.paddle(1-side);other=-other;otherv=-otherv
        else:other=otherv=np.zeros(2)
        duration=self.curriculum.movement_seconds if self.mode=='movement' else self.curriculum.rally_seconds
        extra=self.advice(side).features() if self.mode=='game' and self.guided() else np.zeros(12)
        if self.mode=='movement':
            extra[0:2]=[0,-LENGTH/2+self.settings.paddle_diameter_m/2+.08]
            extra[2:4]=self.target;extra[6:8]=self.target;extra[11]=float(self.arm_target_valid(self.target))
        trajectory=self.trajectory_state(side,include_points=False)
        if trajectory['valid']:extra[2:4]=trajectory['position'];extra[4:6]=trajectory['velocity'];extra[8]=trajectory['arrival_seconds']
        elif self.curriculum.trajectory_enabled:
            extra[2:4]=pad;extra[4:6]=0;extra[11]=0
        return np.asarray([*p,*v,*self._q(side),*self._q(side,True),*pad,*padv,*self.commands[side],*other,*otherv,max(0,1-self.data.time/duration),float(self.mode=='movement'),*extra],np.float32)

    def sample_target(self):
        lo=self.workspace.min(axis=0);hi=self.workspace.max(axis=0);pad,_=self.paddle(0)
        r=self.settings.paddle_diameter_m/2
        for _ in range(10000):
            stage=self.curriculum.movement_stage
            radius=.18 if stage==1 else .40 if stage==2 else None
            p=self.np_random.uniform(np.maximum(lo,pad-radius),np.minimum(hi,pad+radius)) if radius else self.np_random.uniform(lo,hi)
            if radius and np.linalg.norm(p-pad)>radius:continue
            if stage:
                if not self.arm_target_valid(p):continue
                try:q=motor_targets(p-[0,BASE_Y])
                except ValueError:continue
                if np.max(np.abs(q))>self.settings.action_angle_rad:continue
            if abs(p[0])<WIDTH/2-r and -LENGTH/2+r<p[1]<-r and self.target_valid(p) and np.linalg.norm(p-pad)>.04:return p
        raise RuntimeError('Cannot sample a movement target inside the robot half')

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);mujoco.mj_resetData(self.model,self.data)
        target=np.array([0.,P['tip'][1]]);angles=motor_targets(target)
        for side in range(2 if self.mode=='game' else 1):
            for i,name in enumerate(('left','right')):
                l,_,home,home_elbow=chain(name);theta=home+angles[i]
                elbow=P[name+'_base']+l*np.array([math.cos(theta),math.sin(theta)])
                self.data.joint(self._prefix(side)+name+'_motor').qpos[0]=angles[i]
                self.data.joint(self._prefix(side)+name+'_elbow').qpos[0]=wrap(math.atan2(*(target-elbow)[::-1])-theta-home_elbow)
            self.commands[side]=angles
        self.guard_blocks=[False,False];self.approach_velocity=np.zeros(2)
        self.active=[False,False];self.hit_budget=[self.curriculum.hit_bonus_budget]*2;self.hold=0.;self.done=False
        self.travel=0.;self.steps=0;self._advice_cache={};self.last_hitter=None;self.bank_after_hit=False;self._old_advice=None
        # Seeded serve direction is balanced by swapping players during match evaluation.
        self.data.joint('puck_x').qpos[0]=self.np_random.uniform(-.10,.10)
        self.data.joint('puck_y').qpos[0]=0
        vx=self.np_random.uniform(-.12,.12);vy=self.np_random.choice([-1,1])*self.np_random.uniform(.6,.9)
        self.data.joint('puck_x').qvel[0]=vx if self.mode=='game' else 0
        self.data.joint('puck_y').qvel[0]=vy if self.mode=='game' else 0
        # Evaluation games always keep balanced ordinary serves.
        if self.mode=='game' and not (getattr(self,'unlimited_rally',False) or getattr(self,'evaluation',False)):
            drill=self.curriculum.game_drill
            if self.solo:
                launch_speed=self.np_random.uniform(self.curriculum.drill_min_speed_m_s,self.curriculum.drill_speed_m_s)
                if drill in (1,5):
                    # Sample a source and a goal-mouth intercept: every launch threatens the goal.
                    source=np.array([self.np_random.uniform(-WIDTH*.4,WIDTH*.4),self.np_random.uniform(.15,LENGTH*.4)])
                    aim=np.array([self.np_random.uniform(-.127+RADIUS,.127-RADIUS),-LENGTH/2-RADIUS])
                    velocity=aim-source;velocity*=launch_speed/np.linalg.norm(velocity)
                else:
                    for _ in range(100):
                        source=np.array([self.np_random.uniform(-WIDTH*.30,WIDTH*.30),self.np_random.uniform(-LENGTH*.35,-.16)])
                        if np.linalg.norm(source-(target+[0,BASE_Y]))>RADIUS+self.settings.paddle_diameter_m/2+.02:break
                    theta=self.np_random.uniform(-math.pi,math.pi)
                    velocity=launch_speed*np.array([math.cos(theta),math.sin(theta)])
                    if self.np_random.random()<self.curriculum.attack_stationary_fraction:velocity[:]=0
                for i,axis in enumerate(('x','y')):
                    self.data.joint('puck_'+axis).qpos[0]=source[i]
                    self.data.joint('puck_'+axis).qvel[0]=velocity[i]
        from play_sequence import PlaySequence
        from paddle_trajectory import PaddleTrajectory
        self.trajectories=[PaddleTrajectory(),PaddleTrajectory()];self._sampled_trajectories=None
        self.sequence=[PlaySequence(),PlaySequence()];self.analysis_settings=asdict(self.curriculum);self.episode_analysis={'steps':0,'contacts':0,'idle_steps':0,'setup_steps':0,'setup_idle_steps':0,'recovery_steps':0,'recovery_distance_sum':0.,'intercept_steps':0,'covered_intercept_steps':0,'near_target_steps':0,'near_target_fast_steps':0,'angle_count':0,'angle_error_sum':0.,'stage_counts':{},'reward_totals':{}}
        self.controlled_contacts=[False,False];self.intercept_budget=self.curriculum.intercept_reward_budget;self._prediction_cache={}
        self.drill_touched=False;self.drill_hit_paid=False;self.drill_bank=False;self.drill_initial_speed=float(np.linalg.norm(self.puck()[1]))
        self.return_hold=0.;self.return_controlled=False;self.return_struck=False
        mujoco.mj_forward(self.model,self.data)
        if self.mode=='movement':
            self.target=self.sample_target();self.data.mocap_pos[0]=[*self.target,.025]
            mujoco.mj_forward(self.model,self.data)
        if self.mode=='movement':
            if self.curriculum.movement_stage>=3:
                # A reachable stationary approach target provides a gradual bridge.
                original=self.curriculum.movement_stage;self.curriculum=__import__('dataclasses').replace(self.curriculum,movement_stage=2)
                self.target=self.sample_target();self.curriculum=__import__('dataclasses').replace(self.curriculum,movement_stage=original)
                puck=self.target+[0,RADIUS+self.settings.paddle_diameter_m/2+.025]
            else:puck=np.array([self.np_random.uniform(-.2,.2),self.np_random.uniform(-.5,-.2)])
            for i,axis in enumerate(('x','y')):
                self.data.joint('puck_'+axis).qpos[0]=puck[i]
                self.data.joint('puck_'+axis).qvel[0]=self.np_random.uniform(-.08,.08) if self.curriculum.movement_stage==4 else 0.
            if self.curriculum.movement_stage>=3:self.update_approach_target()
            mujoco.mj_forward(self.model,self.data)
        if self.mode=='game':
            for side in range(1 if self.solo else 2):
                pp,vv=self.puck(side);self.sequence[side].update(pp,vv,self.paddle(side)[0],False,0.,self.curriculum.control_speed_m_s,defense_only=self.solo and self.curriculum.game_drill==1)
        self.update_trajectories(0.)
        return self.observation(),{}

    def command_action(self,action,side=0):
        from command_guard import filter_command,brake_game_command
        step=self.settings.target_slew_rad_s*self.settings.control_dt
        wanted=self.commands[side]+np.clip(np.clip(action,-1,1)*self.settings.action_angle_rad-self.commands[side],-step,step)
        position,velocity=self.paddle(side)
        max_step=self.curriculum.paddle_speed_limit_m_s*self.settings.control_dt
        command,blocked=filter_command(self.commands[side],wanted,position,self.settings,self.curriculum.min_tip_angle_deg,max_step)
        if self.mode=='game':
            command,braked=brake_game_command(self.commands[side],command,position,velocity,self.settings,
                                             self.curriculum.min_tip_angle_deg,max_step,self.curriculum.paddle_accel_limit_m_s2)
            blocked |= braked
        self.commands[side]=command
        self.guard_blocks[side]=blocked

    def update_approach_target(self):
        p,v=self.puck();q=p-np.array([0.,RADIUS+self.settings.paddle_diameter_m/2+.025])
        if self.arm_target_valid(q) and abs(q[0])<WIDTH/2-self.settings.paddle_diameter_m/2 and -LENGTH/2+self.settings.paddle_diameter_m/2<q[1]<-self.settings.paddle_diameter_m/2:
            self.target=q;self.data.mocap_pos[0]=[*q,.025]
            self.approach_velocity=v.copy() if self.curriculum.movement_stage==4 else np.zeros(2)
        else:self.approach_velocity=np.zeros(2)

    def step(self,action):
        other=np.zeros(2)
        if self.mode=='game' and not self.solo and self.opponent is not None:other=self.opponent.predict(self.observation(1),deterministic=True)[0]
        return self.step_pair(action,other)

    def step_pair(self,action,other):
        if self.done:raise RuntimeError('reset before stepping')
        actions=np.asarray([action,other],float)
        if actions.shape!=(2,2) or not np.isfinite(actions).all():raise ValueError('Actions must be finite 2-vectors')
        sides=2 if self.mode=='game' and not self.solo else 1;dt=self.settings.control_dt
        self.begin_step()
        before=[self._q(s) for s in range(sides)];old_dist=np.linalg.norm(self.paddle(0)[0]-self.target)
        for side in range(sides):self.command_action(actions[side],side)
        hits=[False,False];travel=0.
        for _ in range(round(dt/self.model.opt.timestep)):
            for side in range(sides):
                for i,name in enumerate(('left','right')):
                    j=self.data.joint(self._prefix(side)+name+'_motor')
                    self.data.ctrl[side*2+i]=servo_torque(self.settings,self.commands[side,i],j.qpos[0],j.qvel[0])
            mujoco.mj_step(self.model,self.data)
            puck_id=self.model.geom('puck_shape').id
            rail_ids={self.model.geom(n).id for n in ('left','right')}
            self.wall_contact |= any((c.geom1==puck_id and c.geom2 in rail_ids) or (c.geom2==puck_id and c.geom1 in rail_ids) for c in self.data.contact[:self.data.ncon])
            # Sum actual travel at physics rate; back-and-forth motion cannot cancel.
            q=self._q(0);travel+=float(np.abs(q-before[0]).sum());before[0]=q
            for side in range(sides):
                ids={self.model.geom(self._prefix(side)+'paddle').id,self.model.geom('puck_shape').id}
                contact=any({c.geom1,c.geom2}==ids for c in self.data.contact[:self.data.ncon])
                hits[side]|=contact and not self.active[side];self.active[side]=contact
        return self.finish_step(old_dist,travel,hits)

    def finish_step(self,old_dist,travel,hits):
        """Shared reward/termination logic after CPU or experimental MJX integration."""
        sides=2 if self.mode=='game' and not self.solo else 1;dt=self.settings.control_dt
        self._advice_cache={};self._prediction_cache={}
        mujoco.mj_forward(self.model,self.data);self.steps+=1;self.travel+=travel
        pad,speed=self.paddle(0);angle=self.tip_angle(0)
        invalid=not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all() or any(w.number for w in self.data.warning)
        failures=[];failure_reasons=[];center_overshoot=[]
        for side in range(sides):
            pp,_=self.paddle(side);prefix=self._prefix(side);r=self.settings.paddle_diameter_m/2
            gap=np.linalg.norm(self.data.site(prefix+'left_tip').xpos-self.data.site(prefix+'right_tip').xpos)
            center_overshoot.append(max(0.,float(pp[1])+r))
            outside=bool(abs(pp[0])>WIDTH/2-r or not -LENGTH/2+r<=pp[1]<=LENGTH/2-r)
            failures.append(bool(gap>.002 or outside))
            failure_reasons.append('linkage_separation' if gap>.002 else 'table_exit' if outside else None)
        parts={'time':-self.curriculum.time_cost*dt,'joint_travel':-self.curriculum.joint_travel_cost*travel,
               'closing':-self.curriculum.closing_cost*dt*max(0,1-angle/self.curriculum.min_tip_angle_deg)**2}
        parts['command_guard']=-self.curriculum.command_guard_cost*dt*int(getattr(self,'guard_blocks',[False])[0])
        parts['center_crossing']=-self.curriculum.center_crossing_cost*dt*center_overshoot[0]
        terminated=bool(invalid or any(failures));winner=None;outcome='running';success=False
        if self.mode=='movement':
            # Progress compares against the fixed pre-step target, so puck
            # drift cannot earn progress. Settling uses the current endpoint.
            progress_dist=np.linalg.norm(pad-self.target)
            if self.curriculum.movement_stage>=3:self.update_approach_target()
            dist=np.linalg.norm(pad-self.target)
            parts['progress']=self.curriculum.progress_weight*(old_dist-progress_dist)
            # Penalize speed only near the destination, not useful fast travel.
            proximity=max(0.,1-float(dist)/.15)
            relative_speed=speed-self.approach_velocity
            excess=max(0.,float(np.linalg.norm(relative_speed))-self.curriculum.target_speed_limit_m_s)
            parts['braking']=-self.curriculum.braking_cost*dt*proximity*min(excess,5.)**2
            if dist<=self.curriculum.target_tolerance_m and np.linalg.norm(relative_speed)<=self.curriculum.target_speed_limit_m_s:
                parts['settling']=self.curriculum.settling_reward*dt
            self.hold=self.hold+dt if dist<=self.curriculum.target_tolerance_m and np.linalg.norm(relative_speed)<=self.curriculum.target_speed_limit_m_s else 0.
            success=self.hold>=self.curriculum.target_hold_seconds
            if success:
                parts['target']=self.curriculum.reach_reward
                # Speed earns extra credit only when arrival AND settling succeed.
                parts['efficient_arrival']=.5*self.curriculum.reach_reward*max(0.,1-float(self.data.time)/self.curriculum.movement_seconds)
                terminated=True;outcome='target_reached'
            duration=self.curriculum.movement_seconds
        else:
            p,v=self.puck();duration=max(self.curriculum.rally_seconds,2*LENGTH/max(self.drill_initial_speed,.1)) if self.solo and self.curriculum.game_drill==1 else self.curriculum.rally_seconds
            if abs(p[0])+RADIUS<=.127 and abs(p[1])>LENGTH/2+RADIUS:
                winner=0 if p[1]>0 else 1;terminated=True;outcome='goal'
                parts['goal']=self.curriculum.goal_reward*(1 if winner==0 else -1)
            elif abs(p[0])>WIDTH/2+RADIUS or abs(p[1])>LENGTH/2+RADIUS:
                terminated=True;outcome='escape';parts['escape']=-self.curriculum.failure_cost
            if hits[0] and v[1]>.05:
                paid=min(self.hit_budget[0],self.curriculum.contact_reward);parts['hit']=paid;self.hit_budget[0]-=paid
            for side,hit in enumerate(hits):
                side_p,side_v=self.puck(side)
                if side_p[1]>=0 or np.linalg.norm(side_v)>self.curriculum.control_speed_m_s:self.controlled_contacts[side]=False
                if hit:self.controlled_contacts[side]=True
            if hits[0] or (len(hits)>1 and hits[1]):
                self.last_hitter=0 if hits[0] and not hits[1] else 1 if hits[1] and not hits[0] else None
                self.bank_after_hit=False
            if self.last_hitter==0 and getattr(self,'wall_contact',False):self.bank_after_hit=True
            for side in range(1 if self.solo else 2):
                pp,vv=self.puck(side);previous=self.advice(side)
                self.sequence[side].update(pp,vv,self.paddle(side)[0],hits[side],dt,self.curriculum.control_speed_m_s,previous,self.paddle(side)[1],defense_only=self.solo and self.curriculum.game_drill==1)
            self._advice_cache={}
            advice=self.advice()
            # Bounded placement reward on a reachable future puck path, never an
            # infinite line or a stationary puck. Failure overrides credit below.
            _,_,intercept,arrival=self.prediction()
            if intercept is not None and v[1]<-.02:
                distance_to_line=float(np.linalg.norm(pad-intercept))
                credit=self.curriculum.intercept_reward*dt*max(0.,1-distance_to_line/.15)
                credit=min(self.intercept_budget,credit)
                parts['interception']=credit;self.intercept_budget-=credit
            distance=float(np.linalg.norm(pad-advice.target))
            if advice.defending:
                parts['defense']=-self.curriculum.defense_cost*dt*distance
            else:
                parts['pursuit']=-self.curriculum.pursuit_cost*dt*distance
                parts['behind']=-self.curriculum.behind_cost*dt*max(0.,pad[1]-p[1])
            old=getattr(self,'_old_advice',None)
            if old is not None:
                delta=self._old_target_distance-float(np.linalg.norm(pad-old.target))
                parts['tactical_progress']=self.curriculum.tactical_progress_weight*float(np.clip(delta,-.05,.05))
            # Waiting is correct when already covering the goal or set for contact.
            if distance>.08 and np.linalg.norm(speed)<.03:
                parts['idle']=-self.curriculum.idle_cost*dt
            if self.guided() and hits[0] and old is not None and old.valid:
                alignment=max(0.,float(v@old.direction/max(np.linalg.norm(v),1e-9)))
                paid=min(self.hit_budget[0],self.curriculum.shot_alignment_reward*alignment)
                parts['shot_alignment']=paid;self.hit_budget[0]-=paid
            if self.last_hitter==0:
                parts['scoring_progress']=self.curriculum.shot_progress_weight*float(np.clip(p[1]-getattr(self,'_old_puck',p)[1],-.1,.1))
            if outcome=='goal' and winner==0 and self.bank_after_hit:parts['bank_goal']=self.curriculum.bank_goal_bonus
        if getattr(self,'_trajectory_goal',None) is not None:
            desired,desired_velocity=self._trajectory_goal
            parts['trajectory_position']=-self.curriculum.trajectory_position_cost*dt*min(float(np.linalg.norm(pad-desired)),1.)
            parts['trajectory_velocity']=-self.curriculum.trajectory_velocity_cost*dt*min(float(np.linalg.norm(speed-desired_velocity)),5.)
        drill_success=False;shot_speed=None;shot_angle_error=None
        if self.solo:
            p,v=self.puck();drill=int(self.curriculum.game_drill)
            self.drill_touched |= bool(hits[0])
            if self.drill_touched and getattr(self,'wall_contact',False):self.drill_bank=True
            # Direction is frozen before contact, so the planner cannot move the reward target after a hit.
            old=getattr(self,'_old_advice',None)
            if hits[0] and not self.drill_hit_paid and old is not None and not old.defending:
                shot_speed=float(np.linalg.norm(v));cosine=float(np.clip(v@old.direction/max(shot_speed,1e-9),-1,1))
                shot_angle_error=math.degrees(math.acos(cosine))
                quality=max(0.,cosine)**4*min(shot_speed/max(self.curriculum.shot_speed_m_s,.1),2.)
                parts['shot_quality']=self.curriculum.shot_quality_reward*quality
                self.drill_hit_paid=True
                if drill==4:
                    outcome='hit_complete';terminated=True;drill_success=shot_angle_error<=15 and shot_speed>=self.curriculum.shot_speed_m_s*.5
            if drill==1 and self.drill_touched and p[1]>RADIUS and v[1]>0:
                parts['save']=self.curriculum.save_reward;outcome='defense_save';terminated=True;drill_success=True
            if drill==5:
                # A rebound is not puck control. Require a sustained slow puck on
                # our half, then a separate contact that sends it back fast enough.
                slow=self.drill_touched and p[1]<0 and np.linalg.norm(v)<=self.curriculum.target_speed_limit_m_s
                self.return_hold=self.return_hold+dt if slow else 0.
                was_controlled=self.return_controlled
                if self.return_hold>=.12 and not self.return_controlled:
                    self.return_controlled=True;parts['puck_control']=.5*self.curriculum.save_reward
                if was_controlled and hits[0] and v[1]>0 and np.linalg.norm(v)>=self.curriculum.shot_speed_m_s*.5:
                    self.return_struck=True
                if self.return_struck and p[1]>RADIUS and v[1]>0 and np.linalg.norm(v)>=self.curriculum.shot_speed_m_s*.5:
                    outcome='controlled_return';terminated=True;drill_success=True;parts['return']=self.curriculum.shot_quality_reward
            if outcome=='goal':
                drill_success=drill in (1,2,3) and winner==0 and self.drill_touched and (drill!=3 or self.drill_bank) and (drill!=2 or not self.drill_bank)
                if winner==0 and not drill_success:
                    parts['goal']=0.;parts.pop('bank_goal',None);outcome='wrong_shot_goal'
            # Solo reward never credits an absent opponent's failure.
        if invalid or any(failures):
            outcome='invalid_physics' if invalid else 'arm_failure';terminated=True;success=False
            winner=None if invalid or all(failures) or self.mode=='movement' else (1 if failures[0] else 0)
            parts.pop('interception',None)
            parts['failure']=-self.curriculum.failure_cost if invalid or failures[0] else self.curriculum.failure_cost
        truncated=bool(not terminated and not getattr(self,'unlimited_rally',False) and self.data.time>=duration)
        if truncated:outcome='timeout'
        stats=self.episode_analysis
        stats['guard_steps']=stats.get('guard_steps',0)+int(getattr(self,'guard_blocks',[False])[0])
        if getattr(self,'_trajectory_goal',None) is not None:
            q,v=self._trajectory_goal;stats['trajectory_steps']=stats.get('trajectory_steps',0)+1
            stats['trajectory_position_error_sum']=stats.get('trajectory_position_error_sum',0.)+float(np.linalg.norm(pad-q))
            stats['trajectory_velocity_error_sum']=stats.get('trajectory_velocity_error_sum',0.)+float(np.linalg.norm(speed-v))
        stats['steps']+=1;stats['contacts']+=int(bool(hits[0]))
        stage=self.sequence[0].stage if self.mode=='game' else 'movement'
        stats['stage_counts'][stage]=stats['stage_counts'].get(stage,0)+1
        if self.mode=='movement' and np.linalg.norm(pad-self.target)<.15:
            stats['near_target_steps']+=1;stats['near_target_fast_steps']+=int(np.linalg.norm(speed)>self.curriculum.target_speed_limit_m_s)
        if self.mode=='game':
            target=self.advice().target;distance=float(np.linalg.norm(pad-target));idle=distance>.08 and np.linalg.norm(speed)<.03
            stats['idle_steps']+=int(idle)
            if stage=='intercept':
                _,_,reachable,_=self.prediction()
                if reachable is not None:stats['intercept_steps']+=1;stats['covered_intercept_steps']+=int(np.linalg.norm(pad-reachable)<.15)
            if stage=='setup':stats['setup_steps']+=1;stats['setup_idle_steps']+=int(idle)
            if stage=='recover':stats['recovery_steps']+=1;stats['recovery_distance_sum']+=distance
            if hits[0] and getattr(self,'_old_advice',None) is not None and not self._old_advice.defending and np.linalg.norm(self._old_advice.direction)>.5:
                velocity=self.puck()[1];err=math.degrees(math.acos(float(np.clip(velocity@self._old_advice.direction/max(np.linalg.norm(velocity),1e-9),-1,1))))
                stats['angle_count']+=1;stats['angle_error_sum']+=err
        for key,value in parts.items():stats['reward_totals'][key]=stats['reward_totals'].get(key,0.)+float(value)
        self.done=terminated or truncated
        if self.done:stats['mode']=self.mode;stats['settings']=self.analysis_settings;stats['outcome']='invalid_physics' if invalid else next((x for x in failure_reasons if x),outcome)
        self.update_trajectories(dt)
        obs=np.nan_to_num(self.observation(),nan=0,posinf=0,neginf=0)
        reward=float(np.nan_to_num(sum(parts.values()),nan=-self.curriculum.failure_cost))
        return obs,reward,terminated,truncated,{'command_blocked':bool(getattr(self,'guard_blocks',[False])[0]),'sequence_stage':stage,'episode_analysis':deepcopy(stats) if self.done else None,'outcome':outcome,'failure_reasons':failure_reasons,'paddle_speed_m_s':float(np.linalg.norm(speed)),'winner':winner,'is_success':(drill_success and not invalid and not any(failures) if self.solo else winner==0 if self.mode=='game' else success),'drill':int(self.curriculum.game_drill) if self.solo else 0,'shot_speed_m_s':shot_speed,'shot_angle_error_deg':shot_angle_error,'tip_angle_deg':angle,'joint_travel_rad':self.travel,'target_distance_m':float(np.linalg.norm(pad-self.target)) if self.mode=='movement' else None,'reward_components':parts,'center_overshoot_m':center_overshoot,'tactical_state':('defend' if self.advice().defending else 'attack') if self.mode=='game' else 'movement','suggested_shot':(['left bank','straight','right bank'][self.advice().kind+1]) if self.mode=='game' else None}

    def guidance_snapshot(self):
        import json
        from dataclasses import asdict
        return json.dumps([{'stage':seq.stage,'advice':asdict(self.advice(i)),'trajectory':self.trajectory_state(i)} for i,seq in enumerate(self.sequence)] if self.mode=='game' else [{'stage':'movement','trajectory':self.trajectory_state()}],default=lambda x:x.tolist())

    def restore_guidance(self,payload):
        import json
        from tactics import Advice
        entries=json.loads(str(payload));self._sampled_trajectories=[e.get('trajectory',{'valid':False,'points':[]}) for e in entries]
        for i,entry in enumerate(entries):
            if 'advice' not in entry:continue
            self.sequence[i].enter(entry['stage'])
            a=entry['advice']
            for key in ('defend','target','contact','strike_velocity','direction'):a[key]=np.asarray(a[key])
            a['path']=[np.asarray(x) for x in a['path']]
            self._advice_cache[i]=Advice(**a)

    def trajectory_label(self):
        t=self.trajectory_state()
        if not t['valid']:return 'Trajectory: '+t.get('reason','disabled')
        return 'Paddle target %.2f m/s | ETA %.2f s%s' % (np.linalg.norm(t['velocity']),t['arrival_seconds'],' | interception deadline infeasible' if t.get('deadline_missed') else '')

    def render(self):
        if self.render_mode!='human':return
        if self.viewer is None:
            import mujoco.viewer as mv
            self.viewer=mv.launch_passive(self.model,self.data)
            self.viewer.cam.lookat[:]=[0,0,0];self.viewer.cam.distance=3.;self.viewer.cam.azimuth=90;self.viewer.cam.elevation=-70
        self.draw_advice(self.viewer.user_scn)
        self.viewer.set_texts((None,None,'Stage: '+(self.sequence[0].stage.upper() if self.mode=='game' else 'MOVE / BRAKE / SETTLE'),self.trajectory_label()))
        self.viewer.sync()

    def draw_advice(self,scene,clear=True):
        advice=self.advice() if self.mode=='game' else None
        if clear:scene.ngeom=0
        def line(a,b,color):
            if scene.ngeom>=scene.maxgeom or np.linalg.norm(b-a)<1e-9:return
            g=scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(color,np.float32))
            mujoco.mjv_connector(g,mujoco.mjtGeom.mjGEOM_CAPSULE,.004,np.r_[a,.03],np.r_[b,.03]);scene.ngeom+=1
        if advice is not None:
            points,_,intercept,_=self.prediction()
            for a,b in zip(points,points[1:]):line(a,b,[.1,1,.3,1])
            if intercept is not None:
                line(intercept+[-.025,0],intercept+[.025,0],[.1,1,.3,1])
                line(intercept+[0,-.025],intercept+[0,.025],[.1,1,.3,1])
            for a,b in zip(advice.path,advice.path[1:]):line(a,b,[1,.65,0,1])
        trajectory=self.trajectory_state()
        waypoints=np.asarray(trajectory.get('points',[]))
        for a,b in zip(waypoints,waypoints[1:]):line(a,b,[.35,.65,1,1])
        for q in waypoints:line(q+[-.004,0],q+[.004,0],[.8,.9,1,1])
        if trajectory['valid']:
            q=np.asarray(trajectory['position']);v=np.asarray(trajectory['velocity']);line(q,q+.1*v,[1,.2,.6,1])
        t=advice.target if advice is not None else self.target;d=.02
        line(t+[-d,-d],t+[d,d],[1,0,1,1]);line(t+[-d,d],t+[d,-d],[1,0,1,1])
        if advice is not None:line(advice.contact,advice.contact+.12*advice.direction,[0,1,1,1])
    def close(self):
        if self.viewer is not None:self.viewer.close();self.viewer=None
