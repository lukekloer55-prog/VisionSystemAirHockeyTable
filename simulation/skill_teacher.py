"""Simulation-only geometric demonstrator. Its episodes must pass outcome checks.

This controller is never installed as the learned policy or used in evaluation.
"""
import heapq
import numpy as np
from plotclock_demo import motor_targets,BASE_Y
from table_demo import RADIUS,WIDTH,LENGTH
from paddle_trajectory import PaddleTrajectory

class SkillTeacher:
    def __init__(self,env):
        self.env=env;self.route=None;self.phase='setup';self.lock=None;self.cushion=None;self.touch_age=None;self.shot_time=None

    def reachable(self,q):
        e=self.env;r=e.settings.paddle_diameter_m/2
        if not (abs(q[0])<WIDTH/2-r and -LENGTH/2+r<q[1]<-r):return False
        try:a=motor_targets(q-[0,BASE_Y])
        except ValueError:return False
        return bool(e.arm_target_valid(q) and np.max(np.abs(a))<=e.settings.action_angle_rad)

    def waypoint(self,start,end,puck,radius):
        """Shortest collision-free polygon route around the puck, inside arm reach."""
        def clear(a,b):
            d=b-a;t=np.clip((puck-a)@d/max(d@d,1e-12),0,1)
            start_distance=np.linalg.norm(a-puck)
            # After a controlled contact, start inside the clearance margin.
            # Permit an outward retreat, never a route further into the puck.
            allowed=min(radius,start_distance) if (a-puck)@d>=0 else radius
            return np.linalg.norm(a+t*d-puck)>=allowed-.001 and all(self.reachable(a+f*d) for f in (.25,.5,.75,1.))
        if clear(start,end):return end
        nodes=[start,end]+[puck+radius*1.10*np.array([np.cos(a),np.sin(a)]) for a in np.linspace(0,2*np.pi,24,endpoint=False)]
        queue=[(0.,0,[])];seen=set()
        while queue:
            cost,i,path=heapq.heappop(queue)
            if i in seen:continue
            seen.add(i)
            if i==1:return nodes[path[0]]
            for j in range(1,len(nodes)):
                if j not in seen and clear(nodes[i],nodes[j]):heapq.heappush(queue,(cost+float(np.linalg.norm(nodes[i]-nodes[j])),j,path+[j]))
        return start

    def action(self):
        e=self.env;dt=e.settings.control_dt
        if e.mode=='movement':
            tr=e.trajectories[0]
            target=tr.next_reference(dt)[0] if tr.valid else e.paddle(0)[0] if e.curriculum.movement_stage>=3 else e.target
        else:
            p,v=e.puck();pad,padv=e.paddle(0);c=e.curriculum
            if e.drill_touched and v[1]>.15 and self.phase=='strike' and self.shot_time is None:self.shot_time=float(e.data.time)
            outgoing=self.shot_time is not None and float(e.data.time)-self.shot_time>=.12 and v[1]>0
            if c.game_drill==5 and not e.return_controlled:
                radius=RADIUS+e.settings.paddle_diameter_m/2
                if self.cushion is None and v[1]<0 and np.linalg.norm(p-pad)<radius+.10:
                    self.cushion=(pad.copy(),v.copy(),0.)
                if self.cushion is not None:
                    start,incoming,age=self.cushion;age+=dt
                    self.cushion=(start,incoming,age)
                    if e.drill_touched and self.touch_age is None:self.touch_age=age
                    travel_time=age+.025
                    if self.touch_age is not None:
                        elapsed=max(0.,age-self.touch_age)
                        travel_time=self.touch_age+.025+.15*(1-np.exp(-elapsed/.15))
                    target=start+incoming*.23*travel_time
                else:
                    tr=e.trajectories[0];target=tr.next_reference(dt)[0] if tr.valid else e.advice().target
                self.route=None;self.phase='setup'
            elif (p[1]>=0 and v[1]>0) or outgoing:
                # A completed shot needs time to reach the goal. Keep the paddle
                # on the table rather than chasing a puck beyond its workspace.
                target=pad if self.lock is None else self.lock
                if self.phase!='waiting':self.lock=pad.copy();target=self.lock
                self.phase='waiting';self.route=None
            elif c.game_drill==1 or p[1]>=0 or (v[1]<-.15 and np.linalg.norm(v)>c.control_speed_m_s):
                tr=e.trajectories[0];target=tr.next_reference(dt)[0] if tr.valid else e.advice().target
                self.route=None;self.phase='setup';self.shot_time=None
            else:
                from tactics import plan
                advice=plan(p,v,pad,np.array([-100.,-100.]),np.zeros(2),e.settings.paddle_diameter_m/2,
                            c.shot_speed_m_s,c.approach_speed_m_s,c.planning_horizon_s,
                            shot_kinds=[0] if c.game_drill==2 else [-1,1] if c.game_drill==3 else None,defending=False)
                direction=advice.direction
                if c.game_drill==2:
                    # Empirical teacher aim compensation; only successful
                    # simulated shots are kept, never assumed correct labels.
                    direction=np.array([-1.7*p[0],LENGTH/2+RADIUS-p[1]])
                    direction/=np.linalg.norm(direction)
                if c.game_drill==3:
                    # Compensate the demonstrator's aim for lossy simulated rail
                    # contact. Outcomes are still verified; this is not a change
                    # to simulator restitution or the policy's observations.
                    side=advice.kind or (1 if p[0]>=0 else -1);half=WIDTH/2-RADIUS
                    direction=np.array([side*half-p[0]+side*half/.30,LENGTH/2+RADIUS-p[1]])
                    direction/=np.linalg.norm(direction)
                if c.game_drill==4:
                    angle=np.radians(c.attack_angle_deg);direction=np.array([np.sin(angle),np.cos(angle)])
                if np.linalg.norm(direction)<.5:direction=np.array([0.,1.])
                normal=c.shot_speed_m_s*direction-v
                normal/=max(np.linalg.norm(normal),1e-9)
                radius=RADIUS+e.settings.paddle_diameter_m/2
                contact=advice.contact if advice.valid else p
                if np.linalg.norm(v)>.005:
                    # Track a moving setup point continuously near the puck;
                    # waiting for the old 5 cm replanning threshold lets the puck
                    # drift into a stationary paddle before the strike starts.
                    contact=p+v*.15
                behind=contact-(radius+.06)*normal
                if self.phase=='waiting':self.phase='setup'
                if self.phase=='setup':
                    destination=self.waypoint(pad,behind,p,radius+.025)
                    if np.linalg.norm(pad-behind)<.015 and np.linalg.norm(padv-v)<.15:
                        self.phase='strike';self.lock=p+.10*normal;self.route=None
                if self.phase=='strike':destination=self.lock
                if self.route is None:self.route=PaddleTrajectory()
                # These are discrete obstacle-avoidance waypoints, not the
                # environment's moving task endpoint. Complete each segment;
                # shared training guidance still tracks its endpoint each step.
                self.route.update(dt,pad,padv,destination,direction*c.paddle_speed_limit_m_s if self.phase=='strike' else np.zeros(2),
                                  self.phase,c.paddle_speed_limit_m_s,c.paddle_accel_limit_m_s2,self.reachable,continuous=False)
                from puck_avoidance import curve_clear,segment_clear,CLEARANCE_M
                avoid_center=p+.05*v;avoid_radius=radius+CLEARANCE_M+.05*np.linalg.norm(v)
                if self.phase=='setup' and self.route.valid and not curve_clear(self.route,avoid_center,avoid_radius):
                    self.route.plan(pad,np.zeros(2),destination,np.zeros(2),self.phase,c.paddle_speed_limit_m_s,c.paddle_accel_limit_m_s2,self.reachable)
                    if not curve_clear(self.route,avoid_center,avoid_radius):self.route.valid=False
                if self.route.valid:
                    if getattr(self,'limited_generation',None)!=(id(self.route),self.route.generation):
                        self.route.limit_joint_slew([motor_targets(q-[0,BASE_Y]) for q in self.route.points],e.settings.target_slew_rad_s)
                        self.limited_generation=(id(self.route),self.route.generation)
                    target=self.route.next_reference(dt)[0]
                else:target=pad
                if self.phase=='setup' and np.linalg.norm(v)>.005 and np.linalg.norm(pad-behind)<.08 and self.reachable(behind) and segment_clear(pad,behind+v*.06,avoid_center,avoid_radius):
                    target=behind+v*.06
                if self.phase=='strike' and self.route.age>self.route.duration+.3:
                    self.phase='setup';self.route=None
        try:angles=motor_targets(target-[0,BASE_Y])
        except ValueError:return None
        if not np.isfinite(angles).all() or np.max(np.abs(angles))>e.settings.action_angle_rad:return None
        return angles/e.settings.action_angle_rad
