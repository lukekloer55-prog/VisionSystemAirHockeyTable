"""Kinematic screening of motor command paths; not a physical safety controller."""
import math
from functools import lru_cache
import numpy as np
from plotclock_demo import P,BASE_Y,chain,motor_targets
from table_demo import WIDTH,LENGTH

def tip_for_commands(commands,reference,min_angle):
 elbows=[];radii=[]
 for i,side in enumerate(('left','right')):
  upper,lower,home,_=chain(side);elbows.append(P[side+'_base']+upper*np.array([math.cos(home+commands[i]),math.sin(home+commands[i])])+[0,BASE_Y]);radii.append(lower)
 a,b=elbows;delta=b-a;d=float(np.linalg.norm(delta));r,s=radii
 if not abs(r-s)+1e-5<d<r+s-1e-5:return None
 x=(r*r-s*s+d*d)/(2*d);h2=r*r-x*x
 if h2<=1e-10:return None
 axis=delta/d;normal=np.array([-axis[1],axis[0]]);center=a+x*axis
 candidates=[center+math.sqrt(h2)*normal,center-math.sqrt(h2)*normal]
 tip=min(candidates,key=lambda q:np.linalg.norm(q-reference))
 angle=math.degrees(math.acos(float(np.clip((a-tip)@(b-tip)/(r*s),-1,1))))
 if not min_angle<=angle<=175:return None
 return tip

def filter_command(previous,desired,reference,settings,min_angle,max_tip_step=None):
 radius=settings.paddle_diameter_m/2
 initial=tip_for_commands(previous,reference,min_angle)
 def path(end,check_speed=True):
  ref=np.asarray(reference)
  for f in np.linspace(0,1,5):
   cmd=previous+f*(end-previous)
   if np.max(np.abs(cmd))>settings.action_angle_rad+1e-8:return False
   q=tip_for_commands(cmd,ref,min_angle)
   if q is None or abs(q[0])>WIDTH/2-radius or not -LENGTH/2+radius<=q[1]<=LENGTH/2-radius:return False
   if check_speed and max_tip_step is not None and initial is not None and np.linalg.norm(q-initial)>max_tip_step+1e-9:return False
   if np.linalg.norm(q-ref)>.15:return False
   ref=q
  return True
 unsafe=not path(desired,False) if max_tip_step is not None else None
 for fraction in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625):
  candidate=previous+fraction*(desired-previous)
  if path(candidate):return candidate,(fraction<1 if unsafe is None else unsafe)
 return previous.copy(),True


@lru_cache(maxsize=512)
def _defense_depth(column):
    """Depth at which the assembled five-bar approaches its straight pose.

    Solve once per 1 cm column on the CAD branch. Signed height keeps the
    second circle intersection beyond the singularity out of the workspace.
    Use the same 8 degree reserve as the defensive trajectory planner.
    """
    x=column*.01
    near,far=.45,LENGTH/2
    for _ in range(13):
        depth=(near+far)/2
        tip=np.array([x,-depth-BASE_Y])
        try:
            motors=motor_targets(tip)
        except ValueError:
            far=depth
            continue
        arms=[]
        for side,q in zip(('left','right'),motors):
            length,_,home,_=chain(side)
            arms.append(P[side+'_base']+length*np.array([math.cos(home+q),math.sin(home+q)])-tip)
        a,b=arms
        angle=math.atan2(a[0]*b[1]-a[1]*b[0],a@b)
        if 0<angle<math.radians(167):
            near=depth
        else:
            far=depth
    return near


def _depth_at(x):
    u=x*100
    col=math.floor(u)
    return _defense_depth(col)*(col+1-u)+_defense_depth(col+1)*(u-col)


def brake_game_command(previous,command,position,velocity,settings,min_angle,max_step,accel):
    """Reserve room to brake in simulation. Never project the actual paddle.

    The position servo lags its target. A valid endpoint alone cannot prevent
    an outward-moving paddle from crossing a rail. Anticipate the measured
    travel during the response delay and the subsequent braking distance.
    Only modify components that ask for more outward travel. Corrections go
    through the original angle, slew, workspace and tip-speed checks again.
    """
    radius=settings.paddle_diameter_m/2
    wall=WIDTH/2-radius
    end=LENGTH/2-radius
    x,y=position
    vx,vy=velocity
    delay=.12+settings.control_dt
    decel=min(2.,accel)
    def reserve(speed):
        return .006+speed*delay+speed*speed/(2*decel)
    sx=1 if x>=0 else -1
    sy=1 if y>=0 else -1
    dx=reserve(max(0.,sx*vx))
    dy=reserve(max(0.,sy*vy))
    if abs(x)+.15+dx<wall and abs(y)+.15+dy<min(end,.74):
        return command,False
    goal=tip_for_commands(command,position,min_angle)
    if goal is None:return command,False
    limited=goal.copy()
    limited[0]=sx*min(sx*goal[0],max(abs(x)-.08,wall-dx))
    if y<0 and -goal[1]+dy>.74:
        # Lateral motion toward the centre can bring the straight pose closer.
        predicted=x+vx*delay
        closest=0. if x*predicted<0 else min((x,predicted,limited[0]),key=abs)
        end=min(end,_depth_at(closest))
    limited[1]=sy*min(sy*goal[1],max(abs(y)-.08,end-dy))
    if np.max(np.abs(limited-goal))<1e-8:return command,False
    try:
        target=motor_targets(limited-[0,BASE_Y])
    except ValueError:
        return previous.copy(),True
    delta=target-previous
    slew=settings.control_dt*settings.target_slew_rad_s
    target=previous+delta*min(1.,slew/max(float(np.max(np.abs(delta))),1e-12))
    filtered,_=filter_command(previous,target,position,settings,min_angle,max_step)
    return filtered,True
