"""Kinematic screening of motor command paths; not a physical safety controller."""
import math
import numpy as np
from plotclock_demo import P,BASE_Y,chain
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
