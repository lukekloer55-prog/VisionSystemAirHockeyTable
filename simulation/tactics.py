"""Geometric game advice in the player's frame (own goal at negative Y).

Ideal frictionless side-wall reflection, constant incoming velocity and a short
constant-velocity opponent forecast. Advice is not a guaranteed physical shot.
"""
from dataclasses import dataclass
import numpy as np
from table_demo import WIDTH, LENGTH, RADIUS

def reflected_x(x):
    half=WIDTH/2-RADIUS
    return half-abs((x+half)%(4*half)-2*half)

def advance(p,v,t):
    q=np.asarray(p)+np.asarray(v)*t
    half=WIDTH/2-RADIUS
    cell=int(np.floor((q[0]+half)/(2*half)))
    q[0]=reflected_x(q[0])
    velocity=np.array(v,copy=True)
    if cell%2:velocity[0]*=-1
    return q,velocity

def segment_clearance(a,b,other,velocity,start_time,shot_speed,paddle_radius):
    d=b-a;length=np.linalg.norm(d)
    # Project moving opponent once, then refine its crossing time. Limit forecasts
    # because future opponent actions are unknown.
    fraction=float(np.clip((other-a)@d/max(length*length,1e-12),0,1))
    predicted=other+velocity*min(.35,start_time+fraction*length/shot_speed)
    fraction=float(np.clip((predicted-a)@d/max(length*length,1e-12),0,1))
    return float(np.linalg.norm(predicted-(a+fraction*d))-paddle_radius-RADIUS)

@dataclass
class Advice:
    defend: np.ndarray
    target: np.ndarray
    contact: np.ndarray
    strike_velocity: np.ndarray
    direction: np.ndarray
    path: list
    time: float=0.
    clearance: float=0.
    kind: int=0  # 0 direct, -1 left bank, +1 right bank
    valid: bool=False
    defending: bool=True

    def features(self):
        return np.asarray([*self.defend,*self.target,*self.strike_velocity,
                           *self.contact,self.time,self.clearance,self.kind,float(self.valid)],np.float32)

def plan(p,v,pad,other,other_v,paddle_radius,shot_speed=1.5,approach_speed=1.,horizon=.6,shot_kinds=None,defending=None):
    p,v,pad,other,other_v=map(lambda a:np.asarray(a,float),(p,v,pad,other,other_v))
    defend_y=-LENGTH/2+paddle_radius+.08
    t=(defend_y-p[1])/v[1] if v[1]<-.02 else 0.
    x=advance(p,v,min(max(t,0),2.))[0][0] if t>0 else p[0]*max(0,-defend_y)/max(p[1]-defend_y,.01)
    defend=np.array([np.clip(x,-.127,.127),defend_y])
    base=Advice(defend,defend.copy(),p.copy(),np.zeros(2),np.zeros(2),[])
    # Stay home while the puck is across the centre line; cover its return.
    if p[1]>=0 or defending is True:return base
    base.defending=False
    base.target=np.clip(p,[-WIDTH/2+paddle_radius,-LENGTH/2+paddle_radius],[WIDTH/2-paddle_radius,-paddle_radius])
    # Evaluate all time / goal / bank candidates together: keeps advice overhead
    # manageable when hundreds of MJX worlds request it on the CPU.
    delays,gxs,kinds=np.meshgrid(np.linspace(0,horizon,5),
        [-.127+RADIUS+.008,0.,.127-RADIUS-.008],([0,-1,1] if shot_kinds is None else shot_kinds),indexing='ij')
    delay=delays.ravel();gx=gxs.ravel();kind=kinds.ravel();half=WIDTH/2-RADIUS
    contacts=p[None,:]+delay[:,None]*v
    cells=np.floor((contacts[:,0]+half)/(2*half)).astype(int)
    contacts[:,0]=reflected_x(contacts[:,0])
    incoming=np.tile(v,(len(delay),1));incoming[:,0]*=np.where(cells%2,-1,1)
    goals=np.c_[gx,np.full(len(gx),LENGTH/2+RADIUS)]
    aimed=goals.copy();aimed[:,0]=np.where(kind!=0,2*kind*half-gx,gx)
    direction=aimed-contacts;direction/=np.maximum(np.linalg.norm(direction,axis=1)[:,None],1e-12)
    bounce_distance=(kind*half-contacts[:,0])/np.where(abs(direction[:,0])>1e-12,direction[:,0],1e-12)
    bounces=contacts+bounce_distance[:,None]*direction
    delta=shot_speed*direction-incoming;normal=delta/np.maximum(np.linalg.norm(delta,axis=1)[:,None],1e-12)
    centers=contacts-(RADIUS+paddle_radius)*normal
    normal_speed=np.sum(incoming*normal,axis=1)+np.linalg.norm(delta,axis=1)/2
    travel=np.linalg.norm(centers-pad,axis=1)
    feasible=travel<=approach_speed*delay+.04
    valid=(contacts[:,1]>-LENGTH/2+RADIUS)&(contacts[:,1]<0)&(abs(centers[:,0])<=WIDTH/2-paddle_radius)&(centers[:,1]>-LENGTH/2+paddle_radius)&(centers[:,1]<-paddle_radius)
    valid &= (kind==0)|((bounce_distance>0)&(bounces[:,1]>contacts[:,1])&(bounces[:,1]<LENGTH/2-RADIUS))
    mid=np.where((kind!=0)[:,None],bounces,goals)
    final_start=np.where((kind!=0)[:,None],bounces,contacts)
    final_delta=goals-final_start
    # Clearance through the entire goal mouth, including the puck radius.
    front_x=final_start[:,0]+(LENGTH/2-RADIUS-final_start[:,1])*final_delta[:,0]/np.maximum(final_delta[:,1],1e-12)
    valid &= abs(front_x)+RADIUS < .127
    def clear(a,b,start):
        d=b-a;length=np.linalg.norm(d,axis=1);length2=np.maximum(length**2,1e-12)
        fraction=np.clip(np.sum((other-a)*d,axis=1)/length2,0,1)
        pred=other+other_v*np.minimum(.35,start+fraction*length/shot_speed)[:,None]
        fraction=np.clip(np.sum((pred-a)*d,axis=1)/length2,0,1)
        return np.linalg.norm(pred-(a+fraction[:,None]*d),axis=1)-paddle_radius-RADIUS
    clearance=clear(contacts,mid,delay)
    clearance=np.minimum(clearance,np.where(kind!=0,clear(mid,goals,delay+np.linalg.norm(mid-contacts,axis=1)/shot_speed),np.inf))
    scores=2*feasible+2*(clearance>.01)+np.minimum(clearance,.3)-.25*travel-.1*delay-.02*abs(kind)
    scores=np.where(valid,scores,-np.inf)
    if not valid.any():return base
    i=int(np.argmax(scores));path=[contacts[i].copy()]
    if kind[i]:path.append(bounces[i].copy())
    path.append(goals[i].copy())
    return Advice(defend,centers[i],contacts[i],normal[i]*normal_speed[i],direction[i],path,
                  float(delay[i]),float(clearance[i]),int(kind[i]),bool(feasible[i] and clearance[i]>.01),False)


def puck_path(position,velocity,horizon=1.5):
    """Piecewise constant-velocity forecast; reflect rails, stop at the goal mouth.
    Returns points and arrival times. No future paddle contacts are assumed.
    """
    p=np.asarray(position,float).copy();v=np.asarray(velocity,float).copy()
    points=[p.copy()];times=[0.];elapsed=0.
    hx=WIDTH/2-RADIUS;hy=LENGTH/2-RADIUS
    if not np.isfinite(p).all() or not np.isfinite(v).all() or abs(p[0])>hx or abs(p[1])>LENGTH/2+RADIUS:return np.array(points),np.array(times)
    if np.linalg.norm(v)<.02:return np.array(points),np.array(times)
    for _ in range(32):
        tx=((hx if v[0]>0 else -hx)-p[0])/v[0] if abs(v[0])>1e-9 else np.inf
        ty=((hy if v[1]>0 else -hy)-p[1])/v[1] if abs(v[1])>1e-9 else np.inf
        dt=min(max(0.,tx),max(0.,ty),horizon-elapsed)
        if dt<0:break
        p=p+v*dt;elapsed+=dt;points.append(p.copy());times.append(elapsed)
        if elapsed>=horizon-1e-9:break
        hitx=abs(dt-tx)<1e-8;hity=abs(dt-ty)<1e-8
        if hity and abs(p[0])+RADIUS<=.127:break
        if hitx:v[0]*=-1
        if hity:v[1]*=-1
        if not (hitx or hity):break
    return np.array(points),np.array(times)


def interception(points,times,paddle,paddle_radius,approach_speed,reachable,approach_acceleration=None):
    """Refined earliest reachable contact; avoid jumps between nine coarse bins."""
    for a,b,ta,tb in zip(points,points[1:],times,times[1:]):
        fractions=np.linspace(0,1,81);tt=ta+(tb-ta)*fractions;qq=a+fractions[:,None]*(b-a)
        # Leave room to brake and absorb contact; an interception a few mm
        # from a rail is not a robust defensive target despite point reachability.
        inset=paddle_radius+.04
        eligible=(tt>=.04)&(qq[:,1]>-LENGTH/2+inset)&(qq[:,1]<-paddle_radius)&(abs(qq[:,0])<WIDTH/2-inset)
        distances=np.maximum(0.,np.linalg.norm(qq-paddle,axis=1)-paddle_radius)
        def travel_time(distance):
            if approach_acceleration is None:return distance/approach_speed
            # Match the rest-to-rest guidance timing instead of assuming the
            # paddle starts at full speed. A slower curriculum cannot borrow
            # the old 1 m/s reach estimate to select impossible early contacts.
            return np.maximum(2*distance/approach_speed,np.sqrt(6*distance/approach_acceleration))
        eligible &= travel_time(distances)<=tt
        def valid(f):
            t=ta+(tb-ta)*f;q=a+f*(b-a)
            return t>=.04 and -LENGTH/2+inset<q[1]<-paddle_radius and abs(q[0])<WIDTH/2-inset and travel_time(max(0.,np.linalg.norm(q-paddle)-paddle_radius))<=t and reachable(q)
        for i in np.flatnonzero(eligible):
            if not reachable(qq[i]):continue
            lo=fractions[max(0,i-1)];hi=fractions[i]
            for _ in range(8):
                mid=(lo+hi)/2
                if valid(mid):hi=mid
                else:lo=mid
            return a+hi*(b-a),float(ta+(tb-ta)*hi)
    return None,None
