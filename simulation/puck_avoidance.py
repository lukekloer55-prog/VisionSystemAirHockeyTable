"""Paddle-centre clearance for non-contact approach paths. Simulation guidance."""
import heapq
import numpy as np

CLEARANCE_M=.01

def segment_clear(a,b,center,radius):
    a,b,center=map(lambda q:np.asarray(q,float),(a,b,center))
    d=b-a;t=float(np.clip((center-a)@d/max(d@d,1e-15),0,1))
    distance=float(np.linalg.norm(a-center))
    # A paddle already touching may retreat out of the margin, never cut deeper.
    allowed=min(radius,distance) if (a-center)@d>=0 else radius
    return np.linalg.norm(a+t*d-center)>=allowed-1e-8

def curve_clear(trajectory,center,radius):
    """Check the cubic continuously via all stationary distance roots."""
    p=trajectory.control
    coefficients=np.array([p[0]-center,3*(p[1]-p[0]),3*(p[2]-2*p[1]+p[0]),p[3]-3*p[2]+3*p[1]-p[0]])
    squared=np.polynomial.polynomial.polyadd(*(np.polynomial.polynomial.polymul(coefficients[:,axis],coefficients[:,axis]) for axis in (0,1)))
    derivative=np.polynomial.polynomial.polyder(squared)
    lo=min(1.,trajectory.age/max(trajectory.duration,1e-9))
    if getattr(trajectory,'smooth_clock',False):lo=lo*lo*(3-2*lo)
    roots=np.polynomial.polynomial.polyroots(derivative)
    samples=[lo,1.]+[float(r.real) for r in roots if abs(r.imag)<1e-7 and lo<r.real<1]
    minimum=min(float(np.polynomial.polynomial.polyval(u,squared)) for u in samples)
    start=float(np.polynomial.polynomial.polyval(lo,squared))
    if start<radius**2:
        extrema=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(derivative))
        points=[lo,1.]+[float(r.real) for r in extrema if abs(r.imag)<1e-7 and lo<r.real<1]
        return min(np.polynomial.polynomial.polyval(u,derivative) for u in points)>=-1e-9
    return minimum>=radius**2-1e-9

def update_curve(t,dt,start,velocity,end,end_velocity,stage,vmax,amax,reachable,center,radius):
    """One complete cubic to the final goal, with a persistent motion clock.

    Recheck every control frame. Endpoint changes deform the remaining curve;
    they do not restart at each polygon vertex or wait for a distance threshold.
    """
    from types import SimpleNamespace
    start,velocity,end,end_velocity,center=map(lambda q:np.asarray(q,float),(start,velocity,end,end_velocity,center))
    def samples(control,lo=0.):
        u=np.linspace(lo,1.,49)[:,None]
        return (1-u)**3*control[0]+3*(1-u)**2*u*control[1]+3*(1-u)*u*u*control[2]+u**3*control[3]
    def feasible(control,lo=0.):
        probe=SimpleNamespace(control=control,age=lo,duration=1.)
        return curve_clear(probe,center,radius) and all(reachable(q) for q in samples(control,lo))
    def bounds():
        d1=max(np.linalg.norm(3*np.diff(t.control,axis=0),axis=1))
        d2=max(np.linalg.norm(6*np.diff(t.control,n=2,axis=0),axis=1))
        speed=max(.05,vmax-float(np.linalg.norm(end_velocity)))
        acceleration=2.25*d2+6*d1;feedforward=2.25*float(np.linalg.norm(end_velocity))
        accel_time=(feedforward+np.sqrt(feedforward**2+4*amax*acceleration))/(2*amax)
        return max(.12,1.5*d1/speed,accel_time)
    # Distinguish an impossible endpoint from an incomplete curve search.
    invalid_reason=None
    if not reachable(end):invalid_reason='target outside arm/table workspace'
    elif not reachable(start):invalid_reason='paddle outside planning workspace'
    elif np.linalg.norm(end-center)<radius-1e-8:invalid_reason='target inside puck-clearance area'
    if invalid_reason:
        t.valid=False;t.points=[];t.stage=stage;t.end=end.copy();t.reason=invalid_reason;return
    t.age+=dt
    if t.valid and t.stage==stage and getattr(t,'smooth_clock',False):
        old=t.control.copy();delta=end-t.end
        t.control[2:]+=delta
        u=min(1.,t.age/max(t.duration,1e-9));lo=u*u*(3-2*u)
        # Check the remaining curve and the actual paddle's connection to it.
        q=t.at(t.age+dt)[0]
        if feasible(t.control,lo) and segment_clear(start,q,center,radius) and np.linalg.norm(start-q)<.08:
            minimum=bounds();factor=max(1.,minimum/t.duration)
            t.duration*=factor;t.age*=factor;t.end=end.copy()
            t.tracking_velocity=end_velocity.copy();t.tracking_deform=True
            t.points=list(samples(t.control));t.reason='continuous puck-clear curve'
            return
        t.control=old
    chord=end-start;length=np.linalg.norm(chord)
    normal=np.array([-chord[1],chord[0]])/max(length,1e-9)
    preferred=getattr(t,'detour_side',1)
    chosen=None
    # Smooth full-route arches, including asymmetric bends near either end.
    # Prefer the previous side to avoid left/right flicker as the puck moves.
    for side in (preferred,-preferred):
        for height in (0.,radius*.8,radius*1.2,radius*1.8,radius*2.6,radius*3.8,radius*5.5):
            for skew in (1.,.5,2.):
                control=np.array([start,start+chord/3+normal*side*height*skew,
                                  start+2*chord/3+normal*side*height/skew,end])
                if feasible(control):chosen=control;break
            if chosen is not None:break
        if chosen is not None:break
    if chosen is None:
        # Near a rail or a guarded arm configuration, normal-offset arches
        # may miss a narrow valid corridor. Use the complete polygon route
        # only to seed cubic tangents; never execute its individual legs.
        router=PuckRouter();router.waypoint(start,end,center,radius,reachable)
        if len(router.path)>1:
            first=router.path[0]-start;last=router.path[-2]-end
            for a in (.5,1.,1.5,2.,3.,4.):
                for b in (.5,1.,1.5,2.,3.,4.):
                    control=np.array([start,start+a*first,end+b*last,end])
                    if feasible(control):chosen=control;break
                if chosen is not None:break
    t.stage=stage;t.end=end.copy();t.age=0.;t.points=[];t.valid=chosen is not None
    t.generation=getattr(t,'generation',0)+1;t.smooth_clock=True
    t.tracking_velocity=end_velocity.copy();t.tracking_deform=True;t.deadline_missed=False
    if chosen is None:t.reason='no complete puck-clear curve';return
    t.control=chosen;t.detour_side=side;t.duration=bounds()
    t.points=list(samples(chosen));t.reason='continuous puck-clear curve'

class PuckRouter:
    def __init__(self):self.path=[];self.center=None;self.goal=None
    def waypoint(self,start,end,center,radius,reachable):
        start,end,center=map(lambda q:np.asarray(q,float),(start,end,center))
        def clear(a,b):
            return segment_clear(a,b,center,radius) and all(reachable(a+f*(b-a)) for f in (.25,.5,.75,1.))
        if clear(start,end):self.path=[];return end.copy()
        if self.center is not None and np.linalg.norm(center-self.center)<.005 and np.linalg.norm(end-self.goal)<.01:
            while self.path and np.linalg.norm(start-self.path[0])<.015:self.path.pop(0)
            if self.path and clear(start,self.path[0]):return self.path[0].copy()
        self.path=[];self.center=center.copy();self.goal=end.copy()
        if np.linalg.norm(end-center)<radius:return None
        nodes=[start,end]+[center+radius*1.12*np.array([np.cos(a),np.sin(a)]) for a in np.linspace(0,2*np.pi,20,endpoint=False)]
        queue=[(0.,0,[])];seen=set()
        while queue:
            cost,i,path=heapq.heappop(queue)
            if i in seen:continue
            seen.add(i)
            if i==1:
                self.path=[nodes[j].copy() for j in path];return self.path[0].copy()
            for j in range(1,len(nodes)):
                if j not in seen and clear(nodes[i],nodes[j]):
                    heapq.heappush(queue,(cost+float(np.linalg.norm(nodes[i]-nodes[j])),j,path+[j]))
        return None
