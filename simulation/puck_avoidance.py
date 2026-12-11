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
    roots=np.polynomial.polynomial.polyroots(derivative)
    samples=[lo,1.]+[float(r.real) for r in roots if abs(r.imag)<1e-7 and lo<r.real<1]
    minimum=min(float(np.polynomial.polynomial.polyval(u,squared)) for u in samples)
    start=float(np.polynomial.polynomial.polyval(lo,squared))
    if start<radius**2:
        extrema=np.polynomial.polynomial.polyroots(np.polynomial.polynomial.polyder(derivative))
        points=[lo,1.]+[float(r.real) for r in extrema if abs(r.imag)<1e-7 and lo<r.real<1]
        return min(np.polynomial.polynomial.polyval(u,derivative) for u in points)>=-1e-9
    return minimum>=radius**2-1e-9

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
