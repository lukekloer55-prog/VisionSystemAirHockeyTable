"""Time-parameterized paddle guidance, not a motor controller."""
import numpy as np

class PaddleTrajectory:
    def __init__(self):
        self.valid=False;self.stage=None;self.age=0.;self.duration=0.;self.reason='not planned';self.points=[];self.deadline_missed=False
    def plan(self,start,velocity,end,end_velocity,stage,vmax,amax,reachable,deadline=0.):
        start,velocity,end,end_velocity=map(lambda x:np.asarray(x,float),(start,velocity,end,end_velocity))
        self.generation=getattr(self,'generation',0)+1;self.stage=stage;self.age=0.;self.end=end.copy();self.valid=False;self.points=[]
        if not all(np.isfinite(x).all() for x in (start,velocity,end,end_velocity)):self.reason='non-finite state';return
        distance=float(np.linalg.norm(end-start));T=max(.12,2*distance/vmax,np.sqrt(6*distance/amax))
        # Endpoint tangents are bounded by chord length to avoid long loops.
        def tangent(v):
            n=np.linalg.norm(v);return v*min(T/3,distance/max(n,1e-9)/3)
        self.control=np.array([start,start+tangent(velocity),end-tangent(end_velocity),end])
        if stage=='strike' and distance>1e-6:
            direction=(end-start)/distance
            v0=max(0.,min(vmax,float(velocity@direction)))
            v1=min(vmax,float(np.linalg.norm(end_velocity)),np.sqrt(v0*v0+2*amax*distance))
            T=max(.04,2*distance/max(v0+v1,.05))
            self.control=np.array([start,start+direction*v0*T/3,end-direction*v1*T/3,end])
        # Derivative convex-hull bounds guarantee the entire curve's speed/accel,
        # not just the displayed sample points.
        dv=3*np.diff(self.control,axis=0);da=6*np.diff(self.control,n=2,axis=0)
        self.duration=max(T,max(np.linalg.norm(dv,axis=1))/vmax,np.sqrt(max(np.linalg.norm(da,axis=1))/amax))
        self.points=[self.at(t)[0] for t in np.linspace(0,self.duration,17)]
        if not all(reachable(p) for p in self.points):self.reason='path outside sampled arm workspace';self.points=[];return
        self.valid=True;self.reason='ready';self.deadline_missed=bool(deadline>0 and self.duration>deadline)
    def at(self,time=None):
        u=float(np.clip((self.age if time is None else time)/max(self.duration,1e-9),0,1));p=self.control
        q=(1-u)**3*p[0]+3*(1-u)**2*u*p[1]+3*(1-u)*u*u*p[2]+u**3*p[3]
        v=(3*(1-u)**2*(p[1]-p[0])+6*(1-u)*u*(p[2]-p[1])+3*u*u*(p[3]-p[2]))/max(self.duration,1e-9)
        if (self.age if time is None else time)>self.duration:v=np.zeros(2)
        return q,v
    def update(self,dt,start,velocity,end,end_velocity,stage,vmax,amax,reachable,deadline=0.):
        self.age+=dt
        changed=self.stage!=stage
        moved=hasattr(self,'end') and np.linalg.norm(np.asarray(end)-self.end)>.05
        retry=not self.valid and self.age>=.25
        lag=self.valid and self.age>self.duration+.25 and np.linalg.norm(np.asarray(start)-self.end)>.06
        if changed or retry or lag or (stage!='strike' and moved and self.age>=.15):
            self.plan(start,velocity,end,end_velocity,stage,vmax,amax,reachable,deadline)
    def limit_joint_slew(self,joints,limit):
        # Finite-difference check on the sampled IK path; physical actuator torque
        # and power limits remain enforced by the simulator, not by this planner.
        joints=np.asarray(joints)
        if len(joints)>1:
            rate=float(np.max(np.abs(np.diff(joints,axis=0))))*(len(joints)-1)/self.duration
            self.duration*=max(1.,1.1*rate/limit)

    def snapshot(self):
        if not self.valid:return {'valid':False,'reason':self.reason,'points':[]}
        p,v=self.at();return {'valid':True,'points':[x.tolist() for x in self.points],'position':p.tolist(),'velocity':v.tolist(),'arrival_seconds':max(0,self.duration-self.age),'deadline_missed':self.deadline_missed}
