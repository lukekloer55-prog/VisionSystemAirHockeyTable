"""Stateful guidance: transitions occur only on control steps, never on observation reads."""
from copy import deepcopy
import numpy as np
from table_demo import LENGTH, WIDTH

class PlaySequence:
    def __init__(self):
        self.stage='intercept';self.age=0.;self.stable=0.;self.locked=None;self.hit=False;self.contact_age=None;self.transitions=0;self.control_contact=False
    def enter(self,stage):
        if stage!=self.stage:self.transitions+=1
        self.strike_limit=.45;self.stage=stage;self.age=0.;self.stable=0.;self.hit=False;self.contact_age=None;self.locked=None
    def update(self,p,v,pad,hit,dt,speed_limit,advice=None,pad_velocity=None,defense_only=False):
        self.age+=dt;speed=float(np.linalg.norm(v));own=p[1]<-.03
        self.defense_only=defense_only
        if not own:self.control_contact=False
        elif hit:self.control_contact=True
        # A slow incoming puck is still incoming. The attack-speed threshold
        # must not turn an approaching puck into a setup/strike opportunity.
        # A puck deliberately slowed by contact can still drift slightly toward
        # our goal. Distinguish that controlled puck from an untouched incoming
        # launch, and require the same stability interval before setting up.
        controlled=self.control_contact and speed<=min(.12,speed_limit)
        threat=own and v[1]<-.05 and not controlled
        attack_ready=own and speed<=speed_limit and (v[1]>=-.02 or controlled)
        if defense_only:
            if hit:
                self.enter('control');self.defense_hold=np.asarray(pad).copy()
            elif self.stage=='control':
                if self.age>=.25:self.enter('recover')
            elif self.stage=='recover':
                if v[1]<-.05:self.enter('intercept')
            elif self.stage!='intercept':self.enter('intercept')
            return
        if self.stage=='intercept':
            if hit:self.enter('control')
            else:
                self.stable=self.stable+dt if attack_ready else 0.
                if self.stable>=.15:self.enter('setup')
        elif self.stage=='control':
            self.stable=self.stable+dt if attack_ready else 0.
            if self.stable>=.12:self.enter('setup')
            elif not own or self.age>1.5:self.enter('recover')
        elif self.stage=='setup':
            if threat or not own:self.enter('intercept')
            elif hit:self.enter('control')
            elif advice is not None:
                ready=advice.valid and np.linalg.norm(pad-advice.target)<.015
                if pad_velocity is not None:ready &= np.linalg.norm(pad_velocity-v)<.12
                self.stable=self.stable+dt if ready else 0.
                if self.stable>=.10:
                    frozen=deepcopy(advice);self.enter('strike');self.locked=frozen
        elif self.stage=='strike':
            if self.contact_age is not None:self.contact_age+=dt
            elif hit:self.contact_age=0.
            self.hit |= bool(hit)
            # Commit briefly through contact rather than instantly jumping to defense.
            if (self.contact_age is not None and self.contact_age>=.18) or self.age>=getattr(self,'strike_limit',.45):self.enter('recover')
        elif self.stage=='recover':
            home=np.array([0.,-LENGTH/2+.13])
            if (threat and self.age>=.08) or (self.age>=.25 and np.linalg.norm(pad-home)<.10) or self.age>=1.2:self.enter('intercept')
    def shape(self,advice,paddle_radius):
        a=deepcopy(self.locked if self.stage=='strike' and self.locked is not None else advice)
        if self.stage=='recover':
            a.target=np.array([0.,-LENGTH/2+paddle_radius+.08]);a.contact=a.target.copy();a.strike_velocity=np.zeros(2);a.path=[];a.defending=True
        elif self.stage=='strike':
            a.target=a.contact+.06*a.direction
            a.target=np.clip(a.target,[-WIDTH/2+paddle_radius,-LENGTH/2+paddle_radius],[WIDTH/2-paddle_radius,-paddle_radius]);a.defending=False
        elif self.stage=='control':
            a.strike_velocity=np.zeros(2);a.defending=True
            if getattr(self,'defense_only',False):
                a.target=self.defense_hold.copy();a.contact=a.target.copy();a.time=0.
        elif self.stage=='setup':
            # Leave room to accelerate through contact, instead of clipping the
            # puck while crossing diagonally into the setup position.
            offset=a.target-a.contact
            if np.linalg.norm(offset)>1e-6:a.target=a.target+.06*offset/np.linalg.norm(offset)
        return a
