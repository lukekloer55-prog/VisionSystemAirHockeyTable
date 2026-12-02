"""Nameplate-backed ratings and an explicitly provisional faster servo controller."""
from dataclasses import asdict, replace
import math
import numpy as np

FIELDS={'motor_torque_nm','motor_power_w','motor_rated_rpm','servo_kp','servo_kd','target_slew_rad_s'}
PROFILE={
    'motor':'80AST-A1C02430-110V','driver':'HL-T3DL-V30A-RABF-B',
    'rated_power_w':750.,'rated_torque_nm':2.39,'rated_current_a':8.,
    'driver_max_current_a':15.,'rated_rpm':3000.,
    'rpm_basis':'Approximately 2997 RPM inferred from rated 750 W / 2.39 N.m; confirm P-207',
    'transmission':'direct drive, 1:1 as previously specified',
    'peak_torque':'Not supplied; no peak torque boost is modeled',
    'controller_note':'8 rad/s target slew, Kp=25 and Kd=0.4 are simulation tuning, not measured driver parameters',
}

def nameplate(settings):
    return replace(settings,motor_torque_nm=2.39,motor_power_w=750.,motor_rated_rpm=3000.,
                   target_slew_rad_s=8.,servo_kp=25.,servo_kd=.4).validate()

def compatible_physics(old,new,allow_servo_change=False):
    from airhockey_env import Settings
    a=asdict(Settings(**old));b=asdict(new) if not isinstance(new,dict) else new
    return all(a[k]==b[k] for k in a if not (allow_servo_change and k in FIELDS))

def torque(settings,command,q,v,xp=np):
    requested=settings.servo_kp*(command-q)-settings.servo_kd*v
    cap=xp.minimum(settings.motor_torque_nm,settings.motor_power_w/xp.maximum(xp.abs(v),1e-6))
    result=xp.clip(requested,-cap,cap)
    # Inhibit additional acceleration past rated speed, while allowing braking.
    limit=settings.motor_rated_rpm*math.pi/30
    return xp.where((xp.abs(v)>=limit)&(result*v>0),0.,result)
