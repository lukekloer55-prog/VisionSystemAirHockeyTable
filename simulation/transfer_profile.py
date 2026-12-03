"""Carry common arm tuning across task changes, leaving task rewards separate."""
from dataclasses import asdict,replace
ARM_FIELDS=('joint_travel_cost','closing_cost','min_tip_angle_deg','failure_cost','center_crossing_cost','trajectory_enabled','trajectory_position_cost','trajectory_velocity_cost','paddle_speed_limit_m_s','paddle_accel_limit_m_s2','command_guard_cost')
def inherit_arm(curriculum,source):
 values=source.get('curriculum',{})
 return replace(curriculum,**{k:values[k] for k in ARM_FIELDS if k in values}).validate()
