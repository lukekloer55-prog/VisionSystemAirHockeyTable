"""Units and actuator limits are independent of training reward/success tuning."""
import math
import unittest
import numpy as np
from airhockey_env import Settings, training_model
from plotclock_demo import P, chain, BASE_SETBACK
from servo_profile import nameplate, torque


class HardwareContract(unittest.TestCase):
    def test_measured_geometry_units(self):
        self.assertAlmostEqual(np.linalg.norm(P['right_base']-P['left_base']),18*.0254)
        self.assertAlmostEqual(BASE_SETBACK,9.5*.0254)
        for side in ('left','right'):
            upper,lower,_,_=chain(side)
            self.assertAlmostEqual(upper,23*.0254,places=6)
            self.assertAlmostEqual(lower,.71243801286315,places=10)

    def test_nameplate_torque_power_and_speed_constraints(self):
        s=nameplate(Settings());rated=s.motor_rated_rpm*math.pi/30
        speed=np.array([-1000.,-rated-1,-rated,-10.,0.,10.,rated,rated+1,1000.])
        for command in (-math.pi,math.pi):
            output=torque(s,command,np.zeros_like(speed),speed)
            self.assertTrue(np.isfinite(output).all())
            self.assertTrue((abs(output)<=s.motor_torque_nm+1e-12).all())
            self.assertTrue((abs(output*speed)<=s.motor_power_w+1e-9).all())
            self.assertTrue((output[abs(speed)>=rated]*speed[abs(speed)>=rated]<=0).all())
        self.assertGreater(torque(s,math.pi,0.,-rated-1),0.,'Braking must remain available above rated speed')
        self.assertLess(torque(s,-math.pi,0.,rated+1),0.)

    def test_physical_actuator_caps_match_settings(self):
        for s in (Settings(),nameplate(Settings())):
            model=training_model(s)
            np.testing.assert_allclose(model.actuator_ctrlrange,[[-s.motor_torque_nm,s.motor_torque_nm]]*2)
            np.testing.assert_allclose(model.actuator_forcerange,model.actuator_ctrlrange)
            self.assertAlmostEqual(model.opt.timestep,.001)

    def test_invalid_physical_settings_rejected(self):
        for kwargs in ({'motor_torque_nm':float('nan')},{'motor_power_w':0.},
                       {'control_dt':.0205},{'paddle_diameter_m':.5},
                       {'action_angle_rad':math.pi+.01}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):Settings(**kwargs).validate()


if __name__=='__main__':unittest.main()
