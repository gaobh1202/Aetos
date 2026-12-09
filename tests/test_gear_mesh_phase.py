import unittest
import numpy as np
from aetos_multiam.tasks.manipulation_criteria import gear_mesh_phase_delta


class GearMeshPhaseTest(unittest.TestCase):
    def test_authored_zero_yaws_need_half_small_tooth_period(self):
        delta=gear_mesh_phase_delta(0.,0.)
        self.assertAlmostEqual(abs(np.degrees(delta)),9.)

    def test_compensates_medium_rotation_and_existing_small_yaw(self):
        delta=gear_mesh_phase_delta(np.radians(-1.58),np.radians(3.16))
        self.assertAlmostEqual(abs(np.degrees(delta)),9.)
        # Meshing phase is pi modulo 2pi, not zero.
        residual=40*np.radians(-1.58)+20*(np.radians(3.16)+delta)-np.pi
        self.assertAlmostEqual(np.sin(residual/2),0.)

    def test_existing_mesh_needs_no_turn(self):
        self.assertAlmostEqual(gear_mesh_phase_delta(np.radians(2),np.radians(5)),0.)


if __name__=='__main__':unittest.main()
