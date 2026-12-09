import unittest
import numpy as np

from aetos_multiam.tasks.compliant_grasp import compliant_wrench, TORQUE_LIMIT
from aetos_multiam.tasks.manipulation_criteria import quat_apply


class CompliantGraspTest(unittest.TestCase):
    def wrench(self, **changes):
        args=dict(position=np.zeros(3),quaternion=np.array([1.,0,0,0]),
                  velocity=np.zeros(6),com_local=np.array([.203,0,.08]),
                  target_position=np.zeros(3),target_quaternion=np.array([1.,0,0,0]),
                  target_com_velocity=np.zeros(3),mass=.05)
        args.update(changes)
        return compliant_wrench(**args)

    def test_equilibrium_force_acts_at_actual_rotated_com(self):
        q=np.array([np.sqrt(.5),0,0,np.sqrt(.5)])
        p=np.array([1.,2.,3.])
        force,torque,point=self.wrench(position=p,quaternion=q,
                                     target_position=p,target_quaternion=q)
        np.testing.assert_allclose(force,[0,0,.4905],atol=1e-9)
        np.testing.assert_allclose(torque,0,atol=1e-9)
        np.testing.assert_allclose(point,p+quat_apply(q,[.203,0,.08]))

    def test_velocity_is_com_velocity_and_damping_opposes_it(self):
        force,torque,_=self.wrench(velocity=np.array([.1,0,0,0,.1,0]))
        self.assertLess(force[0],0)
        self.assertLess(torque[1],0)

    def test_wrench_caps_and_quaternion_double_cover(self):
        kwargs=dict(target_position=np.array([1.,-1.,-1.]),
                    target_quaternion=np.array([0.,1.,0,0]),velocity=np.ones(6)*10)
        f,t,_=self.wrench(**kwargs)
        self.assertLessEqual(np.linalg.norm(f),2.+1e-12)
        self.assertLessEqual(np.linalg.norm(t),TORQUE_LIMIT+1e-12)
        kwargs['target_quaternion']=-kwargs['target_quaternion']
        f2,t2,_=self.wrench(**kwargs)
        np.testing.assert_allclose(f2,f)
        # Avoid the exactly pi ambiguous shortest-arc boundary for this check.
        q=np.array([np.cos(.2),0,0,np.sin(.2)])
        np.testing.assert_allclose(self.wrench(target_quaternion=q)[1],
                                   self.wrench(target_quaternion=-q)[1])

    def test_nonfinite_state_and_invalid_mass_rejected(self):
        for changes in [dict(position=np.full(3,np.nan)),dict(mass=-1.),
                        dict(quaternion=np.zeros(4))]:
            with self.assertRaises(ValueError): self.wrench(**changes)

    def test_tilt_restoring_torque_supports_insertion_contact(self):
        q=np.array([np.cos(.03),0,np.sin(.03),0])
        _,torque,_=self.wrench(quaternion=q)
        self.assertLess(torque[1],-.02)


if __name__=='__main__': unittest.main()
