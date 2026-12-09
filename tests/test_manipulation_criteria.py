import math
import unittest

import numpy as np

from aetos_multiam.tasks.manipulation_criteria import (
    GraspProtocol, gear_metrics, containment_metrics, quat_apply,
)


I = np.array([1., 0., 0., 0.])


class GearCriteriaTests(unittest.TestCase):
    def metrics(self, pos=None, quat=I, velocity=None):
        base = np.array([0., 0., .65])
        offset = np.array([.081, 0., .02])
        return gear_metrics(base if pos is None else pos, quat, base, I,
                            offset, 4., np.zeros(6) if velocity is None else velocity)

    def test_seated_and_yawed_gear_use_mesh_center_not_body_origin(self):
        self.assertTrue(self.metrics()['success'])
        q = np.array([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        offset = np.array([.081, 0., .02])
        body = np.array([0., 0., .65]) + offset - quat_apply(q, offset)
        result = self.metrics(body, q)
        self.assertTrue(result['success'])
        self.assertLess(result['tilt_deg'], 1e-6)

    def test_off_shaft_tilted_moving_and_nonfinite_gears_fail(self):
        self.assertFalse(self.metrics(np.array([.038, 0., .651]))['success'])
        q = np.array([math.cos(.2), math.sin(.2), 0., 0.])
        self.assertFalse(self.metrics(quat=q)['success'])
        self.assertFalse(self.metrics(velocity=np.array([.2, 0, 0, 0, 0, 0]))['success'])
        self.assertFalse(self.metrics(np.array([np.nan, 0., .65]))['success'])


class ContainmentTests(unittest.TestCase):
    def setUp(self):
        self.corners = np.array([[x, y, z] for x in (-.13, .13)
                                 for y in (-.05, .05) for z in (.02, .06)])

    def result(self, corners=None, pos=(0., 0., 0.), quat=I, **kwargs):
        return containment_metrics(self.corners if corners is None else corners,
                                   np.asarray(pos), quat, (.28, .18), 0., .17,
                                   kwargs.get('velocity', np.zeros(6)),
                                   attached=kwargs.get('attached', False))

    def test_full_bounds_and_measured_tote_pose(self):
        self.assertTrue(self.result()['success'])
        q = np.array([math.sqrt(.5), 0., 0., math.sqrt(.5)])
        pos = np.array([2., -3., .5])
        world = quat_apply(q, self.corners) + pos
        self.assertTrue(self.result(world, pos, q)['success'])
        self.assertFalse(self.result(self.corners + [.2, 0, 0])['success'])
        self.assertFalse(self.result(self.corners + [0, 0, .2])['success'])

    def test_attached_moving_or_nonfinite_is_not_done(self):
        self.assertFalse(self.result(attached=True)['success'])
        self.assertFalse(self.result(velocity=np.ones(6))['success'])
        bad = self.corners.copy(); bad[0, 0] = np.nan
        self.assertFalse(self.result(bad)['success'])


class ProtocolTests(unittest.TestCase):
    def test_handover_requires_pick_lift_transfer_release(self):
        p = GraspProtocol('handover')
        with self.assertRaises(ValueError): p.transfer(0, 1, .001, True)
        with self.assertRaises(ValueError): p.attach(0, 0, .2, True)
        with self.assertRaises(ValueError): p.attach(0, 0, .001, False)
        p.attach(0, 0, .001, True)
        with self.assertRaises(ValueError): p.transfer(0, 1, .001, True)
        p.mark_lift(0, .15)
        with self.assertRaises(ValueError): p.transfer(0, 1, .1, True)
        p.transfer(0, 1, .001, True)
        self.assertFalse(p.complete)
        p.release(0)
        self.assertTrue(p.complete)
        p.reset()
        self.assertFalse(p.complete)
        self.assertEqual(p.events, [])

    def test_wrong_agent_and_incomplete_assembly_rejected(self):
        p = GraspProtocol('assembly')
        with self.assertRaises(ValueError): p.attach(0, 1, .001, True)
        for i in (0, 1):
            p.attach(i, i, .001, True)
            with self.assertRaises(ValueError): p.release(i)
            p.mark_lift(i, .15)
            p.release(i)
            self.assertEqual(p.complete, i == 1)


if __name__ == '__main__':
    unittest.main()
