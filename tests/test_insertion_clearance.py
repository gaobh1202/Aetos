import unittest
import numpy as np
from aetos_multiam.tasks.manipulation_criteria import insertion_clearance, gear_pair_clearance


class ClearanceTest(unittest.TestCase):
    def measure(self,p,q=(1,0,0,0),v=(0,0,0,0,0,0)):
        return insertion_clearance(p,q,[.081,0,.02],[0,0,.65],[1,0,0,0],4.,.084,v,.004)

    def test_safe_above_shaft_and_remote_pickup(self):
        self.assertAlmostEqual(self.measure([0,0,.738]),.008)
        self.assertIsNone(self.measure([-.631,-1.1,.43]))

    def test_intermediate_undershoot_is_rejected(self):
        self.assertLess(self.measure([0,0,.729]),0.)

    def test_tilt_and_next_step_motion_reduce_clearance(self):
        self.assertLess(self.measure([0,0,.738],[np.cos(.1),0,np.sin(.1),0]),0.)
        self.assertLess(self.measure([0,0,.738],v=[0,0,-3,0,0,0]),0.)

    def test_inverted_gear_upper_face_cannot_bypass_guard(self):
        self.assertLess(self.measure([0,0,.778],[0,1,0,0]),0.)

    def pair(self,p,v=(0,0,0,0,0,0),other_v=(0,0,0,0,0,0)):
        return gear_pair_clearance(p,[1,0,0,0],[0,0,0],4.,.044,v,.004,
                                   [0,0,0],[1,0,0,0],[0,0,0],.084,other_v)

    def test_neighbor_teeth_cannot_be_entered_while_held(self):
        self.assertAlmostEqual(self.pair([.122,0,.108]),.008)
        self.assertLess(self.pair([.122,0,.088]),0.)
        self.assertLess(self.pair([.122,0,.108],[0,0,-3,0,0,0]),0.)

    def test_neighbor_post_and_remote_gear(self):
        self.assertAlmostEqual(self.pair([0,0,.19]),.01)
        self.assertIsNone(self.pair([.4,0,.01]))

    def test_moving_neighbor_consumes_clearance(self):
        self.assertLess(self.pair([.122,0,.108],other_v=[0,0,3,0,0,0]),0.)
        self.assertLess(self.pair([.122,0,.108],other_v=[0,0,0,20,0,0]),0.)


if __name__=='__main__': unittest.main()
