import unittest
import torch
from aetos_multiam.tasks.scene_reset import RigidObjectReset


class View:
    def __init__(self):
        self.p=torch.tensor([[1.,0,0],[11.,0,0]])
        self.q=torch.tensor([[1.,0,0,0],[1.,0,0,0]])
        self.v=torch.zeros(2,6)
        self.gravity=torch.ones(2,dtype=torch.bool)
    def get_world_poses(self):return self.p,self.q
    def set_world_poses(self,p,q,env_indices):self.p[env_indices]=p;self.q[env_indices]=q
    def set_velocities(self,v,env_indices):self.v[env_indices]=v
    def enable_gravities(self,indices):self.gravity[indices]=True


class SceneResetTest(unittest.TestCase):
    def test_reset_is_selective_and_snapshot_does_not_alias_live_state(self):
        views=[View(),View()]
        reset=RigidObjectReset(views)
        for v in views:
            v.p.add_(5);v.q[:]=torch.tensor([0.,0,0,1]);v.v.fill_(2);v.gravity[:]=False
        reset(torch.tensor([1]))
        for v in views:
            torch.testing.assert_close(v.p,torch.tensor([[6.,5,5],[11.,0,0]]))
            torch.testing.assert_close(v.q[1],torch.tensor([1.,0,0,0]))
            self.assertTrue(torch.all(v.v[1]==0))
            self.assertTrue(torch.all(v.v[0]==2))
            self.assertEqual(v.gravity.tolist(),[False,True])
        reset(torch.tensor([0,1]))
        for v in views:
            torch.testing.assert_close(v.p,torch.tensor([[1.,0,0],[11.,0,0]]))
            self.assertTrue(torch.all(v.v==0))
            self.assertTrue(torch.all(v.gravity))


if __name__=='__main__':unittest.main()
