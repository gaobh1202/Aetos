"""Restore initial per-environment rigid props without touching other clones."""
import torch


class RigidObjectReset:
    def __init__(self,views):
        self.initial=[]
        for view in views:
            p,q=view.get_world_poses()
            self.initial.append((view,p.reshape(-1,3).clone(),q.reshape(-1,4).clone()))

    def __call__(self,env_ids):
        if len(env_ids)==0:return
        for view,p,q in self.initial:
            indices=torch.as_tensor(env_ids,dtype=torch.long,device=p.device)
            view.set_world_poses(p[indices],q[indices],env_indices=indices)
            view.set_velocities(torch.zeros(len(indices),6,dtype=p.dtype,device=p.device),env_indices=indices)
            view.enable_gravities(indices=indices)
