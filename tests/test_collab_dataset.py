import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np

from aetos_multiam.tasks.demo_dataset import validate_arrays, save_episode


class DatasetTest(unittest.TestCase):
    def data(self):
        n=100
        owner=np.full((n,1),-1); owner[10:40]=0; owner[40:60]=1
        pose=np.tile([0.,0.,.1,1,0,0,0],(n,1,1)); pose[20:60,0,2]=.25; pose[60:,0,2]=.04
        data=dict(t=np.arange(n)*.016,phase=np.zeros(n,dtype=int),owner=owner,
                  object_pose=pose,object_velocity=np.zeros((n,1,6)),
                  fixture_pose=np.tile([0,0,0,1,0,0,0],(n,1)))
        for i in range(2):
            for name,width in [('drone_state',13),('action',4),('arm_target',6),
                    ('arm_q',6),('arm_dq',6),('tool_pose',7),('setpoint',3)]:
                data[f'a{i}_{name}']=np.zeros((n,width))
            data[f'a{i}_payload_mass']=np.zeros(n)
        return data

    def meta(self):
        events=[dict(event=e,object=0,agent=a,t=k*.016) for e,a,k in
                [('attach',0,10),('lift',0,30),('transfer',1,40),('release',1,60)]]
        return dict(task='handover',success=True,protocol_complete=True,control_dt=.016,
                    phase_names=['mission'],events=events,
                    geometry=dict(hammer_corners=list(itertools.product([-.01,.01],repeat=3)),
                        tote_pose=[0,0,0,1,0,0,0],tote_bounds=[[-.3,-.2,0],[.3,.2,.2]]))

    def test_valid(self):
        validate_arrays(self.data(), self.meta())

    def test_reject_corrupt(self):
        for key, value in [('t', np.zeros(100)), ('a0_action', np.zeros((3,4))),
                           ('object_pose', np.full((100,1,7), np.nan)),
                           ('owner', np.zeros((100,1))), ('phase', np.full(100,99)),
                           ('object_velocity',np.zeros((100,6))),('a1_tool_pose',np.zeros((100,3)))]:
            with self.subTest(key=key):
                data = self.data(); data[key] = value
                with self.assertRaises(ValueError): validate_arrays(data, self.meta())

    def test_reject_incomplete_history(self):
        for key,value in [('success',False), ('protocol_complete',False), ('events',[])]:
            meta = self.meta(); meta[key] = value
            with self.assertRaises(ValueError): validate_arrays(self.data(),meta)

    def test_reject_missing_recorded_transfer(self):
        data=self.data()
        data['owner'][40:60]=0
        with self.assertRaises(ValueError): validate_arrays(data,self.meta())

    def test_reject_missing_required_observation(self):
        data=self.data(); del data['a1_arm_q']
        with self.assertRaises(ValueError): validate_arrays(data,self.meta())

    def test_reject_no_lift_or_wrong_endpoint_or_no_settle(self):
        for kind in ['lift','endpoint','settle','event_time']:
            data,meta=self.data(),self.meta()
            if kind=='lift': data['object_pose'][:60,0,2]=.1
            if kind=='endpoint': data['object_pose'][60:,0,0]=1.
            if kind=='settle': data['object_velocity'][-20:,0,0]=1.
            if kind=='event_time': meta['events'][2]['t']=.2
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError): validate_arrays(data,meta)

    def test_never_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'ep.npz'
            save_episode(path,self.data(),self.meta())
            with self.assertRaises(FileExistsError): save_episode(path,self.data(),self.meta())


if __name__ == '__main__': unittest.main()
