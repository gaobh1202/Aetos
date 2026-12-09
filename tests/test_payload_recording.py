import unittest
import numpy as np
from aetos_multiam.tasks.demo_dataset import validate_payload_controls


class PayloadRecordingTest(unittest.TestCase):
    def example(self):
        mode=np.array([[0],[1],[2],[2],[0]])
        target=np.zeros((5,4,1,7));target[1:4,:,:,3]=1.
        arrays=dict(owner=np.where(mode==0,-1,0),payload_mode=mode,completed_substeps=np.full(5,4),
                    payload_wrench=np.zeros((5,4,1,6)),
                    payload_force_point=np.zeros((5,4,1,3)),payload_target_pose=target)
        return arrays,dict(substeps=4,compliant_objects=[0])

    def test_valid_complete_dynamic_insertion_controls(self):
        validate_payload_controls(*self.example())

    def test_missing_control_or_wrong_shape_rejected(self):
        for key in ['payload_mode','payload_wrench','payload_force_point','payload_target_pose']:
            arrays,meta=self.example();del arrays[key]
            with self.subTest(key=key):
                with self.assertRaises(ValueError):validate_payload_controls(arrays,meta)
        arrays,meta=self.example();arrays['payload_wrench']=np.zeros((5,1,6))
        with self.assertRaises(ValueError):validate_payload_controls(arrays,meta)

    def test_ownership_and_force_caps(self):
        for kind in ['free_force','force_cap','torque_cap','owner','missing_compliance','partial']:
            arrays,meta=self.example()
            if kind=='free_force':arrays['payload_wrench'][0,0,0,0]=.1
            if kind=='force_cap':arrays['payload_wrench'][2,0,0,0]=2.01
            if kind=='torque_cap':arrays['payload_wrench'][2,0,0,3]=.081
            if kind=='owner':arrays['owner'][2,0]=-1
            if kind=='missing_compliance':arrays['payload_mode'][2:4]=1
            if kind=='partial':arrays['completed_substeps'][-1]=2
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):validate_payload_controls(arrays,meta)


if __name__=='__main__':unittest.main()
