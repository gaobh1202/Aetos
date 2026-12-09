import unittest
from pxr import Usd,UsdGeom,UsdPhysics
from aetos_multiam.tasks.scene_geometry import author_payload_arm_filter


class PayloadFilterTest(unittest.TestCase):
    def test_filter_is_authored_on_nested_rigid_body(self):
        stage=Usd.Stage.CreateInMemory()
        wrapper=UsdGeom.Xform.Define(stage,'/World/payload').GetPrim()
        body=UsdGeom.Xform.Define(stage,'/World/payload/Geometry/body').GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        roots=['/World/am_0_0','/World/am_1_0']
        expected=[]
        for root in roots:
            for suffix in ['/base_link','/rotor_0','/manipulator/shoulder','/manipulator/gripper','/arm_link1']:
                prim=UsdGeom.Xform.Define(stage,root+suffix).GetPrim()
                UsdPhysics.RigidBodyAPI.Apply(prim)
                if suffix not in ['/base_link','/rotor_0']: expected.append(root+suffix)
        author_payload_arm_filter(stage,str(body.GetPath()),roots)
        self.assertFalse(wrapper.HasAPI(UsdPhysics.FilteredPairsAPI))
        rel=UsdPhysics.FilteredPairsAPI(body).GetFilteredPairsRel()
        self.assertEqual(set(map(str,rel.GetTargets())),set(expected))

    def test_plain_container_cannot_silently_accept_filter(self):
        stage=Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(stage,'/World/wrapper')
        with self.assertRaises(ValueError): author_payload_arm_filter(stage,'/World/wrapper',[])

    def test_missing_arm_targets_is_an_error(self):
        stage=Usd.Stage.CreateInMemory()
        prim=UsdGeom.Xform.Define(stage,'/World/body').GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        with self.assertRaises(ValueError): author_payload_arm_filter(stage,'/World/body',[])


if __name__=='__main__': unittest.main()
