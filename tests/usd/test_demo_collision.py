import unittest
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
from aetos_multiam.tasks.scene_geometry import configure_hammer_collision


class HammerCollisionTest(unittest.TestCase):
    def make_stage(self):
        stage=Usd.Stage.CreateInMemory()
        body=UsdGeom.Xform.Define(stage,'/hammer/body').GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(body)
        UsdPhysics.MassAPI.Apply(body).CreateMassAttr(0.6268)
        mesh=UsdGeom.Mesh.Define(stage,'/hammer/body/mesh').GetPrim()
        UsdPhysics.CollisionAPI.Apply(mesh)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr('sdf')
        return stage,body,mesh

    def test_default_retains_asset_collision(self):
        s,b,m=self.make_stage()
        configure_hammer_collision(s,'/hammer',False)
        self.assertEqual(UsdPhysics.MeshCollisionAPI(m).GetApproximationAttr().Get(),'sdf')

    def test_explicit_demo_collision_preserves_mass_and_mesh(self):
        s,b,m=self.make_stage()
        configure_hammer_collision(s,'/hammer',True)
        self.assertEqual(UsdPhysics.MeshCollisionAPI(m).GetApproximationAttr().Get(),'convexDecomposition')
        api=PhysxSchema.PhysxConvexDecompositionCollisionAPI(m)
        self.assertEqual(api.GetMaxConvexHullsAttr().Get(),32)
        self.assertEqual(api.GetVoxelResolutionAttr().Get(),100000)
        self.assertAlmostEqual(UsdPhysics.MassAPI(b).GetMassAttr().Get(),0.6268,places=6)
        self.assertTrue(m.IsA(UsdGeom.Mesh))


if __name__=='__main__': unittest.main()
