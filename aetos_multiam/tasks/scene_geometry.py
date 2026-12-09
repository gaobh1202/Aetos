"""USD measurements and filters used only after the simulator is started."""
import itertools

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


def body_bounds_local(path):
    """Measured local geometry bounds, including instance-proxy meshes.

    Transform every mesh's vertices into the rigid body's frame. Do not
    assume that a USD's body origin is its visual bounding-box centre.
    """
    from isaacsim.core.utils.stage import get_current_stage
    stage = get_current_stage()
    body = stage.GetPrimAtPath(path)
    inv = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    vertices = []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if pts:
                matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * inv
                vertices.extend(tuple(matrix.Transform(p)) for p in pts)
    if not vertices:
        raise RuntimeError(f'no mesh geometry under {path}')
    xyz = np.asarray(vertices, dtype=float)
    return xyz.min(0), xyz.max(0)


def bounds_corners(lo, hi):
    return np.array(list(itertools.product(*zip(lo, hi))), dtype=float)


def configure_hammer_collision(stage,root_path,enabled=False):
    """Opt-in convex collision for demos; keep the original asset by default.

    The original 270k-vertex SDF hammer against the SDF tote produced persistent
    contact jitter in Isaac 4.1. Convex decomposition retains nonconvex shape
    through multiple hulls; it is an explicit collision approximation.
    """
    if not enabled: return
    from pxr import PhysxSchema
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root_path)):
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr().Set('convexDecomposition')
            api=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
            api.CreateMaxConvexHullsAttr().Set(32)
            api.CreateVoxelResolutionAttr().Set(100000)


def author_payload_arm_filter(stage,payload_body_path,robot_roots):
    """Author the pair filter on a physics actor, never its reference wrapper."""
    prim=stage.GetPrimAtPath(payload_body_path)
    if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f'payload filter requires actual rigid body: {payload_body_path}')
    targets=[]
    for root in robot_roots:
        for body in Usd.PrimRange(stage.GetPrimAtPath(root)):
            name=body.GetName()
            if body.HasAPI(UsdPhysics.RigidBodyAPI) and (
                    '/manipulator/' in str(body.GetPath()) or
                    name.startswith(('arm_','manipulation_')) or name in ('ee_link','gripper','jaw')):
                targets.append(body.GetPath())
    if not targets: raise ValueError('no rigid arm bodies found for payload filter')
    rel=UsdPhysics.FilteredPairsAPI.Apply(prim).CreateFilteredPairsRel()
    rel.SetTargets(targets)
    return len(targets)


GRIP_BODIES = ('gripper', 'jaw', 'finger', 'ee_link')
#: presets whose finger colliders are one hull over the finger and its slide rail (see author_grip_friction)
DECOMPOSE_FINGERS = ('uaquad600_gripper',)


def bind_grip_friction(env):
    """task.grip_friction: that friction coefficient on every gripper collider (finger pads).

    Authored before the simulation starts. The colliders of some arms are instances, which cannot carry a
    binding of their own: those are made editable first.
    """
    mu = env.cfg.task.get('grip_friction', None)
    if mu is None:
        return
    from isaacsim.core.utils.stage import get_current_stage
    roots = [f'{env.template_env_ns}/am_{i}_0' for i in range(env.num_agents)]
    presets = [str(env.cfg.task.aerial_manipulators[i].preset) for i in range(env.num_agents)]
    author_grip_friction(get_current_stage(), roots, mu, decompose=[r for r, p in zip(roots, presets) if p in DECOMPOSE_FINGERS])


def author_grip_friction(stage, robot_roots, mu, decompose=()):
    """Friction coefficient `mu` on the gripper colliders of the robots under `robot_roots` (before the simulation starts).

    `decompose`: robot roots whose gripper colliders are single convex hulls that bridge the fingers' pads (a hull
    over a finger and its slide rail is a wedge, not a pad); those become convex decompositions of the same mesh.
    """
    from pxr import PhysxSchema, UsdShade
    for root in robot_roots:
        mat = UsdShade.Material.Define(stage, f'{root}/finger_pad_material')
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(float(mu))
        api.CreateDynamicFrictionAttr(float(mu))
        api.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim()).CreateFrictionCombineModeAttr('max')
        bodies = [b for b in Usd.PrimRange(stage.GetPrimAtPath(root)) if b.HasAPI(UsdPhysics.RigidBodyAPI)
                  and any(k in b.GetName().lower() for k in GRIP_BODIES)]
        count = 0
        for body in bodies:
            for prim in Usd.PrimRange(body):
                if prim.IsInstance():
                    prim.SetInstanceable(False)
            for prim in Usd.PrimRange(body):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants, 'physics')
                    count += 1
                if root in decompose and prim.HasAPI(UsdPhysics.MeshCollisionAPI) and 'finger' in body.GetName().lower():
                    UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr().Set('convexDecomposition')
                    api = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(prim)
                    api.CreateMaxConvexHullsAttr().Set(16)
                    api.CreateVoxelResolutionAttr().Set(200000)
                    api.CreateShrinkWrapAttr().Set(True)
        print(f'[grip] {root}: friction {float(mu)} on {count} colliders of {[b.GetName() for b in bodies]}', flush=True)


def filter_payload_arm_contacts(env, objects):
    """Explicit opt-in approximation for kinematic carry; keep world contacts."""
    if not env.cfg.task.get('scripted_kinematic_grasp', False):
        return
    from isaacsim.core.utils.stage import get_current_stage
    stage = get_current_stage()
    for obj in objects:
        body=f'{env.template_env_ns}/{obj.name}/{obj.root_body_name}'
        count=author_payload_arm_filter(stage,body,
                [f'{env.template_env_ns}/am_{i}_0' for i in range(env.num_agents)])
        print(f'[demo] payload_filter body={body} rigid_arm_targets={count}',flush=True)
