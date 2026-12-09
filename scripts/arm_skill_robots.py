"""What differs between the aerial manipulators in the arm-skill scripts (collect_arm_grasp_demo.py,
run_transport_program.py): where the gripper centre is, which joints the arm policy drives, how the gripper
closes, the drives it flies with, and where its two cameras sit. Importable before Isaac Sim starts.

Per robot:
  link / point     the gripper centre: a point on a link
  arm              the arm's joints
  gripper          the finger joints, each with the sign it moves in when opening; ONE number drives them all
                   (SO101: the jaw angle, rad; AIRBOT: one finger's travel, m), and one number reports them
                   (their mean opening)
  open             that number with the gripper open
  squeeze          how far past the stall point the closed gripper is commanded
  held             above this the gripper has stalled on the bar instead of closing
  lift, lift_arc   how far the scripted expert lifts the handle, and whether along the handle's arc
  retreat_axis     direction from the grasp to the pregrasp, in the gripper-centre frame
  gains, max_effort, pad_friction   what replaces the USD's values (see each)
  cameras          wrist: on `link`; base: on base_link. (eye, look-at point, up) in the parent's frame, or
                   (eye, orientation wxyz)
  bases            feasible base poses (aetos_multiam/data/aerial_transport)
  transport_task, waypoint_task, drone_policy, description   the robot's task configs, its drone policy, and how
                   a planner is told about it
"""
import numpy as np
from scipy.spatial.transform import Rotation as R

ROBOTS = {
    "iris650_soarm100": dict(
        bases="so101_feasible_bases.npz", link="gripper", point=(0.0108, -0.0004, -0.0682),  # = aerial_transport_track.GRASP_LOCAL
        arm=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], gripper={"gripper": 1.0},
        open=1.5, squeeze=0.2, held=0.05, lift=0.04, lift_arc=False,
        gains={"shoulder_pan": (24.0, 3.4), "gripper": (10.0, 0.5)},  # as task.shoulder_pan_gains; the authored jaw drive (kp 0.35) cannot hold anything
        retreat_axis=(0.0, 0.0, 1.0), depth_max={"wrist": 0.5, "base": 1.0},
        cameras={
            # forward: behind the fixed finger, looking along the fingers at what is ahead of them (gripper at the
            # bottom of the image). side: beside the fixed finger looking across at the gripper centre, as the
            # datasets recorded before the forward view existed.
            "wrist": ((-0.12, 0.0, 0.03), (0.011, 0.0, -0.10), (-1.0, 0.0, 0.0)),
            "wrist_side": ((-0.10, 0.0, -0.01), (0.0108, -0.0004, -0.0682), (0.0, 0.0, 1.0)),
            # Under the airframe ahead of the arm, looking down and slightly forward, turned ~45 deg
            # about its axis (set by hand in the viewport; Euler xyz, deg, as the Property panel shows it).
            "base": ((0.17458, 0.00309, -0.05512), tuple(np.roll(R.from_euler("xyz", (1.857, 9.042, 44.59), degrees=True).as_quat(), 1))),
        },
        transport_task="AerialTransport", waypoint_task="AerialWaypointTrack",
        drone_policy="outputs/iris650_soarm100_AerialWaypointTrack/wm_noarm/actor.pt",
        description="quadrotor (0.65 m) with a 5-DoF arm and parallel gripper"),
    "amov950_airbot_bottom": dict(
        bases="airbot_feasible_bases.npz", link="link6", point=(0.0, 0.0, 0.005),  # centre of the finger pads (= arm_mocap_control.py); further back the fingers are not flat
        arm=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"], gripper={"endleft": 1.0, "endright": -1.0},
        open=0.04, squeeze=0.006, held=0.008, lift=0.02, lift_arc=True,
        # Arm joints: the gains this robot flies with (amov_drone_arm.ARM_DRIVE_GAINS), not the USD's rigid ones.
        # The two fingers are separate joints here (the real gripper couples them mechanically), each authored
        # with kp 1e7 N/m and a 15 N limit: both saturate against the bar, so nothing is left to carry it and
        # the lower finger is pushed back open by the handle's weight. A spring the squeeze does not saturate
        # (6 mm past the stall = 30 N per finger) holds: a 5 N load shifts the pair by 0.5 mm.
        gains={"joint1": (1000.0, 50.0), "joint2": (1000.0, 50.0), "joint3": (1000.0, 50.0), "joint4": (350.0, 15.0),
               "joint5": (350.0, 15.0), "joint6": (100.0, 5.0), "endleft": (5000.0, 100.0), "endright": (5000.0, 100.0)},
        max_effort={"endleft": 100.0, "endright": 100.0},
        # The finger colliders carry no physics material; with the default friction a bar held between the flat
        # finger faces slides out along them under the handle's weight unless the lower finger is under it.
        pad_friction={"gripper_left": 1.2, "gripper_right": 1.2},
        retreat_axis=(0.0, 0.0, -1.0), depth_max={"wrist": 0.5, "base": 1.5},
        cameras={
            # Fingers along link6's +z, closing along y, the wide gripper body behind them. Wrist: above the body
            # (the side that faces up at the grasp) and off to one side, looking down at the pads. Base: under the
            # airframe ahead of the arm, looking down at where the handle is from the nominal base, the image's
            # top towards the drone's nose.
            "wrist": ((0.07, -0.12, -0.06), (0.0, 0.0, 0.04), (0.0, -1.0, 0.0)),
            "base": ((0.16, 0.0, -0.10), (0.45, 0.0, -0.62), (1.0, 0.0, 0.0)),
        },
        transport_task="AerialTransportAirbot", waypoint_task="AerialWaypointTrackAirbot",
        drone_policy="outputs/amov950_airbot_AerialWaypointTrack/wm_noarm/actor.pt",
        description="quadrotor (0.95 m) with a 6-DoF arm and parallel gripper"),
}


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Orientation (wxyz) of a USD camera at ``eye`` looking at ``target`` (it looks along -z, +y up)."""
    z = np.asarray(eye, float) - np.asarray(target, float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    return np.roll(R.from_matrix(np.stack([x, np.cross(z, x), z], 1)).as_quat(), 1)


def camera_poses(robot: str, wrist_view: str = "forward") -> dict:
    """name -> (parent: 'link' or 'base', position, orientation wxyz) of the robot's cameras."""
    cams = ROBOTS[robot]["cameras"]
    out = {}
    for name, key, parent in (("wrist", "wrist_side" if wrist_view == "side" else "wrist", "link"), ("base", "base", "base")):
        c = cams[key]
        out[name] = (parent, c[0], look_at(*c) if len(c) == 3 else np.asarray(c[1], float))
    return out


def bind_pad_friction(stage, root: str, robot: str) -> None:
    """Give the robot's finger colliders their friction (author it before the simulation starts)."""
    from pxr import Usd, UsdPhysics, UsdShade

    for body, mu in ROBOTS[robot].get("pad_friction", {}).items():
        mat = UsdShade.Material.Define(stage, f"{root}/{body}/pad_material")
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(mu)
        api.CreateDynamicFrictionAttr(mu)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{root}/{body}")):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")


def apply_drives(view, robot: str, num_envs: int = 1, device="cpu") -> None:
    """Set the drive gains and effort limits that replace the USD's, on an initialized articulation view."""
    import torch

    names = list(view._dof_names)
    for joint, (kp, kd) in ROBOTS[robot]["gains"].items():
        view.set_gains(kps=torch.full((num_envs, 1), kp, device=device), kds=torch.full((num_envs, 1), kd, device=device),
                       joint_indices=torch.tensor([names.index(joint)], device=device))
    for joint, effort in ROBOTS[robot].get("max_effort", {}).items():
        view.set_max_efforts(torch.full((num_envs, 1), effort, device=device), joint_indices=torch.tensor([names.index(joint)], device=device))
