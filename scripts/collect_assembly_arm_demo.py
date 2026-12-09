"""Collect arm demonstrations for the two arm skills of AerialAssembly (arm only, the drone on a mount).

    pick_gear     take a gear off the table by the post on its top and lift it
    insert_gear   put it onto its shaft on the pillar, let go, back off

As collect_handover_arm_demo.py: the drone is bolted to a kinematic mount that drifts the way a hovering drone
does, a scripted expert drives the gripper centre with the Cartesian controller, and the acting robot's joints,
actions and two cameras are recorded at 25 Hz to <out>/<skill>/epNNNN.npz (export_arm_grasp_lerobot.py reads
them). One episode is a pick followed by an insertion of the same gear; the flight between is not recorded.

The gear is held by contact and friction alone (nothing is attached, every contact is on), with the robot's
own drive limits; see scripts/assembly_skill_robots.py. --gear small puts the medium gear on its shaft first:
the small one has to mesh with it. PhysX runs its dynamics on the GPU (the gears' SDF colliders need that)
with the tensor API on the CPU.

    python scripts/collect_assembly_arm_demo.py --gear medium --episodes 20 --depth --out outputs/assembly_arm_demos/seed0_medium
"""
import argparse
import math
import traceback
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--gear", choices=["medium", "small"], default="medium")
p.add_argument("--robot", choices=["iris650_soarm100", "amov950_airbot_bottom"], default="amov950_airbot_bottom")
p.add_argument("--episodes", type=int, default=10)
p.add_argument("--out", default=None, help="directory for the episode files (omit: only report success)")
p.add_argument("--no-cameras", action="store_true")
p.add_argument("--image-size", type=int, nargs=2, default=[320, 240], metavar=("W", "H"))
p.add_argument("--jitter", type=float, default=0.01, help="size of the base's slow hover drift, m per axis (yaw: 1 deg per cm)")
p.add_argument("--action-noise", type=float, default=0.003, help="std of the noise added to the arm's targets, rad; redrawn at the recording rate")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--depth", action="store_true", help="also record each camera's depth image as <camera>_depth (0..DEPTH_MAX m -> 0..255)")
p.add_argument("--video", default=None, metavar="DIR", help="save every skill's camera views (side by side) as an mp4, failures too")
p.add_argument("--grip-friction", type=float, default=1.0, help="friction coefficient of the finger pads (assumed: the asset gives none)")
p.add_argument("--policy", nargs="+", default=[], metavar="SKILL=HOST:PORT",
               help="closed-loop test: these skills are run by a served policy instead of the scripted expert")
p.add_argument("--policy-extra", type=float, default=0.0, metavar="S", help="a policy gets this much longer than the expert, added to the skill's last phase")
p.add_argument("--aim", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
               help="where the grasp site on the handle is aimed in the gripper-centre frame, m (default: assembly_skill_robots.HANDLE_AIM)")
p.add_argument("--arrive", choices=["wide", "program", "measured"], default="program",
               help="where the drone brings the gear before a place skill. program: as scripts/run_assembly_program.py "
                    "does, heading -90 deg (+-8), the gear's underside PLACE_ABOVE_M over the shaft's top (+-12 mm, +-10 mm in "
                    "height). wide: any heading, +-30 mm, 30..60 mm over the top (the first demos; policies trained on "
                    "them did not find the shaft). measured: what run_assembly_program.py was measured to do (it aims the "
                    "base from the gear's measured place in the gripper): heading -90 deg (+-2), +-3 mm, +-4 mm in height. The "
                    "gear hides its shaft from both cameras, so an offset larger than the fit forgives cannot be imitated; "
                    "use with --jitter 0.002, the hover error of the flight policy")
p.add_argument("--seat", choices=["twist", "peck"], default="twist",
               help="mesh_gear, how the second gear is brought into mesh: pressed down while the wrist turns it to and fro, or "
                    "lifted clear of the teeth, turned a step and set down again, until it goes in (assembly_skill_robots.PECK)")
p.add_argument("--peck-step", type=float, default=None, metavar="DEG", help="--seat peck: the wrist's turn per peck (default: PECK['step'])")
p.add_argument("--peck-firm", action="store_true", help="--seat peck: take the post again in the full grip instead of the light one")
p.add_argument("--twist", type=float, nargs=2, default=None, metavar=("DEG", "HZ"), help="--seat twist: the wrist's to-and-fro (default: TWIST)")
p.add_argument("--describe-gripper", action="store_true", help="print where the fingers are in the gripper-centre frame, and stop")
p.add_argument("--gui", action="store_true")
args = p.parse_args()

from aetos_multiam import init_simulation_app  # noqa: E402

from assembly_skill_robots import (ALIGN_ABOVE, ALIGN_TOL, DRONE_STATE_NAMES, DT, ENGAGE_BELOW, GEARS, GRIP_REACH, HANDLE, HANDLE_AIM, LIFT, PHASES,  # noqa: E402
                                   PECK, POST_GRIP_BELOW_TOP, RECORD_EVERY, ROBOTS, SCALE, SEAT_ABOVE, SEAT_PUSH, SKILL_OF, SKILLS, TWIST, camera_quat)

ROBOT = ROBOTS[args.robot]
if args.twist is not None:
    TWIST = (math.radians(args.twist[0]), args.twist[1])
if args.peck_step is not None:
    PECK["step"] = math.radians(args.peck_step)
HANDLE = ROBOT.get("handle", HANDLE)
HANDLE_AIM = ROBOT.get("aim", HANDLE_AIM)

simulation_app = init_simulation_app({"headless": not args.gui})
try:
    import torch
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.api.simulation_context import SimulationContext
    from isaacsim.core.prims import RigidPrim as RigidPrimView
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation as R

    import aetos_multiam.environments.collaborative.aerial_assembly as asm
    from aetos_multiam.planning.assembly import PLACE_ABOVE_M
    from aetos_multiam.controllers.arm import CartesianController, EndEffector, pose_error
    from aetos_multiam.objects.factory_gear import (GEAR_BOTTOM_Z, GEAR_TOP_Z, PLATE_SIZE_XY, SHAFT_TOP_Z, SHAFT_X, FactoryGear,
                                                    FactoryGearBase)
    from aetos_multiam.robots.presets import get_preset
    from aetos_multiam.robots.robot_base import AerialManipulatorBase
    from aetos_multiam.scenes import WarehouseArena
    from aetos_multiam.tasks.manipulation_criteria import gear_metrics
    from aetos_multiam.tasks.scene_geometry import author_grip_friction

    def T(pos, quat_wxyz=(1, 0, 0, 0)):
        m = np.eye(4)
        m[:3, :3] = R.from_quat(np.roll(np.asarray(quat_wxyz, float), -1)).as_matrix()
        m[:3, 3] = pos
        return m

    def Tz(pos, yaw):
        m = np.eye(4)
        m[:3, :3] = R.from_euler("z", yaw).as_matrix()
        m[:3, 3] = pos
        return m

    def yaw_of(m):
        return float(math.atan2(m[1, 0], m[0, 0]))

    def pq(m):
        return (torch.tensor(m[:3, 3], dtype=torch.float32).reshape(1, 3),
                torch.tensor(np.roll(R.from_matrix(m[:3, :3]).as_quat(), 1), dtype=torch.float32).reshape(1, 4))

    def smooth(u):
        return u * u * (3 - 2 * u)

    sim = SimulationContext(stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=DT, backend="torch", physics_prim_path="/World/PhysicsScene",
                            device="cpu", sim_params={"use_gpu": True, "use_gpu_pipeline": False, "gravity": (0.0, 0.0, -9.81)})
    stage = sim.stage
    # -- the scene of environments/collaborative/aerial_assembly.py ----------------------------------------
    WarehouseArena(floor_color=WarehouseArena.CONCRETE, gantry=False).spawn("/World")
    s = SCALE
    FixedCuboid("/World/gear_pillar", translation=(0.0, 0.0, asm.PILLAR_HEIGHT_M / 2.0), color=np.array(asm.STEEL),
                scale=np.array([PLATE_SIZE_XY[0] * s, PLATE_SIZE_XY[1] * s, asm.PILLAR_HEIGHT_M]))
    w, d, th = asm.TABLE_SIZE_M
    FixedCuboid("/World/gear_table_top", translation=(0.0, asm.TABLE_Y_M, asm.TABLE_TOP_Z_M - th / 2.0), scale=np.array([w, d, th]), color=np.array(asm.STEEL))
    for sx in (-1, 1):
        for sy in (-1, 1):
            FixedCuboid(f"/World/gear_table_leg_{sx + 1}{sy + 1}", color=np.array(asm.DARK),
                        translation=(sx * (w / 2.0 - asm.TABLE_LEG_M), asm.TABLE_Y_M + sy * (d / 2.0 - asm.TABLE_LEG_M), (asm.TABLE_TOP_Z_M - th) / 2.0),
                        scale=np.array([asm.TABLE_LEG_M, asm.TABLE_LEG_M, asm.TABLE_TOP_Z_M - th]))
    BASE_POS = np.array([0.0, 0.0, asm.PILLAR_HEIGHT_M])
    gear_base = FactoryGearBase(name="gear_base", translation=tuple(BASE_POS), scale=s)
    gear_base.spawn("/World")
    gears = {}
    FactoryGear.grab_handle = HANDLE
    for i, size in enumerate(GEARS):
        g = FactoryGear(size, name=f"gear_{i}_{size}", scale=s)
        g.translation = g.resting_translation((-1.0 if i == 0 else 1.0) * asm.GEAR_EDGE_X_M, asm.TABLE_Y_M, asm.TABLE_TOP_Z_M)
        g.spawn("/World")
        gears[size] = g
    gear = gears[args.gear]
    PICK_XY = np.array([(-1.0 if args.gear == GEARS[0] else 1.0) * asm.GEAR_EDGE_X_M, asm.TABLE_Y_M])
    OFF = np.array(gear.mesh_offset)                       # body origin -> centre of the gear's underside
    SHAFT = BASE_POS + np.array([s * SHAFT_X[args.gear], 0.0, 0.0])  # the shaft's axis, at the base's origin height
    SHAFT_TOP = BASE_POS[2] + s * SHAFT_TOP_Z
    SEAT_Z = BASE_POS[2] + s * GEAR_BOTTOM_Z               # the underside of a seated gear
    # grasp site in the gear's body frame: the middle of the arch's bar (which lies along the body's x)
    SITE = np.array([s * SHAFT_X[args.gear], 0.0, s * GEAR_TOP_Z + (FactoryGear.arch_leg_height_m + FactoryGear.grab_post_diameter_m / 2.0 if HANDLE == "arch"
                                                                     else FactoryGear.grab_post_length_m - POST_GRIP_BELOW_TOP)])

    cfg = ROBOT
    am = AerialManipulatorBase(get_preset(cfg["preset"]), name="arm")
    root = am.spawn(translations=[cfg["park"][0]])[0].GetPath().pathString
    mount_prim = UsdGeom.Xform.Define(stage, "/World/mount")
    mount_prim.AddTranslateOp().Set(Gf.Vec3d(*cfg["park"][0]))
    UsdPhysics.RigidBodyAPI.Apply(mount_prim.GetPrim()).CreateKinematicEnabledAttr(True)
    pin = UsdPhysics.FixedJoint.Define(stage, "/World/pin")
    pin.CreateBody0Rel().SetTargets(["/World/mount"])
    pin.CreateBody1Rel().SetTargets([f"{root}/base_link"])
    pin.CreateExcludeFromArticulationAttr(True)
    cams = {}
    if not args.no_cameras:
        from isaacsim.sensors.camera import Camera

        link_prim = [x for x in Usd.PrimRange(stage.GetPrimAtPath(root)) if x.GetName() == cfg["link"] and x.HasAPI(UsdPhysics.RigidBodyAPI)][0].GetPath().pathString
        if "drives" in cfg:  # the cameras of scripts/arm_skill_robots.py
            from arm_skill_robots import camera_poses
            cam_defs = camera_poses(cfg["drives"])
        else:
            cam_defs = {name: (parent, c[0], camera_quat(cfg, name)) for name, (parent, *c) in cfg["cameras"].items()}
        for name, (parent, eye, quat) in cam_defs.items():
            parent = link_prim if parent == "link" else f"{root}/base_link"
            cam = UsdGeom.Camera.Define(stage, f"{parent}/{name}_cam")
            cam.AddTranslateOp().Set(Gf.Vec3d(*eye))
            cam.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in quat]))
            cam.CreateFocalLengthAttr(12.0)
            cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
            cams[name] = Camera(prim_path=f"{parent}/{name}_cam", resolution=tuple(args.image_size))
    if "drives" in cfg:
        from arm_skill_robots import apply_drives, bind_pad_friction
        bind_pad_friction(stage, root, cfg["drives"])
    else:
        author_grip_friction(stage, [root], args.grip_friction)

    sim.reset()
    am.initialize(reset_rest_pose=False)
    sim.reset()  # the second reset re-solves the mounted arm's rest pose (robot_base.initialize)
    am.reattach()
    view = am.drone._view
    mount = RigidPrimView("/World/mount", reset_xform_properties=False)
    mount.initialize()
    gviews = {k: RigidPrimView(f"/World/{g.name}/{g.root_body_name}", reset_xform_properties=False) for k, g in gears.items()}
    for v in gviews.values():
        v.initialize()
    gview = gviews[args.gear]
    names = list(view._dof_names)
    arm_idx = torch.tensor([names.index(n) for n in cfg["arm"]])
    jaw_idx = torch.tensor([names.index(n) for n in cfg["gripper"]])
    jaw_sign = torch.tensor(list(cfg["gripper"].values()))
    all_idx, N = torch.cat([arm_idx, jaw_idx]), len(cfg["arm"])
    if "drives" in cfg:
        apply_drives(view, cfg["drives"])
    else:
        for joint, (kp, kd) in {**cfg["gains"], **cfg.get("grip_gains", {})}.items():
            view.set_gains(kps=torch.full((1, 1), kp), kds=torch.full((1, 1), kd), joint_indices=torch.tensor([names.index(joint)]))
        view.set_max_efforts(torch.full((1, len(all_idx)), cfg["max_effort"]), joint_indices=all_idx)
    ee = EndEffector(view, cfg["link"], arm_idx, cfg["point"])
    lim = view.get_dof_limits().reshape(-1, view.num_dof, 2)[0][arm_idx]
    ctl = CartesianController(kp=8.0, kr=8.0, damping=0.02, position_first=True)
    if "bases" in cfg:  # the arm's default posture, as in AerialTransport
        from pathlib import Path as _P
        q_home = torch.tensor(np.load(_P(__file__).resolve().parents[1] / "aetos_multiam/data/aerial_transport" / cfg["bases"])["q_default"], dtype=torch.float32)
        q_carry = q_home.clone()
    else:
        q_home = torch.tensor([cfg["home"].get(n, 0.0) for n in cfg["arm"]], dtype=torch.float32)
        q_home = torch.minimum(torch.maximum(q_home, lim[:, 0]), lim[:, 1])
        q_carry = torch.tensor([cfg["carry"].get(n, 0.0) for n in cfg["arm"]], dtype=torch.float32)
    for c in cams.values():
        c.initialize()
        if args.depth:
            c.add_distance_to_image_plane_to_frame()
    image_names = [*cams, *(f"{n}_depth" for n in cams if args.depth)]
    rng = np.random.default_rng(args.seed)

    class W:  # the state of the one robot and of the recording
        t, k, drift = 0.0, 0, None
        base = base_now = Tz(*cfg["park"])
        q_cmd, jaw_cmd, target, noise = q_home.reshape(1, -1).clone(), cfg["open"], None, torch.zeros(N)
        rec, policy, pol_cmd, odom0 = None, None, None, []

    def targets(q_arm, jaw):
        return torch.cat([torch.as_tensor(q_arm, dtype=torch.float32).reshape(-1), float(jaw) * jaw_sign]).reshape(1, 1, -1)

    def reset_robot(base):
        W.base, W.base_now = base.copy(), base.copy()
        mount.set_world_poses(*pq(base))
        view.set_world_poses(*pq(base))
        view.set_velocities(torch.zeros(1, 1, 6))
        W.q_cmd, W.jaw_cmd, W.target = q_home.reshape(1, -1).clone(), cfg["open"], None
        q0 = targets(W.q_cmd[0], W.jaw_cmd)
        view.set_joint_positions(q0, joint_indices=all_idx)
        view.set_joint_velocities(torch.zeros(1, 1, view.num_dof))
        view.set_joint_position_targets(q0, joint_indices=all_idx)

    def joints():
        q = view.get_joint_positions().reshape(-1, view.num_dof)[0]
        return torch.cat([q[arm_idx], (q[jaw_idx] * jaw_sign).mean(0, keepdim=True)])

    def grip():
        return float(joints()[N])

    def ee_pose():
        pos, quat = ee.pose()
        return T(pos[0].numpy(), quat[0].numpy())

    def gear_pose(v=None):
        gp, gq = (v or gview).get_world_poses()
        return T(gp[0].numpy(), gq[0].numpy())

    def drone_state():
        bp, bq = view.get_world_poses()
        vel = view.get_velocities().reshape(-1, 6)[0].numpy()
        rot = R.from_quat(np.roll(bq.reshape(4).numpy(), -1))
        pos, yaw = bp.reshape(3).numpy().astype(float), float(rot.as_euler("zyx")[0])
        if not W.odom0:
            W.odom0.extend([pos, yaw])
        dxyz = R.from_euler("z", -W.odom0[1]).apply(pos - W.odom0[0])
        dyaw = (yaw - W.odom0[1] + math.pi) % (2 * math.pi) - math.pi
        return np.array([*dxyz, dyaw, *rot.inv().apply(vel[:3]), rot.inv().apply(vel[3:])[2]], dtype=np.float32)

    def images():
        out = {n: c.get_rgba()[:, :, :3].copy() for n, c in cams.items()}
        if args.depth:
            for n, c in cams.items():
                dep = np.nan_to_num(np.asarray(c.get_depth(), dtype=np.float32), nan=np.inf, posinf=np.inf)
                out[f"{n}_depth"] = np.repeat((np.clip(dep / cfg["depth_max"][n], 0.0, 1.0) * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        return out

    def tick(render=False):
        W.t += DT
        amp, freq, ph = W.drift
        dr = (amp * np.sin(2 * np.pi * freq * W.t + ph)).sum(0)
        W.base_now = W.base @ Tz(dr[:3], dr[3])
        bp, bq = pq(W.base_now)
        mount._physics_view.set_kinematic_targets(torch.cat([bp, bq[:, 1:], bq[:, :1]], -1), torch.tensor([0]))
        pol = W.policy if W.rec is not None else None
        if pol is not None:  # the policy's joint targets, a new one at the recording rate
            if W.k % RECORD_EVERY == 0:
                pol.send({"state": joints().tolist() + [float(v) for v in drone_state()], "shape": (args.image_size[1], args.image_size[0]),
                          **{n: np.ascontiguousarray(im).tobytes() for n, im in images().items()}})
                W.pol_cmd = torch.tensor(pol.recv()[:N + 1], dtype=torch.float32)
            W.q_cmd, W.jaw_cmd = W.pol_cmd[:N].reshape(1, -1).clone(), float(W.pol_cmd[N])
        elif W.target is not None:
            pos, quat = ee.pose()
            e_p, e_r = pose_error(*pq(W.target), pos, quat)
            q_now = view.get_joint_positions().reshape(-1, view.num_dof)[:, arm_idx]
            W.q_cmd = ctl.step(ee.jacobian(), e_p, e_r, q_now, W.q_cmd, lim[:, 0], lim[:, 1], DT)
        clean = torch.cat([W.q_cmd[0], torch.tensor([W.jaw_cmd])])
        sent = clean.clone()
        if W.rec is not None and pol is None:
            if W.k % RECORD_EVERY == 0:
                W.noise[:] = args.action_noise * torch.randn(N)
            sent[:N] += W.noise
        view.set_joint_position_targets(targets(sent[:N], sent[N]), joint_indices=all_idx)
        if W.rec is not None and W.k % RECORD_EVERY == 0:
            phase, rec = W.rec
            for n, im in images().items():
                rec[f"image_{n}"].append(im)
            for name, v in (("q", joints().numpy()), ("drone_state", drone_state()), ("action", clean.numpy()), ("action_executed", sent.numpy()),
                            ("phase", phase), ("base_pose", W.base_now), ("gear_pose", gear_pose()), ("ee_pose", ee_pose()),
                            ("ee_target", W.target if W.target is not None else ee_pose())):
                rec[name].append(np.asarray(v, dtype=np.float32 if name != "phase" else np.int64))
        sim.step(render=render or args.gui)
        W.k += 1

    def transit(goal, posture, seconds):  # move the mount and the arm there, unrecorded
        b0, q0 = W.base.copy(), joints()[:N].reshape(1, -1).clone()
        n = int(seconds / DT)
        for j in range(n):
            u = smooth((j + 1) / n)
            dyaw = (yaw_of(goal) - yaw_of(b0) + math.pi) % (2 * math.pi) - math.pi
            W.base = Tz(b0[:3, 3] + u * (goal[:3, 3] - b0[:3, 3]), yaw_of(b0) + u * dyaw)
            W.target = None
            W.q_cmd = q0 + min(1.0, 2.0 * (j + 1) / n) * (posture.reshape(1, -1) - q0)
            tick()
        for j in range(50):
            tick()

    renders = lambda: bool((args.out or args.video or args.policy) and not args.no_cameras)  # noqa: E731
    policies = {}
    for spec in args.policy:
        from multiprocessing.connection import Client

        skill, addr = spec.split("=")
        host, port = addr.split(":")
        assert skill in SKILLS, f"--policy: {skill} is not one of {SKILLS}"
        policies[skill] = Client((host, int(port)))

    def record_skill(skill, script):
        """Run `script(phase name, u in (0,1], first step of the phase, seconds into the phase)` over the skill's phases."""
        W.odom0.clear()
        rec = {key: [] for key in ("q", "action", "action_executed", "phase", "drone_state", "base_pose", "gear_pose", "ee_pose", "ee_target",
                                   *(f"image_{n}" for n in image_names))}
        for _ in range(12 if renders() else 0):  # the renderer is a few frames behind
            tick(render=True)
        W.policy = policies.get(skill)
        if W.policy is not None:
            W.policy.send("reset")
            W.pol_cmd = torch.cat([W.q_cmd[0], torch.tensor([W.jaw_cmd])])
        for phase, (name, seconds) in enumerate(PHASES[skill]):
            W.rec = (phase, rec)
            n = int((seconds + (args.policy_extra if W.policy is not None and phase == len(PHASES[skill]) - 1 else 0.0)) / DT)
            for j in range(n):
                script(name, smooth((j + 1) / n), j == 0, j * DT)
                tick(render=renders() and (W.k + 1) % RECORD_EVERY == 0)
        W.rec = W.policy = None
        return rec

    def save(skill, rec, ok, ep, extra):
        if args.video and cams:
            import subprocess

            import imageio_ffmpeg
            frames = [np.hstack([rec[f"image_{n}"][j] for n in image_names]) for j in range(len(rec["q"]))]
            out = Path(args.video) / skill
            out.mkdir(parents=True, exist_ok=True)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{frames[0].shape[1]}x{frames[0].shape[0]}", "-r", str(round(1 / (DT * RECORD_EVERY))), "-i", "-",
                            "-pix_fmt", "yuv420p", str(out / f"ep{ep:04d}_{'ok' if ok else 'fail'}.mp4")],
                           input=b"".join(np.ascontiguousarray(x).tobytes() for x in frames), check=True)
        if args.out and ok:  # failed attempts are not demonstrations
            out = Path(args.out) / skill
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"ep{ep:04d}.npz", **{key: np.stack(v) for key, v in rec.items() if v}, success=True,
                                phase_names=np.array([n for n, _ in PHASES[skill]]), fps=1.0 / (DT * RECORD_EVERY), skill=skill, gear=args.gear,
                                drone_state_names=np.array(DRONE_STATE_NAMES), joint_names=np.array([*cfg["arm"], next(iter(cfg["gripper"]))]),
                                robot=cfg["preset"], **extra)

    W.drift = (np.zeros((2, 4)), np.ones((2, 4)), np.zeros((2, 4)))
    reset_robot(W.base)
    for _ in range(100):
        tick()
    HOME = np.linalg.inv(W.base_now) @ ee_pose()  # home-posture gripper centre in the base frame
    REST = {k: gear_pose(v) for k, v in gviews.items()}
    transit(W.base, q_carry, 1.5)
    CARRY = np.linalg.inv(W.base_now) @ ee_pose()
    print(f"[collect] gripper centre in the base frame: home {np.round(HOME[:3, 3], 3)}, carry {np.round(CARRY[:3, 3], 3)}; fingers {np.round(-HOME[:3, 2], 2)}", flush=True)
    print(f"[collect] {args.gear} gear rests at {np.round(REST[args.gear][:3, 3], 3)}; shaft axis {np.round(SHAFT[:2], 3)}, top {SHAFT_TOP:.3f}, seat {SEAT_Z:.3f}", flush=True)
    for _ in range(0 if args.no_cameras else 10):
        sim.render()

    def describe_gripper(tag):  # the gripper's bodies in the gripper-centre frame: where the fingers are around it
        e = np.linalg.inv(ee_pose())
        for body in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if body.HasAPI(UsdPhysics.RigidBodyAPI) and any(k in body.GetName().lower() for k in ("gripper", "jaw")):
                pts = []
                for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                    if prim.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(prim).GetPointsAttr().Get():
                        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        pts.extend(tuple(m.Transform(x)) for x in UsdGeom.Mesh(prim).GetPointsAttr().Get())
                if not pts:
                    continue
                q = (e @ np.c_[np.asarray(pts, float), np.ones(len(pts))].T).T[:, :3] * 1000
                print(f"[collect] {tag}: {body.GetName()} spans {np.round(q.min(0)).tolist()} .. {np.round(q.max(0)).tolist()} mm in the gripper-centre frame", flush=True)
                for z0, z1 in ((-20, -5), (-5, 10), (10, 30), (30, 60)):  # slices along the fingers
                    sl = q[(q[:, 2] >= z0) & (q[:, 2] < z1)]
                    if len(sl):
                        print(f"[collect]     z {z0:+d}..{z1:+d}: x {sl[:, 0].min():.0f}..{sl[:, 0].max():.0f}, y {sl[:, 1].min():.0f}..{sl[:, 1].max():.0f}", flush=True)

    if args.describe_gripper:
        for tag, jaw in (("open", cfg["open"]), ("half", 0.6), ("closed", -0.17)):
            W.jaw_cmd = jaw
            for _ in range(150):
                tick(render=True)  # the stage's transforms follow the simulation when it renders
            describe_gripper(f"jaw {grip():.2f} ({tag})")
        # candidate postures: where the gripper centre is in the base frame, which way the fingers point and the jaw closes
        print(f"[collect] joint limits {dict(zip(cfg['arm'], np.round(lim.numpy(), 2).tolist()))}", flush=True)
        for lift, elbow, wrist, roll in ((-0.6, 0.6, -math.pi / 2, math.pi / 2), (-0.6, 0.6, 0.0, math.pi / 2), (-0.6, 0.6, 0.0, 0.0), (0.3, 0.6, -0.9, 0.0),
                                         (0.6, 0.9, -1.5, 0.0), (0.0, 1.2, -1.2, 0.0), (-0.3, 1.5, -1.2, 0.0), (0.9, 0.3, -1.2, 0.0)):
            q = torch.tensor([0.0, lift, elbow, wrist, roll])
            transit(W.base, q, 1.5)
            e = np.linalg.inv(W.base_now) @ ee_pose()
            print(f"[collect] lift {lift:+.2f} elbow {elbow:+.2f} wrist {wrist:+.2f} roll {roll:+.2f}: reached {np.round(joints()[:N].numpy(), 2).tolist()}, centre {np.round(e[:3, 3], 3).tolist()}, "
                  f"fingers {np.round(-e[:3, 2], 2).tolist()}, jaw closes along {np.round(-e[:3, 0], 2).tolist()}", flush=True)
        raise SystemExit

    def opened():
        return abs(grip() - cfg["open"]) < cfg["grip_tol"]

    def site_now():
        return (gear_pose() @ T(SITE))[:3, 3]

    def grips():
        return not opened() and float(np.linalg.norm(ee_pose()[:3, 3] - site_now())) < GRIP_REACH

    def underside():  # centre of the gear's underside, world
        return (gear_pose() @ T(OFF))[:3, 3]

    def metrics(size):
        g, v = gears[size], gviews[size]
        gp, gq = v.get_world_poses()
        return gear_metrics(gp[0].numpy(), gq[0].numpy(), BASE_POS, np.array([1.0, 0, 0, 0]), g.mesh_offset, s, v.get_velocities()[0].numpy())

    def run_episode(ep):
        res = {}
        # the gear on the table, give or take, at any angle; the other gear out of the way or (small gear) on its shaft
        gyaw = rng.uniform(-math.pi, math.pi)
        c0 = np.r_[PICK_XY + rng.uniform(-0.05, 0.05, 2), asm.TABLE_TOP_Z_M + 0.002]
        g0 = Tz(c0 - R.from_euler("z", gyaw).apply(OFF), gyaw)
        gview.set_world_poses(*pq(g0))
        gview.set_velocities(torch.zeros(1, 6))
        if args.gear == "small":  # the medium gear is on its shaft already, turned wherever it stopped
            myaw = rng.uniform(-math.pi, math.pi)
            mo = np.array(gears["medium"].mesh_offset)
            gviews["medium"].set_world_poses(*pq(Tz(BASE_POS + mo - R.from_euler("z", myaw).apply(mo), myaw)))
            gviews["medium"].set_velocities(torch.zeros(1, 6))
        scale = np.array([1, 1, 1, math.radians(100)]) * args.jitter
        W.drift = (rng.normal(size=(2, 4)) * scale, rng.uniform(0.1, 0.6, (2, 4)), rng.uniform(0, 2 * np.pi, (2, 4)))

        def start_base(point, yaw, offset):
            """A base at heading `yaw` from which the home-posture gripper centre is `offset` from `point`, give or take."""
            want = point + np.asarray(offset) + rng.uniform(-1, 1, 3) * cfg["spread"]
            return Tz(want - R.from_euler("z", yaw).apply(HOME[:3, 3]), yaw)

        # --- pick_gear: from above, the jaw closing across the handle's bar ---
        site = c0 - OFF * [0, 0, 1] + [0, 0, SITE[2]]  # the middle of the bar
        yaw = -math.pi / 2 + math.radians(rng.uniform(-20, 20))  # facing the table from the bay's middle
        byaw = yaw + (gyaw - yaw + math.pi / 2) % math.pi - math.pi / 2  # the bar's direction, the way round that is nearer the heading
        grasp_R = R.from_euler("z", byaw if "roll_deg" not in cfg else yaw).as_matrix() @ HOME[:3, :3] @ R.from_euler("z", cfg.get("roll_deg", 0.0), degrees=True).as_matrix()
        back = -grasp_R[:, 2] if cfg.get("approach") == "fingers" else np.array([0.0, 0.0, 1.0])  # from the grasp to the pregrasp
        reset_robot(start_base(site, yaw, cfg["start_back"] * back))
        for _ in range(50):
            tick()
        z0 = gear_pose()[2, 3]
        grasp = np.eye(4)
        grasp[:3, :3], grasp[:3, 3] = grasp_R, site
        site = site - grasp[:3, :3] @ np.asarray(args.aim or HANDLE_AIM)  # the gripper centre goes where the site is at HANDLE_AIM in its frame
        grasp[:3, 3] = site
        st = {}

        def s1(name, u, first, tau):
            if first and name == "reach":
                st["start"] = ee_pose()[:3, 3].copy()
            if first and name == "lift":
                st["from"] = ee_pose()[:3, 3].copy()
            if first and name in ("close", "lift"):  # where the post is in the gripper-centre frame, and how the gear stands
                e = ee_pose()
                st[f"at_{name}"] = (np.round(e[:3, :3].T @ (site_now() - e[:3, 3]) * 1000).tolist(), round(math.degrees(math.acos(np.clip(gear_pose()[2, 2], -1, 1))), 1), round(grip(), 3),
                                    f"gripper {math.degrees(np.linalg.norm(R.from_matrix(grasp[:3, :3].T @ e[:3, :3]).as_rotvec())):.1f} deg off its target")
            tgt = grasp.copy()
            pre = site + cfg["retreat"] * back
            if name == "reach":  # start -> pregrasp -> site as one motion along the two legs
                l1, l2 = np.linalg.norm(pre - st["start"]), np.linalg.norm(site - pre)
                d = u * (l1 + l2)
                tgt[:3, 3] = st["start"] + (pre - st["start"]) * d / l1 if d < l1 else pre + (site - pre) * (d - l1) / l2
            elif name == "close":
                W.jaw_cmd = cfg["open"] + min(1.0, u / 0.7) * (cfg["grip_close"] - cfg["open"])
            else:
                tgt[:3, 3] = st["from"] + (0.0, 0.0, LIFT * (u if name == "lift" else 1.0))
            W.target = tgt

        rec = record_skill("pick_gear", s1)

        def hang():  # how the gear hangs: the bar's slope, and how far the gear has swung about the bar, deg
            g = gear_pose()
            bz = g[2, 0]
            up = g[:3, 2] - g[:3, 0] * g[2, 2] * 0  # the gear's axis
            side = np.cross(g[:3, 0], [0.0, 0.0, 1.0])
            return round(math.degrees(math.asin(np.clip(bz, -1, 1))), 1), round(math.degrees(math.atan2(up @ side / max(np.linalg.norm(side), 1e-9), up[2])), 1)

        st["hang"] = [hang()]
        for _ in range(50):
            tick()
        st["hang"].append(hang())
        lifted = gear_pose()[2, 3] - z0
        tilt = math.degrees(math.acos(np.clip(gear_pose()[2, 2], -1, 1)))
        # held, and hanging near enough upright for the wrist to level it (the pads' friction holds the bar at
        # whatever angle the closing jaw rolled it to: 14 deg as a rule, now and then far more)
        ok = grips() and lifted > 0.5 * LIFT and abs(st["hang"][1][0]) < 10 and abs(st["hang"][1][1]) < 25
        res["pick_gear"] = ok
        print(f"[collect] ep {ep:3d} pick_gear ({args.gear}): {'OK  ' if ok else 'FAIL'} gripper centre {np.linalg.norm(ee_pose()[:3, 3] - site_now()) * 1000:.1f} mm from the site, "
              f"jaw {grip():.3f}, lifted {lifted * 1000:.0f} mm, gear tilted {tilt:.1f} deg; post in the gripper frame (mm), gear tilt, jaw: "
              f"before closing {st.get('at_close')}, after {st.get('at_lift')}; bar slope / swing about the bar (deg) after the hold {st['hang'][0]}, 1.5 s later {st['hang'][1]}", flush=True)
        save("pick_gear", rec, ok, ep, dict(gear_start=g0))
        if not ok:
            return res

        # --- carried to the pillar: the gear arrives near its shaft, above it, as well as a drone holds its place ---
        hang = underside() - ee_pose()[:3, 3]  # where the gear's underside is from the gripper centre now
        if args.arrive == "wide":
            yaw_i = math.radians(rng.uniform(-180, 180))
            over = np.r_[SHAFT[:2], SHAFT_TOP + 0.03] + np.r_[rng.uniform(-0.03, 0.03, 2), rng.uniform(0.0, 0.03)]  # the underside, to start with
        elif args.arrive == "measured":
            yaw_i = math.radians(-90.0 + rng.uniform(-2, 2))
            over = np.r_[SHAFT[:2], SHAFT_TOP + PLACE_ABOVE_M] + np.r_[rng.uniform(-0.003, 0.003, 2), rng.uniform(-0.012, 0.012)]  # (wide in height: uncorrected, these arrivals were 10 mm low)
        else:
            yaw_i = math.radians(-90.0 + rng.uniform(-8, 8))
            over = np.r_[SHAFT[:2], SHAFT_TOP + PLACE_ABOVE_M] + np.r_[rng.uniform(-0.012, 0.012, 2), rng.uniform(-0.01, 0.01)]
        ee_at = over - hang
        base_i = Tz(ee_at - R.from_euler("z", yaw_i).apply((np.linalg.inv(W.base_now) @ ee_pose())[:3, 3]), yaw_i)
        up = W.base.copy()
        up[2, 3] = base_i[2, 3] + 0.15
        transit(up, joints()[:N], 2.0)
        transit(base_i, joints()[:N], 4.0)
        if args.arrive == "measured":
            # the program's executor places the drone from the gear's measured pose, so the gear is over the shaft to a
            # millimetre or two when the skill starts; `hang` was taken before the carry (another heading, the gear
            # swinging), which left it 9 mm off as a rule. Move the mount by what is left, twice.
            for _ in range(2):
                fix = W.base.copy()
                fix[:3, 3] += over - underside()
                transit(fix, joints()[:N], 1.0)
            print(f"[collect] ep {ep:3d} arrived: underside {np.round((underside() - np.r_[SHAFT[:2], SHAFT_TOP]) * 1000, 1).tolist()} mm from the shaft's top", flush=True)
        if not grips():
            print(f"[collect] ep {ep:3d} the gear was lost on the way to the pillar", flush=True)
            return res
        orient = ee_pose()[:3, :3].copy()

        trace, skill2 = [], SKILL_OF[args.gear]
        T2 = dict(PHASES[skill2])

        def s2(name, u, first, tau):
            if first:
                st["c0"], st["e0"] = underside().copy(), ee_pose()[:3, 3].copy()
                c = underside()  # where the gear is as each phase starts: off the shaft's axis, above its top, tilt, held or not
                trace.append(f"{name}: {np.linalg.norm(c[:2] - SHAFT[:2]) * 1000:.0f} mm off, {(c[2] - SHAFT_TOP) * 1000:+.0f} mm, "
                             f"{math.degrees(math.acos(np.clip(gear_pose()[2, 2], -1, 1))):.0f} deg, {'held' if grips() else 'NOT held'}")
            if name in ("align", "lower"):
                # where the underside's centre should be now; the gripper is moved by what the gear is short of it
                if name == "align":  # there by 70% of the time, the rest for the arm to catch up with where the gear should be
                    v = smooth(min(1.0, (tau / T2["align"]) / 0.7))
                    goal = st["c0"] + v * (np.r_[SHAFT[:2], SHAFT_TOP + ALIGN_ABOVE] - st["c0"])
                else:  # down at a steady rate (all the way in 60% of the time), but only while it is over the shaft
                    if first:
                        st["down"] = 0.0
                    if np.linalg.norm(underside()[:2] - SHAFT[:2]) < ALIGN_TOL:
                        st["down"] = min(1.0, st["down"] + DT / (0.6 * T2["lower"]))
                    goal = np.r_[SHAFT[:2], SHAFT_TOP + ALIGN_ABOVE - st["down"] * (ALIGN_ABOVE + ENGAGE_BELOW)]
                # level the gear: turn the gripper by what the gear's axis is off the vertical, 3/s of it
                gz = gear_pose()[:3, 2]
                ax = np.cross(gz, [0.0, 0.0, 1.0])
                ang = math.atan2(np.linalg.norm(ax), gz[2])
                if ang > 1e-4:
                    st["orient"] = R.from_rotvec(ax / np.linalg.norm(ax) * ang * 3.0 * DT).as_matrix() @ st.get("orient", orient)
                tgt = np.eye(4)
                tgt[:3, :3] = st.get("orient", orient)
                tgt[:3, 3] = ee_pose()[:3, 3] + np.clip(2.0 * (goal - underside()), -0.03, 0.03)
                W.target = tgt
            elif name in ("follow", "regrip", "seat"):  # the gripper on the post where it is now; turning and pressing in `seat`
                if name == "regrip":
                    W.jaw_cmd = cfg["open"] + min(1.0, u / 0.7) * (cfg["grip_close" if args.peck_firm else "light_grip"] - cfg["open"])
                seated = underside()[2] - SEAT_Z < 0.003  # (it may have gone all the way down by itself)
                peck = args.seat == "peck" and name == "seat"
                if name == "seat" and first:
                    st["z0"], st["u0"], st["turn"], st["in"] = st["at"][2], underside()[2], 0.0, False
                    st["yaw0"] = (yaw_of(gear_pose()), yaw_of(gear_pose(gviews["medium"])))
                if name == "seat":
                    st["yaw1"] = (yaw_of(gear_pose()), yaw_of(gear_pose(gviews["medium"])))
                    if not st["in"] and (seated or underside()[2] < st["u0"] - PECK["in"] or st["u0"] - SEAT_Z < 0.030):
                        # the teeth have passed (or it never rested on them): from here it is taken down, from where the gripper is now
                        st["in"] = True
                        st["z0"], st["u0"], st["at"][2] = ee_pose()[2, 3], underside()[2], ee_pose()[2, 3]
                if peck and not st["in"]:
                    c = (tau % PECK["period"]) / PECK["period"]
                    if 0.3 <= c < 0.6:  # turned only while it is clear of the other gear's teeth
                        if abs(st["turn"]) >= PECK["max_turn"] and st["turn"] * st.get("dir", 1.0) > 0:
                            st["dir"] = -st.get("dir", 1.0)  # a tooth pitch and a half one way: back the other way
                        st["turn"] += st.get("dir", 1.0) * PECK["step"] * DT / (0.3 * PECK["period"])
                    turn = st["turn"]
                else:
                    turn = st.get("turn", 0.0) + (TWIST[0] * math.sin(2 * math.pi * TWIST[1] * tau) if name == "seat" and not seated and not peck else 0.0)
                tgt = np.eye(4)
                tgt[:3, :3] = R.from_euler("z", turn).as_matrix() @ st.get("orient", orient)
                want = site_now() - tgt[:3, :3] @ np.asarray(HANDLE_AIM)
                if peck and not st["in"]:
                    # up until the gear is PECK["lift"] above where it rested on the teeth, a turn, then down until it is
                    # PECK["in"] below that -- which it only gets to if the teeth pass. The gripper is moved by what the
                    # gear is short of, a few millimetres at most: blocked, it presses lightly and comes up again.
                    goal = st["u0"] + (PECK["lift"] if c < 0.6 else -1.5 * PECK["in"])
                    st["at"][2] = ee_pose()[2, 3] + float(np.clip(2.0 * (goal - underside()[2]), -PECK["press"], PECK["press"]))
                    tgt[:3, 3] = st["at"]
                elif name == "seat":
                    # Down at a steady rate from where the gripper took the post, whatever the gear does (following the
                    # post alone, the gripper drifts up and takes the gear with it), but never more than SEAT_PUSH below
                    # its place on the post: where the teeth block the gear the pads slip that far and no further.
                    # It turns about where it took the post, a fixed place: aimed at the post as that moves, the gripper
                    # and the gear it holds chase each other off the shaft.
                    if not seated:
                        st["at"][2] -= (SHAFT_TOP - ENGAGE_BELOW - SEAT_Z) * DT / (0.5 * T2["seat"])
                    # no lower than SEAT_PUSH below where it took the post, plus what the gear has gone DOWN since (never
                    # up: a gear the gripper has lifted must not raise the gripper further)
                    tgt[:3, 3] = (*st["at"][:2], max(st["at"][2], st["z0"] - SEAT_PUSH - max(0.0, st["u0"] - underside()[2])))
                elif name == "regrip":  # closing where the gripper is: still following the post, it would lift the gear as it takes it
                    if first:
                        st["at"] = ee_pose()[:3, 3].copy()
                    tgt[:3, 3] = st["at"]
                else:
                    tgt[:3, 3] = ee_pose()[:3, 3] + np.clip(2.0 * (want - ee_pose()[:3, 3]), -0.03, 0.03)
                W.target = tgt
            elif name in ("open", "drop"):
                if first:
                    st["jaw0"] = W.jaw_cmd
                W.jaw_cmd = st["jaw0"] + u * (cfg["open"] - st["jaw0"])
                st["up_from"] = ee_pose()[:3, 3].copy()
            else:
                tgt = np.eye(4)
                tgt[:3, :3] = st.get("orient", orient)
                tgt[:3, 3] = st["up_from"] + (0.0, 0.0, (LIFT + 0.05) * (u if name == "retreat" else 1.0))
                W.target = tgt

        rec = record_skill(skill2, s2)
        m = metrics(args.gear)
        clear = float(np.linalg.norm(ee_pose()[:3, 3] - site_now()))
        ok = m["success"] and opened() and clear > GRIP_REACH and (args.gear != "small" or metrics("medium")["success"])
        res[skill2] = ok
        print(f"[collect] ep {ep:3d} {skill2} ({args.gear}): {'OK  ' if ok else 'FAIL'} gear {m['dxy_m'] * 1000:.1f} mm off the shaft's axis, {m['dz_m'] * 1000:.1f} mm above its seat, "
              f"tilted {m['tilt_deg']:.1f} deg; gripper {clear * 1000:.0f} mm from the post, jaw {grip():.3f}; started {np.round((over - np.r_[SHAFT[:2], SHAFT_TOP]) * 1000).tolist()} mm from the shaft's top", flush=True)
        if not ok:
            print(f"[collect]        gear vs shaft as each phase began: {'; '.join(trace)}", flush=True)
        if "yaw0" in st:  # how far the two gears turned while the second was being seated
            dy = [math.degrees((b - a + math.pi) % (2 * math.pi) - math.pi) for a, b in zip(st["yaw0"], st["yaw1"])]
            print(f"[collect]        during seat: the gear turned {dy[0]:+.1f} deg, its neighbour {dy[1]:+.1f} deg; wrist {math.degrees(st.get('turn', 0.0)):+.1f} deg; teeth passed: {st.get('in')}", flush=True)
        save(skill2, rec, ok, ep, dict(gear_start=g0))
        return res

    for dname in (args.out, args.video):
        if dname:
            Path(dname).mkdir(parents=True, exist_ok=True)
    results = [run_episode(ep) for ep in range(args.episodes)]
    for skill in SKILLS:
        n = [r[skill] for r in results if skill in r]
        print(f"[collect] {skill} ({args.gear}): {sum(n)}/{len(n)} ok", flush=True)
    print("BUILD done")
except SystemExit:
    pass
except Exception:
    traceback.print_exc()
finally:
    simulation_app.close()
