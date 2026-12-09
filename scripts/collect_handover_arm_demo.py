"""Collect arm demonstrations for the four arm skills of AerialHandover (arm only, drones on mounts).

    soarm100_grasp_hammer   iris650_soarm100 (donor): take the hammer off the pick table and lift it
    arm2_grasp_hammer       uaquad600_gripper (receiver): take the hammer the donor holds out in the air
    soarm100_release        donor: open the jaw and back off once the receiver has the hammer
    gripper_release         receiver: bring the hammer over the tote and let it fall in

As in collect_arm_grasp_demo.py each drone is bolted to a kinematic mount that drifts the way a hovering
drone does, the arm starts in its home posture and a scripted expert drives the gripper centre with the
Cartesian controller; cameras, state, actions and file layout are the same, so export_arm_grasp_lerobot.py
reads the episodes. One episode runs the four skills in a row in the handover scene (warehouse bay, pick and
drop table, hammer, tote); the mounts move between skills and those stretches are not recorded. Each skill's
frames go to <out>/<skill>/epNNNN.npz, with the acting robot's joints, actions and two cameras.

The hammer is held by contact and friction alone: nothing is attached, and every contact is simulated (hammer
and grippers, each arm and its own airframe, the two robots, tables and tote). The drives have the robots' own
limits and the finger pads the friction given by --grip-friction; where the grasps are and why is in
scripts/handover_skill_robots.py. The donor's jaw closes across the handle next to the head; the receiver comes
up from below with its fingers pointing up and closes them across the handle next to the hammer's centre of
mass; over the tote it tips its gripper forward and opens it. A skill is saved only if it succeeded, and the
chain stops at the first skill that did not.

    python scripts/collect_handover_arm_demo.py --episodes 20 --depth --out outputs/handover_arm_demos/seed0
"""
import argparse
import math
import os
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--episodes", type=int, default=10)
p.add_argument("--out", default=None, help="directory for the episode files (omit: only report success)")
p.add_argument("--no-cameras", action="store_true")
p.add_argument("--image-size", type=int, nargs=2, default=[320, 240], metavar=("W", "H"))
p.add_argument("--jitter", type=float, default=0.01, help="size of each base's slow hover drift, m per axis (yaw: 1 deg per cm)")
p.add_argument("--action-noise", type=float, default=0.003, help="std of the noise added to the acting arm's targets, rad; redrawn at the recording rate")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--depth", action="store_true", help="also record each camera's depth image as <camera>_depth (0..DEPTH_MAX m -> 0..255)")
p.add_argument("--video", default=None, metavar="DIR", help="save every skill's camera views (side by side) as an mp4, failures too")
p.add_argument("--grip-friction", type=float, default=1.0, help="friction coefficient of the finger pads")
p.add_argument("--policy", nargs="+", default=[], metavar="SKILL=HOST:PORT",
               help="closed-loop test: these skills are run by a served policy (scripts/serve_lerobot_policy.py) instead of the "
                    "scripted expert, from the same observations as were recorded; the other skills stay scripted. Use --depth "
                    "if the policy was trained with depth images")
p.add_argument("--policy-extra", type=float, default=0.0, metavar="S", help="a policy gets this much longer than the expert, added to the skill's last phase")
p.add_argument("--gui", action="store_true")
args = p.parse_args()

from aetos_multiam import init_simulation_app  # noqa: E402

from handover_skill_robots import (DONOR_SITE, DROP_HEIGHT, DROP_LEAD, DRONE_STATE_NAMES, DT, EXCHANGE, GRIP_REACH, LIFT, PHASES,  # noqa: E402
                                   RECEIVER_SITE, RECORD_EVERY, ROBOT, SKILLS, TABLE_LEG, TABLE_SIZE, TABLE_Y, TABLE_Z, TASKS, camera_quat)

#: the gripper command that closes on the handle
CLOSE = {k: r["grip_close"] for k, r in ROBOT.items()}
simulation_app = init_simulation_app({"headless": not args.gui})
try:
    import torch
    from isaacsim.core.api.objects import FixedCuboid
    from isaacsim.core.api.simulation_context import SimulationContext
    from isaacsim.core.prims import RigidPrim as RigidPrimView
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation as R

    from aetos_multiam.controllers.arm import CartesianController, EndEffector, pose_error
    from aetos_multiam.objects import Hammer, ToteBox
    from aetos_multiam.robots.presets import get_preset
    from aetos_multiam.robots.robot_base import AerialManipulatorBase
    from aetos_multiam.scenes import WarehouseArena
    from aetos_multiam.tasks.manipulation_criteria import containment_metrics
    from aetos_multiam.tasks.scene_geometry import author_grip_friction, body_bounds_local, bounds_corners, configure_hammer_collision

    def T(pos, quat_wxyz=(1, 0, 0, 0)):
        m = np.eye(4)
        m[:3, :3] = R.from_quat(np.roll(np.asarray(quat_wxyz, float), -1)).as_matrix()
        m[:3, 3] = pos
        return m

    def Tz(pos, yaw):  # position + heading
        m = np.eye(4)
        m[:3, :3] = R.from_euler("z", yaw).as_matrix()
        m[:3, 3] = pos
        return m

    def yaw_of(m):
        return float(math.atan2(m[1, 0], m[0, 0]))

    def pq(m):  # 4x4 -> (pos, quat wxyz) float32 tensors, batch of one
        return (torch.tensor(m[:3, 3], dtype=torch.float32).reshape(1, 3),
                torch.tensor(np.roll(R.from_matrix(m[:3, :3]).as_quat(), 1), dtype=torch.float32).reshape(1, 4))

    def smooth(u):
        return u * u * (3 - 2 * u)

    sim = SimulationContext(
        stage_units_in_meters=1.0, physics_dt=DT, rendering_dt=DT, backend="torch",
        physics_prim_path="/World/PhysicsScene", device="cpu",
        sim_params={"use_gpu": False, "use_gpu_pipeline": False, "gravity": (0.0, 0.0, -9.81)},
    )
    stage = sim.stage
    WarehouseArena(floor_color=WarehouseArena.CONCRETE, gantry=False).spawn("/World")
    w, d, th = TABLE_SIZE
    for tag, cy in (("pick", -TABLE_Y), ("drop", TABLE_Y)):
        FixedCuboid(f"/World/{tag}_table_top", translation=(0.0, cy, TABLE_Z - th / 2.0), scale=np.array([w, d, th]), color=np.array((0.55, 0.58, 0.60)))
        for sx in (-1, 1):
            for sy in (-1, 1):
                FixedCuboid(f"/World/{tag}_table_leg_{sx + 1}{sy + 1}", color=np.array((0.18, 0.20, 0.22)),
                            translation=(sx * (w / 2.0 - TABLE_LEG), cy + sy * (d / 2.0 - TABLE_LEG), (TABLE_Z - th) / 2.0),
                            scale=np.array([TABLE_LEG, TABLE_LEG, TABLE_Z - th]))
    hammer = Hammer(name="hammer", yaw_deg=0.0)
    hammer.translation = hammer.resting_translation(0.0, -TABLE_Y, TABLE_Z)
    hammer.spawn("/World")
    # CPU PhysX has no SDF collision: the hammer as convex pieces, the tote as a fixed triangle mesh.
    configure_hammer_collision(stage, "/World/hammer", True)
    tote = ToteBox(name="tote", scale=1.0, yaw_deg=0.0, translation=(0.0, TABLE_Y, TABLE_Z + 0.002))
    tote.spawn("/World")
    tote_body = f"/World/tote/{tote.root_body_name}"
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(tote_body)).CreateKinematicEnabledAttr(True)
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/tote")):
        if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr().Set("none")
            for api in ("PhysxSDFMeshCollisionAPI",):
                if api in prim.GetAppliedSchemas():
                    prim.RemoveAppliedSchema(api)

    class Arm:
        """One aerial manipulator on its mount."""

        def __init__(self, key):
            self.key, self.cfg = key, ROBOT[key]
            self.am = AerialManipulatorBase(get_preset(self.cfg["preset"]), name=key)
            pos, yaw = self.cfg["park"]
            self.park = Tz(pos, yaw)
            self.root = self.am.spawn(translations=[pos])[0].GetPath().pathString
            # The drone hangs from a kinematic mount by a fixed joint kept outside the articulation
            # (see collect_arm_grasp_demo.py). Moving the mount moves the base.
            mount = UsdGeom.Xform.Define(stage, f"/World/mount_{key}")
            mount.AddTranslateOp().Set(Gf.Vec3d(*pos))
            UsdPhysics.RigidBodyAPI.Apply(mount.GetPrim()).CreateKinematicEnabledAttr(True)
            pin = UsdPhysics.FixedJoint.Define(stage, f"/World/pin_{key}")
            pin.CreateBody0Rel().SetTargets([f"/World/mount_{key}"])
            pin.CreateBody1Rel().SetTargets([f"{self.root}/base_link"])
            pin.CreateExcludeFromArticulationAttr(True)
            self.cams = {}
            if not args.no_cameras:
                from isaacsim.sensors.camera import Camera

                link_prim = [x for x in Usd.PrimRange(stage.GetPrimAtPath(self.root))
                             if x.GetName() == self.cfg["link"] and x.HasAPI(UsdPhysics.RigidBodyAPI)][0].GetPath().pathString
                for name, (parent, *c) in self.cfg["cameras"].items():
                    parent = link_prim if parent == "link" else f"{self.root}/base_link"
                    quat = camera_quat(self.cfg, name)
                    cam = UsdGeom.Camera.Define(stage, f"{parent}/{name}_cam")
                    cam.AddTranslateOp().Set(Gf.Vec3d(*c[0]))
                    cam.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in quat]))
                    cam.CreateFocalLengthAttr(12.0)
                    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
                    self.cams[name] = Camera(prim_path=f"{parent}/{name}_cam", resolution=tuple(args.image_size))

        def setup(self):  # after the simulation has started
            cfg = self.cfg
            self.view = self.am.drone._view
            self.mount = RigidPrimView(f"/World/mount_{self.key}", reset_xform_properties=False)
            self.mount.initialize()
            names = list(self.view._dof_names)
            self.arm_idx = torch.tensor([names.index(n) for n in cfg["arm"]])
            self.jaw_idx = torch.tensor([names.index(n) for n in cfg["gripper"]])
            self.jaw_sign = torch.tensor(list(cfg["gripper"].values()))
            self.all_idx = torch.cat([self.arm_idx, self.jaw_idx])
            self.n = len(cfg["arm"])
            for joint, (kp, kd) in cfg["gains"].items():
                self.view.set_gains(kps=torch.full((1, 1), kp), kds=torch.full((1, 1), kd), joint_indices=torch.tensor([names.index(joint)]))
            for joint, (kp, kd) in cfg.get("grip_gains", {}).items():
                ji = torch.tensor([names.index(joint)])
                self.view.set_gains(kps=torch.full((1, 1), kp), kds=torch.full((1, 1), kd), joint_indices=ji)
                if "grip_effort" in cfg:
                    self.view.set_max_efforts(torch.full((1, 1), cfg["grip_effort"]), joint_indices=ji)
            if "max_effort" in cfg:
                self.view.set_max_efforts(torch.full((1, len(self.all_idx)), cfg["max_effort"]), joint_indices=self.all_idx)
            self.ee = EndEffector(self.view, cfg["link"], self.arm_idx, cfg["point"])
            kp, kd = (g.reshape(-1)[self.all_idx].tolist() for g in self.view.get_gains())
            print(f"[collect] {self.key} drives ({', '.join([*cfg['arm'], *cfg['gripper']])}): kp {np.round(kp, 2).tolist()} kd {np.round(kd, 2).tolist()} "
                  f"max effort {np.round(self.view.get_max_efforts().reshape(-1)[self.all_idx].tolist(), 2).tolist()}", flush=True)
            self.lim = self.view.get_dof_limits().reshape(-1, self.view.num_dof, 2)[0][self.arm_idx]
            self.ctl = CartesianController(kp=8.0, kr=8.0, damping=0.02, position_first=True)
            self.q_home = torch.tensor([cfg["home"].get(n, 0.0) for n in cfg["arm"]], dtype=torch.float32)
            self.q_home = torch.minimum(torch.maximum(self.q_home, self.lim[:, 0]), self.lim[:, 1])
            self.q_carry = torch.tensor([(cfg["carry"] or cfg["home"]).get(n, 0.0) for n in cfg["arm"]], dtype=torch.float32)
            self.q_drop = torch.tensor([cfg.get("drop", cfg["home"]).get(n, 0.0) for n in cfg["arm"]], dtype=torch.float32)
            for c in self.cams.values():
                c.initialize()
                if args.depth:
                    c.add_distance_to_image_plane_to_frame()
            self.image_names = [*self.cams, *(f"{n}_depth" for n in self.cams if args.depth)]
            self.odom0 = []
            self.reset(self.park)

        def targets(self, q_arm, jaw):
            return torch.cat([torch.as_tensor(q_arm, dtype=torch.float32).reshape(-1), float(jaw) * self.jaw_sign]).reshape(1, 1, -1)

        def reset(self, base):  # put the robot at `base` in its home posture, gripper open
            self.base, self.base_now = base.copy(), base.copy()
            self.mount.set_world_poses(*pq(base))
            self.view.set_world_poses(*pq(base))
            self.view.set_velocities(torch.zeros(1, 1, 6))
            self.q_cmd, self.jaw_cmd, self.target, self.noise = self.q_home.reshape(1, -1).clone(), self.cfg["open"], None, torch.zeros(self.n)
            q0 = self.targets(self.q_cmd[0], self.jaw_cmd)
            self.view.set_joint_positions(q0, joint_indices=self.all_idx)
            self.view.set_joint_velocities(torch.zeros(1, 1, self.view.num_dof))
            self.view.set_joint_position_targets(q0, joint_indices=self.all_idx)

        def joints(self):  # arm joint positions and the gripper's one number
            q = self.view.get_joint_positions().reshape(-1, self.view.num_dof)[0]
            return torch.cat([q[self.arm_idx], (q[self.jaw_idx] * self.jaw_sign).mean(0, keepdim=True)])

        def grip(self):
            return float(self.joints()[self.n])

        def ee_pose(self):
            pos, quat = self.ee.pose()
            return T(pos[0].numpy(), quat[0].numpy())

        def drone_state(self):
            bp, bq = self.view.get_world_poses()
            vel = self.view.get_velocities().reshape(-1, 6)[0].numpy()
            rot = R.from_quat(np.roll(bq.reshape(4).numpy(), -1))
            pos, yaw = bp.reshape(3).numpy().astype(float), float(rot.as_euler("zyx")[0])
            if not self.odom0:
                self.odom0.extend([pos, yaw])
            dxyz = R.from_euler("z", -self.odom0[1]).apply(pos - self.odom0[0])
            dyaw = (yaw - self.odom0[1] + math.pi) % (2 * math.pi) - math.pi
            return np.array([*dxyz, dyaw, *rot.inv().apply(vel[:3]), rot.inv().apply(vel[3:])[2]], dtype=np.float32)

        def images(self):
            out = {n: c.get_rgba()[:, :, :3].copy() for n, c in self.cams.items()}
            if args.depth:
                for n, c in self.cams.items():
                    dep = np.nan_to_num(np.asarray(c.get_depth(), dtype=np.float32), nan=np.inf, posinf=np.inf)
                    out[f"{n}_depth"] = np.repeat((np.clip(dep / self.cfg["depth_max"][n], 0.0, 1.0) * 255).astype(np.uint8)[:, :, None], 3, axis=2)
            return out

    arms = {k: Arm(k) for k in ROBOT}
    hammer_body = f"/World/hammer/{hammer.root_body_name}"
    author_grip_friction(stage, [a.root for a in arms.values()], args.grip_friction,
                         decompose=[a.root for a in arms.values() if a.cfg.get("grip_decompose")])

    sim.reset()
    for a in arms.values():
        a.am.initialize(reset_rest_pose=False)
    sim.reset()  # the second reset re-solves the mounted arms' rest pose (robot_base.initialize)
    for a in arms.values():
        a.am.reattach()
        a.setup()
    hammer_view = RigidPrimView(hammer_body, reset_xform_properties=False)
    tote_view = RigidPrimView(tote_body, reset_xform_properties=False)
    hammer_view.initialize()
    tote_view.initialize()
    lo, hi = body_bounds_local(hammer_body)
    HAMMER_CORNERS, HAMMER_CENTRE = bounds_corners(lo, hi), (lo + hi) / 2
    tote_lo, tote_hi = body_bounds_local(tote_body)
    rng = np.random.default_rng(args.seed)

    def hammer_pose():
        hp, hq = hammer_view.get_world_poses()
        return T(hp[0].numpy(), hq[0].numpy())

    def tote_pose():
        tp, tq = tote_view.get_world_poses()
        return T(tp[0].numpy(), tq[0].numpy())

    class World:
        t = 0.0
        k = 0
        drift = {}
        rec = None  # (arm, phase index, dict of lists) while a skill is recorded
        watch = None  # (arm, site, what is going on) whose hold on the hammer is watched; reported when lost
        policy = None  # the connection to the policy that runs the skill being recorded, if one does

    def tick(render=False):
        World.t += DT
        for key, a in arms.items():
            amp, freq, ph = World.drift[key]
            dr = (amp * np.sin(2 * np.pi * freq * World.t + ph)).sum(0)
            a.base_now = a.base @ Tz(dr[:3], dr[3])
            bp, bq = pq(a.base_now)
            a.mount._physics_view.set_kinematic_targets(torch.cat([bp, bq[:, 1:], bq[:, :1]], -1), torch.tensor([0]))
            pol = World.policy if World.rec is not None and World.rec[0] is a else None
            if pol is not None:  # the policy's joint targets, a new one at the recording rate
                if World.k % RECORD_EVERY == 0:
                    pol.send({"state": a.joints().tolist() + [float(v) for v in a.drone_state()], "shape": (args.image_size[1], args.image_size[0]),
                              **{n: np.ascontiguousarray(im).tobytes() for n, im in a.images().items()}})
                    a.pol_cmd = torch.tensor(pol.recv()[:a.n + 1], dtype=torch.float32)
                a.q_cmd, a.jaw_cmd = a.pol_cmd[:a.n].reshape(1, -1).clone(), float(a.pol_cmd[a.n])
            elif a.target is not None:
                pos, quat = a.ee.pose()
                e_p, e_r = pose_error(*pq(a.target), pos, quat)
                q_now = a.view.get_joint_positions().reshape(-1, a.view.num_dof)[:, a.arm_idx]
                a.q_cmd = a.ctl.step(a.ee.jacobian(), e_p, e_r, q_now, a.q_cmd, a.lim[:, 0], a.lim[:, 1], DT)
            clean = torch.cat([a.q_cmd[0], torch.tensor([a.jaw_cmd])])
            sent = clean.clone()
            recording = World.rec is not None and World.rec[0] is a
            if recording and pol is None:
                if World.k % RECORD_EVERY == 0:
                    a.noise[:] = args.action_noise * torch.randn(a.n)
                sent[:a.n] += a.noise
            a.view.set_joint_position_targets(a.targets(sent[:a.n], sent[a.n]), joint_indices=a.all_idx)
            if recording and World.k % RECORD_EVERY == 0:
                _, phase, rec = World.rec
                for n, im in a.images().items():
                    rec[f"image_{n}"].append(im)
                for name, v in (("q", a.joints().numpy()), ("drone_state", a.drone_state()), ("action", clean.numpy()), ("action_executed", sent.numpy()),
                                ("phase", phase), ("base_pose", a.base_now), ("hammer_pose", hammer_pose()), ("ee_pose", a.ee_pose()),
                                ("ee_target", a.target if a.target is not None else a.ee_pose())):
                    rec[name].append(np.asarray(v, dtype=np.float32 if name != "phase" else np.int64))
        sim.step(render=render or args.gui)
        World.k += 1
        if World.watch is not None:
            a, site, what = World.watch
            d = float(np.linalg.norm(a.ee_pose()[:3, 3] - (hammer_pose() @ T(site))[:3, 3]))
            if d > GRIP_REACH:
                print(f"[collect] the hammer left the {a.key}'s gripper ({d * 1000:.0f} mm from its site) during: {what}; grip {a.grip():.4f}", flush=True)
                World.watch = None

    def transit(moves, seconds):  # {arm: (new base, arm posture)}: move the mounts and arms there, unrecorded
        # from where the joints ARE: a Cartesian target the arm could not reach (the hammer held by both robots)
        # leaves the command wound up well away from them, and the arm would jump
        start = {a: (a.base.copy(), a.joints()[:a.n].reshape(1, -1).clone()) for a in moves}
        n = int(seconds / DT)
        for j in range(n):
            u = smooth((j + 1) / n)
            for a, (goal, posture) in moves.items():
                b0, q0 = start[a]
                dyaw = (yaw_of(goal) - yaw_of(b0) + math.pi) % (2 * math.pi) - math.pi
                a.base = Tz(b0[:3, 3] + u * (goal[:3, 3] - b0[:3, 3]), yaw_of(b0) + u * dyaw)
                a.target = None
                a.q_cmd = q0 + min(1.0, 2.0 * (j + 1) / n) * (posture.reshape(1, -1) - q0)
            tick()
        for j in range(50):
            tick()

    renders = lambda: bool((args.out or args.video or args.policy) and not args.no_cameras)
    policies = {}
    for spec in args.policy:
        from multiprocessing.connection import Client

        skill, addr = spec.split("=")
        host, port = addr.split(":")
        assert skill in SKILLS, f"--policy: {skill} is not one of {SKILLS}"
        policies[skill] = Client((host, int(port)))

    def record_skill(skill, a, script):
        """Run `script(phase name, u in (0,1], first step of the phase)` over the skill's phases, recording arm `a`."""
        a.odom0.clear()
        rec = {key: [] for key in ("q", "action", "action_executed", "phase", "drone_state", "base_pose", "hammer_pose", "ee_pose", "ee_target",
                                   *(f"image_{n}" for n in a.image_names))}
        for _ in range(12 if renders() else 0):  # the renderer is a few frames behind: the first frame read must show this place
            tick(render=True)
        notes = []
        World.policy = policies.get(skill)
        if World.policy is not None:
            World.policy.send("reset")
            a.pol_cmd = torch.cat([a.q_cmd[0], torch.tensor([a.jaw_cmd])])  # held until the first observation is taken
        for phase, (name, seconds) in enumerate(PHASES[skill]):
            World.rec = (a, phase, rec)
            n = int((seconds + (args.policy_extra if World.policy is not None and phase == len(PHASES[skill]) - 1 else 0.0)) / DT)
            for j in range(n):
                script(name, smooth((j + 1) / n), j == 0)
                tick(render=renders() and (World.k + 1) % RECORD_EVERY == 0)
            script(name, None, False)  # the phase is over
            if a.target is not None:
                miss = np.linalg.inv(a.target) @ a.ee_pose()
                notes.append(f"{name} {np.linalg.norm(miss[:3, 3]) * 1000:.0f} mm/{np.degrees(np.linalg.norm(R.from_matrix(miss[:3, :3]).as_rotvec())):.0f} deg")
        World.rec = World.policy = None
        return rec, notes

    def save(skill, a, rec, ok, ep, extra):
        if args.video and a.cams:
            import subprocess

            import imageio_ffmpeg
            frames = [np.hstack([rec[f"image_{n}"][j] for n in a.image_names]) for j in range(len(rec["q"]))]
            out = Path(args.video) / skill
            out.mkdir(parents=True, exist_ok=True)
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{frames[0].shape[1]}x{frames[0].shape[0]}", "-r", str(round(1 / (DT * RECORD_EVERY))), "-i", "-",
                            "-pix_fmt", "yuv420p", str(out / f"ep{ep:04d}_{'ok' if ok else 'fail'}.mp4")],
                           input=b"".join(np.ascontiguousarray(x).tobytes() for x in frames), check=True)
        if args.video and skill in policies:  # a policy's attempt, failed or not: what it did, without the images
            np.savez_compressed(Path(args.video) / skill / f"ep{ep:04d}_{'ok' if ok else 'fail'}.npz", fps=1.0 / (DT * RECORD_EVERY),
                                **{key: np.stack(v) for key, v in rec.items() if v and not key.startswith("image_")})
        if args.out and ok:  # failed attempts are not demonstrations
            out = Path(args.out) / skill
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"ep{ep:04d}.npz", **{key: np.stack(v) for key, v in rec.items() if v}, success=True,
                                phase_names=np.array([n for n, _ in PHASES[skill]]), fps=1.0 / (DT * RECORD_EVERY), skill=skill,
                                drone_state_names=np.array(DRONE_STATE_NAMES), joint_names=np.array([*a.cfg["arm"], next(iter(a.cfg["gripper"]))]),
                                robot=a.cfg["preset"], **extra)

    # Home-posture gripper centre in each robot's base frame, and the hammer's rest pose on the table.
    World.drift = {k: (np.zeros((2, 4)), np.ones((2, 4)), np.zeros((2, 4))) for k in arms}
    for _ in range(100):
        tick()
    HOME = {k: np.linalg.inv(a.base_now) @ a.ee_pose() for k, a in arms.items()}
    REST = hammer_pose()
    transit({a: (a.base, a.q_carry) for a in arms.values()}, 1.5)
    CARRY = {k: np.linalg.inv(a.base_now) @ a.ee_pose() for k, a in arms.items()}  # the same in the carrying posture
    receiver = arms["receiver"]
    transit({receiver: (receiver.base, receiver.q_drop)}, 1.5)
    DROP = np.linalg.inv(receiver.base_now) @ receiver.ee_pose()  # the receiver's gripper in its drop posture
    print(f"[collect] receiver's dropping gripper centre in the base frame {np.round(DROP[:3, 3], 3)}, fingers {np.round(-DROP[:3, 2], 2)}; "
          f"joints reached {np.round(receiver.joints().numpy(), 2)} of {np.round(receiver.q_drop.numpy(), 2)}", flush=True)
    transit({receiver: (receiver.base, receiver.q_home)}, 1.5)
    print(f"[collect] carrying gripper centre in the base frame: donor {np.round(CARRY['donor'][:3, 3], 3)}, receiver {np.round(CARRY['receiver'][:3, 3], 3)}", flush=True)
    for k, m in HOME.items():
        print(f"[collect] {k}: home gripper centre in the base frame {np.round(m[:3, 3], 3)}, joints {np.round(arms[k].joints().numpy(), 3)}", flush=True)
    print(f"[collect] hammer rests at {np.round(REST[:3, 3], 3)}, yaw {math.degrees(yaw_of(REST)):.1f} deg; tote interior {np.round(tote_lo, 3)} .. {np.round(tote_hi, 3)}", flush=True)
    donor, receiver = arms["donor"], arms["receiver"]
    for a in arms.values():  # how far each airframe (everything but the arm) reaches below and around its base
        pts = []
        for body in Usd.PrimRange(stage.GetPrimAtPath(a.root)):
            if body.HasAPI(UsdPhysics.RigidBodyAPI) and not any(k in body.GetName().lower() for k in ("arm_", "manipul", "ee_link", "gripper", "jaw", "shoulder", "elbow", "wrist", "upper", "lower")):
                for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                    if prim.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(prim).GetPointsAttr().Get():
                        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        pts.extend(tuple(m.Transform(x)) for x in UsdGeom.Mesh(prim).GetPointsAttr().Get())
        e = (np.linalg.inv(a.base_now) @ np.c_[np.asarray(pts, float), np.ones(len(pts))].T).T[:, :3]
        print(f"[collect] {a.key} airframe in its base frame: {np.round(e.min(0), 3).tolist()} .. {np.round(e.max(0), 3).tolist()}", flush=True)
    for _ in range(0 if args.no_cameras else 10):  # the cameras return nothing until they have rendered a few frames
        sim.render()

    def opened(a):
        return abs(a.grip() - a.cfg["open"]) < a.cfg["grip_tol"]

    def grips(a, site):  # the hammer is between a's fingers, which have stalled on it
        return not opened(a) and a.grip() > a.cfg.get("grip_held", -1e9) and float(np.linalg.norm(a.ee_pose()[:3, 3] - (hammer_pose() @ T(site))[:3, 3])) < GRIP_REACH

    def run_episode(ep):
        res = {}
        World.watch = None
        hammer_view.enable_gravities()
        hyaw = math.radians(rng.uniform(-15, 15))
        h0 = Tz((rng.uniform(-0.05, 0.05), -TABLE_Y + rng.uniform(-0.05, 0.05), REST[2, 3]), hyaw) @ T((0, 0, 0), np.roll(R.from_matrix(REST[:3, :3]).as_quat(), 1))
        hammer_view.set_world_poses(*pq(h0))
        hammer_view.set_velocities(torch.zeros(1, 6))
        scale = np.array([1, 1, 1, math.radians(100)]) * args.jitter
        World.drift = {k: (rng.normal(size=(2, 4)) * scale, rng.uniform(0.1, 0.6, (2, 4)), rng.uniform(0, 2 * np.pi, (2, 4))) for k in arms}

        def start_base(key, site, hyaw_now, back, turn):
            """A base from which the home-posture gripper centre is `back` (hammer frame) from the site, give or take."""
            yaw = hyaw_now + turn + math.radians(rng.uniform(-10, 10))
            want = site + R.from_euler("z", hyaw_now).apply(back) + rng.uniform(-1, 1, 3) * ROBOT[key]["spread"]
            return Tz(want - R.from_euler("z", yaw).apply(HOME[key][:3, 3]), yaw), yaw

        # --- soarm100_grasp_hammer: from above, the jaw closing across the handle ---
        site = (h0 @ T(DONOR_SITE))[:3, 3]
        base, _ = start_base("donor", site, hyaw, (0.0, 0.0, donor.cfg["start_back"]), 0.0)
        donor.reset(base)
        receiver.reset(receiver.park)
        for _ in range(50):
            tick()
        z0 = hammer_pose()[2, 3]
        grasp = Tz(site, hyaw) @ T((0, 0, 0), np.roll(R.from_matrix(HOME["donor"][:3, :3]).as_quat(), 1))
        site = site - grasp[:3, :3] @ np.asarray(donor.cfg["grip_aim"])  # the gripper centre goes where the site is at grip_aim in its frame
        grasp[:3, 3] = site
        st = {}

        def s1(name, u, first):
            if first and name == "reach":
                st["start"] = donor.ee_pose()[:3, 3].copy()
            if first and name == "lift":
                st["from"] = donor.ee_pose()[:3, 3].copy()
            if name == "close" and u is None:  # the jaw has had its time to close: taken, or missed
                st["miss"] = float(np.linalg.norm(donor.ee_pose()[:3, 3] - (hammer_pose() @ T(DONOR_SITE))[:3, 3]))
            if u is None:
                return
            tgt = grasp.copy()
            pre = site + (0.0, 0.0, donor.cfg["retreat"])
            if name == "reach":
                tgt[:3, 3] = st["start"] + u * (pre - st["start"])
            elif name == "approach":
                tgt[:3, 3] = pre + u * (site - pre)
            elif name == "close":
                donor.jaw_cmd = donor.cfg["open"] + min(1.0, u / 0.7) * (CLOSE["donor"] - donor.cfg["open"])  # the jaw lags: done early
            else:
                tgt[:3, 3] = st["from"] + (0.0, 0.0, LIFT * (u if name == "lift" else 1.0))
            donor.target = tgt

        rec, notes = record_skill(SKILLS[0], donor, s1)
        lifted = hammer_pose()[2, 3] - z0
        ok = grips(donor, DONOR_SITE) and lifted > 0.5 * LIFT
        res[SKILLS[0]] = ok
        print(f"[collect] ep {ep:3d} {SKILLS[0]}: {'OK  ' if ok else 'FAIL'} gripper centre {st['miss'] * 1000:.1f} mm from the site at closing, "
              f"jaw {donor.grip():.3f}, lifted {lifted * 1000:.0f} mm; off target: {', '.join(notes)}", flush=True)
        save(SKILLS[0], donor, rec, ok, ep, dict(hammer_start=h0))
        st.pop("let_go", None)
        if not ok:
            return res

        # --- the donor carries the hammer to the exchange point; the receiver comes to meet it ---
        World.watch = (donor, DONOR_SITE, "carry to the exchange point")
        yaw_e = math.radians(rng.uniform(-10, 10))
        e = np.asarray(EXCHANGE) + np.r_[rng.uniform(-0.05, 0.05, 2), rng.uniform(-0.05, 0.05)]
        transit({donor: (Tz(e - R.from_euler("z", yaw_e).apply(CARRY["donor"][:3, 3]), yaw_e), donor.q_carry)}, 4.0)
        h = hammer_pose()
        base, _ = start_base("receiver", (h @ T(RECEIVER_SITE))[:3, 3], yaw_of(h), (0.0, 0.0, -receiver.cfg["start_back"]), math.pi)
        if World.watch:
            World.watch = (donor, DONOR_SITE, "the receiver's approach flight")
        transit({receiver: (base, receiver.q_home)}, 4.0)
        if World.watch:
            World.watch = (donor, DONOR_SITE, "the receiver's take")

        # --- arm2_grasp_hammer: from below, the fingers up on either side of the handle, the hammer drifting with the donor ---
        def s2(name, u, first):
            h = hammer_pose()
            site = (h @ T(RECEIVER_SITE))[:3, 3]
            if first and name == "reach":
                st["start"] = receiver.ee_pose()[:3, 3] - site
            if name in ("close", "hold") and not st.get("taken") and (u is None or name == "hold"):
                # the fingers lag their command: taken once they have closed, up to the end of the hold
                st["miss"] = float(np.linalg.norm(receiver.ee_pose()[:3, 3] - site))
                # both grippers on the handle, judged when the hold is over
                st["taken"] = u is None and name == "hold" and grips(receiver, RECEIVER_SITE) and grips(donor, DONOR_SITE)
            if u is None:
                return
            pre = np.array((0.0, 0.0, -receiver.cfg["retreat"]))
            tgt = Tz(site, yaw_of(h) + math.pi) @ T((0, 0, 0), np.roll(R.from_matrix(HOME["receiver"][:3, :3]).as_quat(), 1))
            if name == "reach":
                tgt[:3, 3] = site + st["start"] + u * (pre - st["start"])
            elif name == "approach":
                tgt[:3, 3] = site + (1 - u) * pre
            elif name == "close":
                receiver.jaw_cmd = receiver.cfg["open"] + min(1.0, u / 0.7) * (CLOSE["receiver"] - receiver.cfg["open"])
            if name == "hold":  # both robots hold the hammer now: the arm keeps its joints, it does not chase the site
                if first:
                    receiver.q_cmd = receiver.joints()[:receiver.n].reshape(1, -1).clone()
                tgt = None
            receiver.target = tgt

        st.pop("taken", None)
        rec, notes = record_skill(SKILLS[1], receiver, s2)
        ok = bool(st.get("taken"))
        res[SKILLS[1]] = ok
        print(f"[collect] ep {ep:3d} {SKILLS[1]}: {'OK  ' if ok else 'FAIL'} gripper centre {st['miss'] * 1000:.1f} mm from the site at closing, "
              f"fingers {receiver.grip():.4f}; off target: {', '.join(notes)}", flush=True)
        save(SKILLS[1], receiver, rec, ok, ep, {})
        if not ok:
            return res

        # --- soarm100_release: open the jaw, then straight up off the handle ---
        World.watch = (receiver, RECEIVER_SITE, "the donor's release")
        receiver.target = None  # the receiver keeps its joints where they are

        def s3(name, u, first):  # relative to the handle, which now moves with the receiver
            site = (hammer_pose() @ T(DONOR_SITE))[:3, 3]
            if first and name == "open":
                st["pose"] = donor.ee_pose()
                st["off"] = st["pose"][:3, 3] - site
            if u is None:
                return
            tgt = st["pose"].copy()
            tgt[:3, 3] = site + st["off"]
            if name == "open":
                donor.jaw_cmd = CLOSE["donor"] + u * (donor.cfg["open"] - CLOSE["donor"])
            else:
                # the fixed finger's tip is under the handle: sideways off it first (away from the jaw), then up
                v = u if name == "retreat" else 1.0
                tgt[:3, 3] += st["pose"][:3, :3] @ np.asarray(donor.cfg["grip_unhook"]) * min(1.0, v / 0.4) + (0.0, 0.0, LIFT * max(0.0, (v - 0.4) / 0.6))
            donor.target = tgt

        rec, notes = record_skill(SKILLS[2], donor, s3)
        away = float(np.linalg.norm(donor.ee_pose()[:3, 3] - (hammer_pose() @ T(DONOR_SITE))[:3, 3]))
        ok = opened(donor) and away > 0.5 * LIFT and grips(receiver, RECEIVER_SITE)
        res[SKILLS[2]] = ok
        print(f"[collect] ep {ep:3d} {SKILLS[2]}: {'OK  ' if ok else 'FAIL'} jaw {donor.grip():.3f}, gripper centre {away * 1000:.0f} mm from the handle; "
              f"off target: {', '.join(notes)}", flush=True)
        save(SKILLS[2], donor, rec, ok, ep, {})
        if not ok:
            return res

        # --- the donor leaves; the receiver carries the hammer over the tote ---
        if World.watch:
            World.watch = (receiver, RECEIVER_SITE, "the donor leaving")
        transit({donor: (donor.park, donor.q_home)}, 3.0)
        if World.watch:
            World.watch = (receiver, RECEIVER_SITE, "carry to the tote")
        tt = tote_pose()
        tote_c = (tt @ T(((tote_lo[0] + tote_hi[0]) / 2, (tote_lo[1] + tote_hi[1]) / 2, tote_hi[2])))[:3, 3]
        yaw_t = math.pi + math.radians(rng.uniform(-10, 10))
        # the base from which the gripper, in the drop posture, is over the tote
        want = tote_c + (0.0, 0.0, DROP_HEIGHT) + R.from_euler("z", yaw_t).apply((DROP_LEAD, 0.0, 0.0))
        drop_base = Tz(want + np.r_[rng.uniform(-0.04, 0.04, 2), rng.uniform(-0.03, 0.03)] - R.from_euler("z", yaw_t).apply(DROP[:3, 3]), yaw_t)
        transit({receiver: (drop_base, receiver.q_carry)}, 4.0)

        if World.watch:
            World.watch = (receiver, RECEIVER_SITE, "aligning over the tote")
        # --- gripper_release: tip the gripper forward over the tote (the hammer swings head down), open ---
        from scipy.spatial.transform import Slerp
        goal = Tz(want, yaw_t) @ T((0, 0, 0), np.roll(R.from_matrix(DROP[:3, :3]).as_quat(), 1))

        def s4(name, u, first):
            if first and name == "align":
                st["pose"], st["miss"] = receiver.ee_pose(), float("nan")
                st["turn"] = Slerp([0.0, 1.0], R.from_matrix(np.stack([st["pose"][:3, :3], goal[:3, :3]])))
            if "let_go" not in st and name != "align" and opened(receiver):  # the fingers lag their command
                st["miss"], st["let_go"] = float(np.linalg.norm((receiver.ee_pose()[:3, 3] - want)[:2])), hammer_pose() @ T(HAMMER_CENTRE)
            if u is None:
                return
            tgt = goal.copy()
            if name == "align":
                tgt[:3, 3] = st["pose"][:3, 3] + u * (goal[:3, 3] - st["pose"][:3, 3])
                tgt[:3, :3] = st["turn"](u).as_matrix()
            if name == "open":  # at once: fingers that open slowly let the hammer turn about them as their squeeze fades
                World.watch = None
                receiver.jaw_cmd = receiver.cfg["open"]
            receiver.target = tgt

        rec, notes = record_skill(SKILLS[3], receiver, s4)
        receiver.target = None
        for _ in range(int(3.0 / DT)):  # let the hammer land and settle
            tick()
        h = hammer_pose()
        m = containment_metrics((h @ np.c_[HAMMER_CORNERS, np.ones(8)].T).T[:, :3], (tt @ T(((tote_lo[0] + tote_hi[0]) / 2, (tote_lo[1] + tote_hi[1]) / 2, 0.0)))[:3, 3],
                                np.roll(R.from_matrix(tt[:3, :3]).as_quat(), 1), (tote_hi[:2] - tote_lo[:2]) / 2 - 0.02, tote_lo[2] + 0.005, tote_hi[2],
                                hammer_view.get_velocities().reshape(-1, 6)[0].numpy(), False, whole=False)
        ok = bool(m["success"])
        res[SKILLS[3]] = ok
        if "let_go" in st:  # how far the hammer's centre moved from where it was let go, in the hammer's frame then
            moved = np.linalg.inv(st.pop("let_go")) @ np.r_[(h @ T(HAMMER_CENTRE))[:3, 3], 1.0]
            print(f"[collect] ep {ep:3d} hammer centre landed {np.round(moved[:2], 3)} m (along the handle, across) from under where it was let go", flush=True)
        print(f"[collect] ep {ep:3d} {SKILLS[3]}: {'OK  ' if ok else 'FAIL'} gripper {st['miss'] * 1000:.1f} mm from the drop point at opening, fingers {receiver.grip():.4f}, "
              f"landed x {m['min_xyz'][0]:.3f}..{m['max_xyz'][0]:.3f} y {m['min_xyz'][1]:.3f}..{m['max_xyz'][1]:.3f} z {m['min_xyz'][2]:.3f}..{m['max_xyz'][2]:.3f} "
              f"(tote frame), speed {m['linear_speed']:.3f} m/s; off target: {', '.join(notes)}", flush=True)
        save(SKILLS[3], receiver, rec, ok, ep, dict(landing=np.array([m["min_xyz"], m["max_xyz"]])))
        return res

    results = []
    for ep in range(args.episodes):
        results.append(run_episode(ep))
    print("[collect] " + "; ".join(f"{s} {sum(r.get(s, False) for r in results)}/{sum(s in r for r in results)}" for s in SKILLS)
          + f" (succeeded / attempted, {len(results)} episodes; jitter {args.jitter * 100:.1f} cm, action noise {args.action_noise} rad)", flush=True)
    while args.gui and simulation_app.is_running():
        sim.render()
    print("BUILD done")
except Exception:
    traceback.print_exc()
finally:
    simulation_app.close()
