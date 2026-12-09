"""Execute a planner's program (scripts/plan_task_vlm.py -> program.json) in AerialHandover with learned skills.

    # one arm-policy server per learned arm skill (lerobot environment):
    for s in soarm100_grasp_hammer:6010 arm2_grasp_hammer:6011 soarm100_release:6012 gripper_release:6013; do
        python scripts/serve_lerobot_policy.py outputs/train/AerialHandover_arm_skills/act_${s%:*}/checkpoints/last/pretrained_model --port ${s#*:} &
    done
    # the executor (Isaac Sim environment):
    python scripts/run_handover_program.py --scene <ep>/scene.json --program <ep>/qwen/program.json \
        --arm-policy pick=localhost:6010 take=localhost:6011 release=localhost:6012 drop=localhost:6013 --video <ep>/qwen/run.mp4

Both drones fly freely and the arms' dynamics act on the airframes (no ``freeze_arm_dynamics``).

* drone: each robot's world-model-trained CTBR policy (scripts/train_aerial_waypoint_wm.py), given the reference
  point of its current subtask: moving along the segment for goto, fixed for hover and while it waits.
* arm: pick / take / release / drop run that skill's ACT policy at 25 Hz from the robot's own cameras; stow and
  carry move the arm to a fixed posture, hold keeps the last joint targets.
* a named site becomes a base pose when its subtask starts, from where the robot's gripper and the hammer are
  then (aetos_multiam/planning/handover.py: site_goal). A goto whose arm posture changes first lets the arm
  get there while the drone hovers.
* the hammer is held by contact and friction alone, as in the arm skills' demonstrations
  (scripts/collect_handover_arm_demo.py): nothing is attached to anything and no force is added. Every contact is
  simulated: hammer and grippers, the arms and their own airframes, the two robots, tables and tote. The drives
  have the robots' own limits (scripts/handover_skill_robots.py).

Writes <video>, and next to it run.json (per-subtask outcome, tracking errors, where the hammer ended up),
run.npz (time series) and one mp4 per learned skill with the acting robot's two camera views.
"""
import argparse
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMNI_DRONES_HYDRA_SEARCHPATH", str(REPO / "cfg"))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--scene", required=True)
p.add_argument("--program", required=True)
p.add_argument("--arm-policy", nargs="+", default=[], metavar="SKILL=HOST:PORT",
               help="a scripts/serve_lerobot_policy.py server per learned arm skill (pick, take, release, drop); "
                    "the run stops at the first skill without one")
p.add_argument("--grip-friction", type=float, default=1.0, help="friction coefficient of the finger pads")
p.add_argument("--grip-reach", type=float, default=0.05, help="m: the hammer is in a gripper when its grasp site is this close to the gripper centre")
p.add_argument("--stop-after", default=None, help="subtask id: end the run when it has finished")
p.add_argument("--retries", type=int, default=2, help="pick / take: after a miss the arm opens, stows and the policy runs again, this many times")
p.add_argument("--restow-seconds", type=float, default=2.5)
p.add_argument("--skill-margin", type=float, default=0.5, help="s a learned skill runs beyond its demonstrations' length")
p.add_argument("--skill-extra", type=float, default=3.0, help="s more a pick / take may run while its fingers are still closing")
p.add_argument("--timeout", type=float, default=6.0, help="seconds a subtask may overrun its nominal time before the run aborts")
p.add_argument("--settle", type=float, default=3.0, help="seconds simulated after the last subtask, for the hammer to come to rest")
p.add_argument("--yield-tau", type=float, default=0.0, metavar="S",
               help="while both grippers hold the hammer, the taking robot's position reference follows where it is, with this "
                    "time constant (0: it keeps tracking its fixed hover point, as stiff as in free flight)")
p.add_argument("--take-dwell", type=float, default=0.0, metavar="S",
               help="a take ends as soon as both grippers hold the hammer and the taker's fingers have been against it this long "
                    "(0: when the skill's time is up)")
p.add_argument("--video", default=None)
p.add_argument("--drone-policy", nargs="+", default=[], metavar="PRESET=ACTOR.pt", help="a flight policy other than the default for that robot")
p.add_argument("--frames", default=None, metavar="DIR",
               help="instead of a video: PNG frames of the whole run from the one fixed camera, named by simulated time "
                    "(t0012.50.png), for cut-outs; run.json / run.npz go there too")
p.add_argument("--frames-every", type=float, default=0.5, help="s of simulated time between two frames")
p.add_argument("--frames-size", type=int, nargs=2, default=[3840, 2160])
p.add_argument("--frames-transparent", action="store_true",
               help="with --frames: RGBA frames of the robots and what they handle alone; everything else is hidden while a "
                    "frame is taken and shown again afterwards, so the robots' own cameras see the scene as in any other run")
p.add_argument("--frames-keep", nargs="*", default=[], metavar="PRIM", help="with --frames-transparent: further prims of the env "
               "that stay in the picture, by name")
p.add_argument("--frames-settle", type=int, default=8, help="renders after the background changes, before a transparent frame is taken")
p.add_argument("--video-every", type=int, default=4, help="control steps per video frame")
p.add_argument("--image-size", type=int, nargs=2, default=[320, 240])
args = p.parse_args()

from handover_skill_robots import DONOR_SITE, LIFT, RECEIVER_SITE, ROBOT, TASKS, camera_quat  # noqa: E402

ROLE = {"iris650_soarm100": "donor", "uaquad600_gripper": "receiver"}
DRONE_POLICY = {"iris650_soarm100": "outputs/iris650_soarm100_AerialWaypointTrack/wm_noarm_handover/actor.pt",
                "uaquad600_gripper": "outputs/uaquad600_gripper_AerialWaypointTrack/wm_noarm/actor.pt"}
#: plan arm skill -> the ACT policy trained for it (scripts/collect_handover_arm_demo.py: SKILLS)
ACT_SKILL = {"pick": "soarm100_grasp_hammer", "take": "arm2_grasp_hammer", "release": "soarm100_release", "drop": "gripper_release"}
SITE_OF = {"pick": DONOR_SITE, "take": RECEIVER_SITE}
POSTURE_RATE = 0.6  # rad/s, stow / carry

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=[
        "task=AerialHandover", "headless=true", "++task.env.num_envs=1", "++task.env.max_episode_length=1000000",
        "++task.sim.dt=0.004", "++task.sim.substeps=4", "++task.drone_action=ctbr",
        "++task.scripted_kinematic_grasp=false", "++task.demo_hammer_convex_decomposition=true", f"++task.grip_friction={args.grip_friction}"])
OmegaConf.resolve(cfg)
OmegaConf.set_struct(cfg, False)
app = init_simulation_app(cfg)

try:
    import numpy as np
    import torch
    from torch import nn
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation as R

    from omni_drones.utils.torch import euler_to_quaternion, quat_rotate_inverse, quaternion_to_rotation_matrix
    from aetos_multiam.environments import make as make_env
    from aetos_multiam.environments.single.aerial_waypoint_track import (
        ARM_LOOKAHEAD, EXO_DIM, LOOKAHEAD, S_POS, S_RATE, S_ROT, S_VEL, STATE_DIM, X_REF_POS, X_REF_VEL, FlightPolicy)
    from aetos_multiam.planning.handover import GRIPPER
    from aetos_multiam.planning.handover import SETTLE_S, SKILL_S, POSTURE_S, move_seconds, quintic, rz, site_goal, wrap
    from aetos_multiam.tasks.manipulation_criteria import containment_metrics

    scene = json.loads(Path(args.scene).read_text())
    program = json.loads(Path(args.program).read_text())
    subtasks = {e["id"]: e for e in program["subtasks"]}
    robots = program["robots"]
    assert robots == [f"am_{i}" for i in range(len(robots))], robots
    servers = dict(x.split("=") for x in args.arm_policy)

    env = make_env("AerialHandover", cfg, headless=True)
    td = env.reset()
    dev, origin = env.device, env.envs_positions[0]
    origin_np = origin.cpu().numpy()
    dt = float(env.sim.get_physics_dt()) * env.substeps
    stage = env.sim.stage if hasattr(env.sim, "stage") else __import__("omni.usd").usd.get_context().get_stage()
    hammer_view, tote_view = env.hammer._view, env.tote._view
    HAMMER_CORNERS = np.asarray(env.hammer_local_corners, float)
    HAMMER_CENTRE = (HAMMER_CORNERS.min(0) + HAMMER_CORNERS.max(0)) / 2
    tote_lo, tote_hi = (np.asarray(v, float) for v in env.tote_local_bounds)
    G = 9.81

    def T(pos, quat_wxyz):
        m = np.eye(4)
        m[:3, :3] = R.from_quat(np.roll(np.asarray(quat_wxyz, float), -1)).as_matrix()
        m[:3, 3] = pos
        return m

    def view_pose(view):  # 4x4, relative to the env origin
        pos, quat = view.get_world_poses()
        return T(pos.reshape(3).cpu().numpy() - origin_np, quat.reshape(4).cpu().numpy())

    def yaw_of(m):
        return float(math.atan2(m[1, 0], m[0, 0]))

    def at(m, point):
        return m[:3, 3] + m[:3, :3] @ np.asarray(point, float)

    # -- robots ------------------------------------------------------------------------------------------
    env_prim = stage.GetPrimAtPath("/World/envs/env_0")
    bots = []
    for i, am in enumerate(env.aerial_manipulators):
        preset = scene["robots"][i]["preset"]
        rcfg = ROBOT[ROLE[preset]]
        view = am.drone._view
        dofs = list(view._dof_names)
        n = len(rcfg["arm"])
        idx = torch.tensor([dofs.index(x) for x in (*rcfg["arm"], *rcfg["gripper"])], device=dev)
        for joint, (kp, kd) in rcfg["gains"].items():  # as the arm policies' demonstrations were driven
            view.set_gains(kps=torch.full((1, 1), kp, device=dev), kds=torch.full((1, 1), kd, device=dev),
                           joint_indices=torch.tensor([dofs.index(joint)], device=dev))
        lim = view.get_dof_limits().reshape(-1, view.num_dof, 2)[0][idx[:n]]
        posture = {k: torch.minimum(torch.maximum(torch.tensor([rcfg[k].get(x, 0.0) for x in rcfg["arm"]], dtype=torch.float32, device=dev),
                                                  lim[:, 0]), lim[:, 1]) for k in ("home", "carry")}
        names = list(view.body_names)
        rc = env.rate_controllers[i]
        hover = float(am.drone.params["mass"]) * G / rc.max_total_thrust
        # with a latent context if it was trained with one (encoder.pt next to actor.pt); it keeps its own history
        actor = FlightPolicy(REPO / dict(x.split("=") for x in args.drone_policy).get(preset, DRONE_POLICY[preset]), dev)
        b = dict(name=robots[i], i=i, cfg=rcfg, am=am, drone=am.drone, view=view, idx=idx, n=n, g=names.index(rcfg["link"]), L=len(names),
                 rc=rc, hover=hover, actor=actor, last_action=torch.tensor([[0.0, 0.0, 0.0, 2 * hover - 1]], device=dev),
                 jaw_sign=torch.tensor(list(rcfg["gripper"].values()), device=dev), posture=posture,
                 arm_target=torch.cat([posture["home"], torch.tensor([rcfg["open"]], device=dev)]), arm_goal=None,
                 cur=None, seg=None, t0=0.0, ref=None, cams={}, act_k=-1, odom0=None, frames=[])
        if servers:
            from isaacsim.sensors.camera import Camera

            link_prim = [x for x in Usd.PrimRange(env_prim) if x.GetName() == rcfg["link"] and x.HasAPI(UsdPhysics.RigidBodyAPI)
                         and f"/am_{i}_" in x.GetPath().pathString][0].GetPath().pathString
            root = link_prim.rsplit("/", 1)[0]
            while not stage.GetPrimAtPath(f"{root}/base_link").IsValid():
                root = root.rsplit("/", 1)[0]
            for cam_name, (parent, eye, *_) in rcfg["cameras"].items():  # the views the arm policies were trained on
                parent = link_prim if parent == "link" else f"{root}/base_link"
                rcam = UsdGeom.Camera.Define(stage, f"{parent}/{cam_name}_cam")
                rcam.AddTranslateOp().Set(Gf.Vec3d(*eye))
                rcam.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in camera_quat(rcfg, cam_name)]))
                rcam.CreateFocalLengthAttr(12.0)
                rcam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
                b["cams"][cam_name] = Camera(prim_path=f"{parent}/{cam_name}_cam", resolution=tuple(args.image_size))
        bots.append(b)
    for b in bots:
        for c in b["cams"].values():
            c.initialize()
            c.add_distance_to_image_plane_to_frame()
    for b in bots:  # the drives the arms and fingers have (scripts/handover_skill_robots.py)
        names_ = list(b["view"]._dof_names)
        if "max_effort" in b["cfg"]:
            b["view"].set_max_efforts(torch.full((1, len(b["idx"])), b["cfg"]["max_effort"], device=dev), joint_indices=b["idx"])
        for joint, (kp, kd) in b["cfg"].get("grip_gains", {}).items():
            ji = torch.tensor([names_.index(joint)], device=dev)
            b["view"].set_gains(kps=torch.full((1, 1), kp, device=dev), kds=torch.full((1, 1), kd, device=dev), joint_indices=ji)
            if "grip_effort" in b["cfg"]:
                b["view"].set_max_efforts(torch.full((1, 1), b["cfg"]["grip_effort"], device=dev), joint_indices=ji)
        kps, kds = (g.reshape(-1)[b["idx"]].tolist() for g in b["view"].get_gains())
        print(f"[run] {b['name']} drives: kp {np.round(kps, 1).tolist()} kd {np.round(kds, 1).tolist()} max effort {np.round(b['view'].get_max_efforts().reshape(-1)[b['idx']].tolist(), 1).tolist()}", flush=True)
    conns = {}
    if servers:
        from multiprocessing.connection import Client

        for skill, addr in servers.items():
            host, port = addr.split(":")
            conns[skill] = Client((host, int(port)))

    def joint_targets(b, cmd):  # arm command (arm joints, then the gripper's one number) -> a target per driven joint
        return torch.cat([cmd[:b["n"]], cmd[b["n"]] * b["jaw_sign"]]).reshape(1, 1, -1)

    def drone_state(b):
        return b["drone"].get_state()[0, 0, :13]  # position relative to the env origin

    def base_pose(b):
        st = drone_state(b).cpu().numpy()
        return st[:3].astype(float), float(R.from_quat(np.roll(st[3:7], -1)).as_euler("zyx")[0])

    def grip_pose(b):  # the gripper centre's frame, 4x4, relative to the env origin
        lt = b["view"]._physics_view.get_link_transforms().reshape(-1, b["L"], 7)[0, b["g"]].cpu().numpy()
        m = np.eye(4)
        m[:3, :3] = R.from_quat(lt[3:7]).as_matrix()
        m[:3, 3] = lt[:3] - origin_np + m[:3, :3] @ np.asarray(b["cfg"]["point"])
        return m

    def joints(b):  # arm joint positions, then the gripper's one number (the fingers' mean opening)
        q = b["view"].get_joint_positions().reshape(-1, b["view"].num_dof)[0, b["idx"]]
        return torch.cat([q[:b["n"]], (q[b["n"]:] * b["jaw_sign"]).mean(0, keepdim=True)])

    def grip(b):
        return float(joints(b)[b["n"]])

    def opened(b):
        return abs(grip(b) - b["cfg"]["open"]) < b["cfg"]["grip_tol"]

    # -- the hammer ----------------------------------------------------------------------------------------
    def hammer_pose():
        return view_pose(hammer_view)

    def set_hammer(m, vel=None):
        hammer_view.set_world_poses(torch.as_tensor(m[:3, 3] + origin_np, dtype=torch.float32, device=dev).reshape(1, 3),
                                    torch.as_tensor(np.roll(R.from_matrix(m[:3, :3]).as_quat(), 1), dtype=torch.float32, device=dev).reshape(1, 4))
        hammer_view.set_velocities(torch.zeros(1, 6, device=dev) if vel is None else torch.as_tensor(vel, dtype=torch.float32, device=dev).reshape(1, 6))

    # -- initial state: as the planner was told ------------------------------------------------------------
    for _ in range(20):
        env.sim.step(False)
    rest = hammer_pose()
    ho = next(o for o in scene["objects"] if o.get("movable"))
    h0 = np.eye(4)
    h0[:3, :3] = R.from_euler("z", math.radians(ho["yaw_deg"])).as_matrix() @ rest[:3, :3]
    h0[:3, 3] = ho["position"]
    set_hammer(h0)
    for b, r in zip(bots, scene["robots"]):
        d, nd = b["drone"], b["view"].num_dof
        d.set_world_poses((torch.tensor(r["position"], device=dev, dtype=torch.float32) + origin).reshape(1, 3),
                          euler_to_quaternion(torch.tensor([[0.0, 0.0, math.radians(r["yaw_deg"])]], device=dev)))
        d.set_velocities(torch.zeros(1, 6, device=dev))
        b["view"].set_joint_velocities(torch.zeros(1, 1, nd, device=dev), joint_indices=torch.arange(nd, device=dev))
        b["view"].set_joint_positions(joint_targets(b, b["arm_target"]), joint_indices=b["idx"])
        b["view"].set_joint_position_targets(joint_targets(b, b["arm_target"]), joint_indices=b["idx"])
        d.throttle[:] = math.sqrt(b["hover"])
        b["rc"].reset()
        b["ref"] = (np.array(r["position"], float), math.radians(r["yaw_deg"]))
        b["home"] = b["ref"]
    point = next(o for o in scene["objects"] if o.get("handover_point"))

    vp = frames_dir = alpha_frames = None
    if args.video or args.frames:
        import shutil
        import subprocess

        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        vp = get_active_viewport()
        cs = ViewportCameraState("/OmniverseKit_Persp", vp)
        cs.set_position_world(Gf.Vec3d(float(origin[0]) + 0.6, float(origin[1]) - 5.2, 3.3), True)
        cs.set_target_world(Gf.Vec3d(float(origin[0]), float(origin[1]) + 0.2, 0.9), True)
        if args.frames:
            frames_dir = Path(args.frames)
            frames_dir.mkdir(parents=True, exist_ok=True)
            vp.resolution = tuple(args.frames_size)
            if args.frames_transparent:
                from aetos_multiam.utils.transparent_frames import TransparentFrames

                alpha_frames = TransparentFrames(stage, env.sim, vp, frames_dir, [hammer_view, *[b["view"] for b in bots]],
                                                 args.frames_keep, args.frames_settle)
        else:
            frames_dir = Path(args.video).with_suffix("")
            shutil.rmtree(frames_dir, ignore_errors=True)
            frames_dir.mkdir(parents=True)
    for _ in range(10):
        env.sim.render()

    # -- skills --------------------------------------------------------------------------------------------
    HORIZON = max(max(LOOKAHEAD), max(ARM_LOOKAHEAD)) + 1

    def world(b):
        """What site_goal needs, measured now."""
        pos, yaw = base_pose(b)
        h, tt = hammer_pose(), view_pose(tote_view)
        other = next(x for x in bots if x is not b)
        return dict(base_pos=pos, base_yaw=yaw, grip=rz(-yaw, grip_pose(b)[:3, 3] - pos), hammer_pos=h[:3, 3], hammer_yaw=yaw_of(h),
                    hammer_centre=HAMMER_CENTRE, drop_grip=GRIPPER[b["cfg"]["preset"]].get("drop"), exchange=point["position"], partner_pos=base_pose(other)[0],
                    tote_top=at(tt, ((tote_lo[0] + tote_hi[0]) / 2, (tote_lo[1] + tote_hi[1]) / 2, tote_hi[2])), tote_yaw=yaw_of(tt),
                    home_pos=b["home"][0], home_yaw=b["home"][1])

    def resolve(b, e):
        """The subtask's reference segment, from the robot's current reference to the site as it is now."""
        p0, y0 = b["ref"]
        d = e["drone"]
        if d["skill"] == "hover":
            p1, y1, dur = p0, y0, SKILL_S.get(e["arm"]["skill"], SETTLE_S)
        else:
            p1, y1 = site_goal(d["site"], world(b))
            y1 = y0 + wrap(y1 - y0)
            dur = move_seconds(p0, p1, y0, y1, d["speed"])
        return dict(p0=np.asarray(p0, float), y0=y0, p1=np.asarray(p1, float), y1=y1, dur=dur)

    def reference(b, t, k=0):
        """(position, yaw) of the robot's reference k control steps from now."""
        s = b["seg"]
        if b["cur"] is None or s is None:
            return b["ref"]
        u = float(quintic((t - b["t0"] + k * dt) / max(s["dur"], 1e-6)))
        return s["p0"] + u * (s["p1"] - s["p0"]), s["y0"] + u * (s["y1"] - s["y0"])

    def drone_action(b, t):
        st = drone_state(b)
        s = torch.zeros(1, STATE_DIM, device=dev)
        s[0, S_POS], s[0, S_ROT] = st[:3], quaternion_to_rotation_matrix(st[3:7]).reshape(9)
        s[0, S_VEL], s[0, S_RATE] = st[7:10], quat_rotate_inverse(st[3:7].reshape(1, 4), st[10:13].reshape(1, 3))[0]
        exo = torch.zeros(1, HORIZON, EXO_DIM, device=dev)
        pts = {k: reference(b, t, k) for k in LOOKAHEAD}
        for k, (pos, _) in pts.items():
            exo[0, k, X_REF_POS] = torch.as_tensor(pos, dtype=torch.float32, device=dev)
        vel = (reference(b, t, 1)[0] - pts[0][0]) / dt
        exo[0, 0, X_REF_VEL] = torch.as_tensor(vel, dtype=torch.float32, device=dev)
        yaw = torch.tensor([pts[0][1]], dtype=torch.float32, device=dev)
        a = b["actor"].act(s, b["last_action"], exo, yaw)
        b["last_action"] = a
        return a, float(np.linalg.norm(pts[0][0] - st[:3].cpu().numpy())), float(st[7:10].norm())

    def images(b):
        out = {}
        for n, c in b["cams"].items():
            out[n] = np.ascontiguousarray(np.asarray(c.get_rgba())[:, :, :3])
        for n, c in b["cams"].items():
            dpt = np.nan_to_num(np.asarray(c.get_depth(), dtype=np.float32), nan=np.inf, posinf=np.inf)
            out[f"{n}_depth"] = np.repeat((np.clip(dpt / b["cfg"]["depth_max"][n], 0.0, 1.0) * 255).astype(np.uint8)[:, :, None], 3, axis=2)
        return out

    def arm_policy_step(b, skill):
        """One 25 Hz step of the skill's policy: joints + the drone's own odometry + its cameras -> joint targets."""
        st = drone_state(b).cpu().numpy()
        rot = R.from_quat(np.roll(st[3:7], -1))
        pos, yaw = st[:3].astype(float), float(rot.as_euler("zyx")[0])
        conn = conns[skill]
        if b["odom0"] is None:
            b["odom0"] = (pos, yaw)
            conn.send("reset")
        p0, y0 = b["odom0"]
        dstate = [*R.from_euler("z", -y0).apply(pos - p0), (yaw - y0 + math.pi) % (2 * math.pi) - math.pi,
                  *rot.inv().apply(st[7:10]), rot.inv().apply(st[10:13])[2]]
        ims = images(b)
        b["frames"].append(np.hstack([ims[n] for n in b["cams"]]))
        conn.send({"state": joints(b).tolist() + [float(v) for v in dstate], "shape": (args.image_size[1], args.image_size[0]),
                   **{n: im.tobytes() for n, im in ims.items()}})
        b["arm_target"] = torch.tensor(conn.recv()[:b["n"] + 1], dtype=torch.float32, device=dev)

    def save_skill_video(b, e, tries):
        if not (args.video and b["frames"]):
            return
        import imageio_ffmpeg

        fr = b["frames"]
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{fr[0].shape[1]}x{fr[0].shape[0]}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p",
                        str(Path(args.video).parent / f"skill_{e['id']}_{e['arm']['skill']}_{b['name']}_try{tries + 1}.mp4")],
                       input=b"".join(np.ascontiguousarray(x).tobytes() for x in fr), check=True)
        b["frames"] = []

    def site_miss(b, skill):  # gripper centre to its grasp site on the hammer, m
        return float(np.linalg.norm(grip_pose(b)[:3, 3] - at(hammer_pose(), SITE_OF[skill])))

    GRASP_OF = {"donor": "pick", "receiver": "take"}

    def grips(b):  # the hammer is between b's fingers: they are not open, have stalled, and its grasp site is at them
        return not opened(b) and grip(b) > b["cfg"].get("grip_held", -1e9) and site_miss(b, GRASP_OF[ROLE[b["cfg"]["preset"]]]) < args.grip_reach

    def holders():
        return [b for b in bots if grips(b)]

    # -- run -----------------------------------------------------------------------------------------------
    status = {i: "pending" for i in subtasks}
    events = []
    log = {k: [] for k in ("t", "hammer_pos", "hammer_holder", *(f"{r}_{q}" for r in robots for q in ("pos", "ref", "err", "grip", "quat", "vel", "act", "arm_q")))}
    t, step, frame, outcome = 0.0, 0, 0, "completed"
    min_sep = float("inf")
    tail = None  # when the last subtask ended
    carried, lost = False, None  # the hammer has been picked and not yet dropped; since when no gripper has held it

    def finish(e, how):
        status[e["id"]] = "done"
        b = bots[robots.index(e["robot"])]
        if b["seg"] is not None:
            b["ref"] = (b["seg"]["p1"], b["seg"]["y1"])
        b["cur"], b["seg"], b["arm_goal"] = None, None, None
        events.append(dict(id=e["id"], robot=e["robot"], drone=e["drone"]["skill"], site=e["drone"]["site"], arm=e["arm"]["skill"],
                           start=round(e["_t0"], 2), end=round(t, 2), result=how, pos_err_cm=round(e.get("_err", 0.0) * 100, 1),
                           **{k[1:]: v for k, v in e.items() if k in ("_miss_mm", "_tries", "_note", "_note_grasp")}))
        print(f"[run] {t:6.2f}s {e['robot']} {e['id']:16s} {how} (took {t - e['_t0']:.1f}s)", flush=True)

    def set_posture(b, skill):
        if skill == "stow":
            b["arm_goal"] = b["posture"]["home"]
            b["arm_target"][b["n"]] = b["cfg"]["open"]
        elif skill == "carry":
            b["arm_goal"] = b["posture"]["carry"]
            b["arm_target"][b["n"]] = b["cfg"]["grip_close"]  # keep squeezing, whatever the policy's last command was
        else:
            b["arm_goal"] = None
            if skill == "hold":
                b["arm_target"][b["n"]] = b["cfg"]["grip_close"]

    def stalled(b):  # the fingers have not moved over the last 0.3 s
        g = log[f"{b['name']}_grip"]
        n = int(0.3 / dt)
        return len(g) > n and abs(g[-1] - g[-n]) < 0.02 * abs(b["cfg"]["open"])

    def touching(b):  # told to close, and the fingers have slowed against something: under 5% of their travel in 0.1 s
        g = log[f"{b['name']}_grip"]
        n = int(0.1 / dt)
        return (float(b["arm_target"][b["n"]]) < 0.5 * b["cfg"]["open"] and grips(b) and len(g) > n
                and abs(g[-1]) < 0.5 * abs(b["cfg"]["open"]) and abs(g[-1] - g[-n]) < 0.05 * abs(b["cfg"]["open"]))

    while outcome == "completed":
        # start what can start
        for e in program["subtasks"]:
            b = bots[robots.index(e["robot"])]
            if status[e["id"]] != "pending" or b["cur"] is not None or not all(status[d] == "done" for d in e["deps"]):
                continue
            if next(x for x in program["subtasks"] if x["robot"] == e["robot"] and status[x["id"]] == "pending") is not e:
                continue
            skill = e["arm"]["skill"]
            if skill in ACT_SKILL and skill not in conns:
                outcome = f"stopped: no arm policy given for {skill}"
                break
            b["cur"], e["_t0"], status[e["id"]] = e, t, "running"
            carried = carried and skill != "drop"  # the drop lets it go on purpose
            e["_z0"] = float(hammer_pose()[2, 3])
            b["odom0"], b["act_k"], b["frames"], b["seg"] = None, -1, [], None
            before = b["arm_target"][:b["n"]].clone()
            set_posture(b, skill)
            # a goto whose posture changes: the arm gets there first, the drone holding its place
            moving = b["arm_goal"] is not None and float((b["arm_goal"] - before).abs().max()) > 0.05
            b["t0"] = t + (POSTURE_S if moving and e["drone"]["skill"] == "goto" else 0.0)
            print(f"[run] {t:6.2f}s {e['robot']} {e['id']:16s} start: drone {e['drone']['skill']} {e['drone']['site']}, arm {skill}", flush=True)
        if outcome != "completed":
            break
        if not any(b["cur"] for b in bots):
            if all(s == "done" for s in status.values()):
                tail = t if tail is None else tail
                if t - tail >= args.settle:
                    break
            else:
                outcome = "deadlock: nothing can start"
                break
        for b in bots:  # a segment starts from where things are when its clock starts
            if b["cur"] is not None and b["seg"] is None and t >= b["t0"]:
                b["seg"] = resolve(b, b["cur"])
                b["t0"] = t
                s = b["seg"]
                if b["cur"]["drone"]["skill"] == "goto":
                    print(f"[run] {t:6.2f}s {b['name']} {b['cur']['id']:16s} goal {np.round(s['p1'], 3).tolist()} yaw {math.degrees(s['y1']):.0f} deg, "
                          f"{s['dur']:.1f}s (nominal goal {np.round(b['cur']['drone']['goal_pos'], 3).tolist()})", flush=True)

        # arm policies: one step every 40 ms of simulated time, from freshly rendered cameras
        acting = [b for b in bots if b["cur"] and b["seg"] is not None and b["cur"]["arm"]["skill"] in ACT_SKILL
                  and 0 <= t - b["t0"] < SKILL_S[b["cur"]["arm"]["skill"]] + args.skill_margin + b["cur"].get("_extra", 0.0) and int((t - b["t0"]) / 0.04) > b["act_k"]]
        if acting:
            env.sim.render()
            for b in acting:
                b["act_k"] = int((t - b["t0"]) / 0.04)
                arm_policy_step(b, b["cur"]["arm"]["skill"])

        if args.yield_tau > 0 and len(holders()) == 2:
            # two position-controlled drones joined through the hammer: the taker stops insisting on its hover point
            b = next(x for x in bots if ROLE[x["cfg"]["preset"]] == "receiver")
            k = min(dt / args.yield_tau, 1.0)
            if b["seg"] is not None and b["cur"] is not None and b["cur"]["drone"]["skill"] == "hover":
                p = b["seg"]["p1"] + k * (base_pose(b)[0] - b["seg"]["p1"])
                b["seg"]["p0"] = b["seg"]["p1"] = p
            elif b["cur"] is None:
                b["ref"] = (b["ref"][0] + k * (base_pose(b)[0] - b["ref"][0]), b["ref"][1])
        errs = {}
        for i, b in enumerate(bots):
            if b["arm_goal"] is not None:
                q = b["arm_target"][:b["n"]]
                b["arm_target"][:b["n"]] = q + (b["arm_goal"] - q).clamp(-POSTURE_RATE * dt, POSTURE_RATE * dt)
            a, err, speed = drone_action(b, t)
            errs[b["name"]] = (err, speed)
            act = torch.zeros(env.action_spec[(f"agent_{i}", "action")].shape, device=dev)
            act[0, 0, :4] = a[0]
            td.set((f"agent_{i}", "action"), act)
            b["view"].set_joint_position_targets(joint_targets(b, b["arm_target"]), joint_indices=b["idx"])
        td = env.step(td)["next"]
        t, step = t + dt, step + 1

        hm = hammer_pose()
        log["t"].append(t)
        log["hammer_pos"].append(hm[:3, 3])
        hs = holders()
        log["hammer_holder"].append(hs[-1]["i"] if hs else -1)
        if hm[2, 3] < 0.2 and not hs:
            outcome = "the hammer fell to the floor"
        lost = None if hs or not carried else (t if lost is None else lost)
        if lost is not None and t - lost > 0.5:  # nothing that follows makes sense without it
            outcome = "the hammer slipped out of the gripper that carried it"
        for b in bots:
            full = drone_state(b).cpu().numpy()
            st = full[:3]
            log[f"{b['name']}_pos"].append(st)
            log[f"{b['name']}_quat"].append(full[3:7])
            log[f"{b['name']}_vel"].append(full[7:13])
            log[f"{b['name']}_act"].append(b["last_action"][0].cpu().numpy())
            log[f"{b['name']}_arm_q"].append(joints(b).cpu().numpy())
            log[f"{b['name']}_ref"].append(reference(b, t)[0])
            log[f"{b['name']}_err"].append(errs[b["name"]][0])
            log[f"{b['name']}_grip"].append(grip(b))
            if not np.isfinite(st).all() or st[2] < 0.25:
                outcome = f"{b['name']} crashed"
        min_sep = min(min_sep, float(np.linalg.norm(base_pose(bots[0])[0] - base_pose(bots[1])[0])))
        if args.frames:
            if step % max(1, round(args.frames_every / dt)) == 0:
                if alpha_frames is not None:
                    alpha_frames.capture(f"t{t:07.2f}")
                else:
                    env.sim.render()
                    capture_viewport_to_file(vp, str(frames_dir / f"t{t:07.2f}.png"))
                    env.sim.render()  # the capture is of the next rendered frame: render it now, before the scene moves on
                    env.sim.render()
                frame += 1
        elif frames_dir is not None and step % args.video_every == 0:
            env.sim.render()
            capture_viewport_to_file(vp, str(frames_dir / f"{frame:05d}.png"))
            frame += 1

        # what has ended
        for e in [x for x in program["subtasks"] if status[x["id"]] == "running"]:
            b = bots[robots.index(e["robot"])]
            if b["seg"] is None:
                continue
            tau, skill = t - b["t0"], e["arm"]["skill"]
            e["_err"] = errs[b["name"]][0]
            if skill in ACT_SKILL:
                if tau < 0:  # re-stowing after a miss
                    continue
                if skill == "take" and args.take_dwell > 0 and tau > 1.0:
                    # the giver lets go as soon as the taker's fingers are on the handle: joined through the hammer the two
                    # drones disturb each other, the more so the longer it lasts
                    e["_both"] = e.get("_both", t) if len(holders()) == 2 and touching(b) else None
                    if e["_both"] is None:
                        e.pop("_both")
                    early = "_both" in e and t - e["_both"] >= args.take_dwell
                else:
                    early = False
                if tau < SKILL_S[skill] + args.skill_margin + e.get("_extra", 0.0) and not early:
                    continue
                # a policy that is late: its fingers are still closing, or it has only now begun to close them
                closing = float(b["arm_target"][b["n"]]) < 0.5 * b["cfg"]["open"] and not stalled(b)
                if skill in SITE_OF and closing and not early and e.get("_extra", 0.0) < args.skill_extra:
                    e["_extra"] = e.get("_extra", 0.0) + 0.5
                    continue
                tries = e.get("_tries", 0)
                save_skill_video(b, e, tries)
                other = next(x for x in bots if x is not b)
                # judged by where the hammer is and what the grippers are doing, when the skill's time is up
                mine = SITE_OF[skill] if skill in SITE_OF else SITE_OF[GRASP_OF[ROLE[b["cfg"]["preset"]]]]
                miss = float(np.linalg.norm(grip_pose(b)[:3, 3] - at(hammer_pose(), mine)))
                lifted = hammer_pose()[2, 3] - e["_z0"]
                why = f"gripper {miss * 1000:.0f} mm from its site, grip {grip(b):.4f}, hammer rose {lifted * 1000:.0f} mm"
                if skill == "pick":
                    ok = grips(b) and lifted > 0.5 * LIFT
                elif skill == "take":
                    ok = grips(b) and grips(other) and (stalled(b) or early)
                elif skill == "release":
                    ok = opened(b) and miss > 0.5 * LIFT and grips(other)
                    why += f"; the other gripper {'holds' if grips(other) else 'does NOT hold'} the hammer"
                else:
                    ok = opened(b) and miss > args.grip_reach
                    tt = view_pose(tote_view)
                    off = at(hammer_pose(), HAMMER_CENTRE) - at(tt, ((tote_lo[0] + tote_hi[0]) / 2, (tote_lo[1] + tote_hi[1]) / 2, tote_hi[2]))
                    why += f"; hammer {np.round(off * 100, 1).tolist()} cm from the centre of the tote's rim"
                if ok and skill in SITE_OF:
                    dv = np.linalg.inv(hammer_pose())[:3, :3] @ (grip_pose(b)[:3, 3] - at(hammer_pose(), SITE_OF[skill]))
                    bv = rz(-base_pose(b)[1], base_pose(b)[0] - reference(b, t)[0])  # base off its reference, yaw frame
                    e["_miss_mm"] = round(miss * 1000, 1)
                    e["_note_grasp"] = f"gripper off the site by {np.round(dv * 1000).tolist()} mm (hammer frame), base off its reference by {np.round(bv * 1000).tolist()} mm"
                if ok:
                    carried = skill != "drop"
                    e["_note"] = e.get("_note", why)
                    finish(e, "done")
                elif skill in SITE_OF and tries < args.retries:
                    # open, stow, and let the policy start over: its demonstrations all begin from that posture
                    e["_tries"], e["_extra"] = tries + 1, 0.0
                    b["arm_target"] = torch.cat([b["posture"]["home"], torch.tensor([b["cfg"]["open"]], device=dev)])
                    b["t0"], b["odom0"], b["act_k"] = t + args.restow_seconds, None, -1
                    print(f"[run] {t:6.2f}s {e['robot']} {e['id']:16s} {skill} missed ({why}); attempt {tries + 2}", flush=True)
                else:
                    finish(e, f"{skill.upper()} FAILED ({why})")
                    outcome = f"{e['id']}: {skill} failed"
            elif tau >= b["seg"]["dur"] and errs[b["name"]][0] < 0.05 and errs[b["name"]][1] < 0.15:
                finish(e, "done")
            elif tau > b["seg"]["dur"] + args.timeout:
                finish(e, f"TIMEOUT ({errs[b['name']][0] * 100:.1f} cm from the reference)")
                outcome = f"{e['id']}: timed out"
            if args.stop_after == e["id"] and status[e["id"]] == "done" and outcome == "completed":
                outcome = f"stopped after {e['id']}"

    hm, tt = hammer_pose(), view_pose(tote_view)
    m = containment_metrics((hm @ np.c_[HAMMER_CORNERS, np.ones(8)].T).T[:, :3], at(tt, ((tote_lo[0] + tote_hi[0]) / 2, (tote_lo[1] + tote_hi[1]) / 2, 0.0)),
                            np.roll(R.from_matrix(tt[:3, :3]).as_quat(), 1), (tote_hi[:2] - tote_lo[:2]) / 2 - 0.02, tote_lo[2] + 0.005, tote_hi[2],
                            hammer_view.get_velocities().reshape(-1, 6)[0].cpu().numpy(), bool(holders()), whole=False)
    result = dict(
        outcome=outcome, success=bool(outcome == "completed" and m["success"]), sim_time_s=round(t, 2), subtasks=events,
        not_run=[i for i, s in status.items() if s != "done"],
        tracking_error_cm={r: dict(mean=round(float(np.mean(log[f"{r}_err"])) * 100, 2), max=round(float(np.max(log[f"{r}_err"])) * 100, 2)) for r in robots},
        min_drone_separation_m=round(min_sep, 2),
        hammer=dict(final_pos=np.round(hm[:3, 3], 3).tolist(), in_tote=bool(m["inside"]), at_rest=bool(m["linear_speed"] < 0.08 and m["angular_speed"] < 0.5),
                    box_in_tote_frame=dict(min=np.round(m["min_xyz"], 3).tolist(), max=np.round(m["max_xyz"], 3).tolist()),
                    held_by=[b["name"] for b in holders()] or None),
        grasp_model=f"contact and friction only (finger pads mu {args.grip_friction}); nothing is attached, no force is added")
    out = Path(args.frames) if args.frames else Path(args.video).parent if args.video else Path(args.program).parent
    (out / "run.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(out / "run.npz", **{k: np.asarray(v) for k, v in log.items()})
    print("[run] " + json.dumps({k: v for k, v in result.items() if k != "subtasks"}), flush=True)
    if alpha_frames is not None:
        print(f"[run] frames: {args.frames} ({alpha_frames.finish()} RGBA images of {frame} taken, every {args.frames_every} s)", flush=True)
    elif args.frames:
        print(f"[run] frames: {args.frames} ({frame} images, every {args.frames_every} s)", flush=True)
    elif frames_dir is not None and frame:
        import imageio_ffmpeg

        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", str(round(1 / (dt * args.video_every))),
                        "-i", str(frames_dir / "%05d.png"), "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", args.video], check=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
        print(f"[run] video: {args.video} ({frame} frames)", flush=True)
except Exception:
    import traceback

    traceback.print_exc()
finally:
    app.close()
