"""Execute a planner's program (scripts/plan_task_vlm.py -> program.json) in AerialAssembly with learned skills.

    # one arm-policy server per learned arm skill (lerobot environment):
    for s in pick_gear:6410 insert_gear:6411 mesh_gear:6412; do
        python scripts/serve_lerobot_policy.py outputs/train/AerialAssembly_arm_skills/act_${s%:*}/checkpoints/last/pretrained_model --port ${s#*:} &
    done
    # the executor (Isaac Sim environment):
    python scripts/run_assembly_program.py --scene <ep>/scene.json --program <ep>/qwen/program.json \
        --arm-policy pick_gear=localhost:6410 insert_gear=localhost:6411 mesh_gear=localhost:6412 --video <ep>/qwen/run.mp4

Two amov950_airbot_bottom fly freely and the arms' dynamics act on the airframes.

* drone: the robot's world-model-trained CTBR policy (scripts/train_aerial_waypoint_wm.py), given the reference
  point of its current subtask: moving along the segment for goto, fixed for hover and while it waits.
* arm: pick_gear / insert_gear / mesh_gear run that skill's ACT policy at 25 Hz from the robot's own cameras; stow
  moves the arm to its default posture with the gripper open, carry keeps the joint targets and the squeeze.
* a named site becomes a base pose when its subtask starts, from where the robot's gripper and the gear are then
  (aetos_multiam/planning/assembly.py: site_goal).
* a gear is held by contact and friction alone, as in the arm skills' demonstrations
  (scripts/collect_assembly_arm_demo.py): nothing is attached to anything and no force is added. Every contact is
  simulated: gears, shafts and grippers, the arms and their own airframes, the two robots, table and pillar. The
  drives and the pads' friction are the robot's own (scripts/arm_skill_robots.py).

Writes <video>, and next to it run.json (per-subtask outcome, tracking errors, where the gears ended up), run.npz
(time series) and one mp4 per learned skill with the acting robot's two camera views.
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
               help="a scripts/serve_lerobot_policy.py server per learned arm skill (pick_gear, insert_gear, mesh_gear); "
                    "the run stops at the first skill without one")
p.add_argument("--stop-after", default=None, help="subtask id: end the run when it has finished")
p.add_argument("--retries", type=int, default=3, help="pick_gear: after a miss the arm opens, stows and the policy runs again, this many times")
p.add_argument("--restow-seconds", type=float, default=4.0)
p.add_argument("--pick-quality", type=float, nargs=2, default=(18.0, 6.0), metavar=("MM", "DEG"),
               help="pick_gear: a grasp further than this from the grasp point, or with the gear tilted more than this, is put "
                    "down and taken again while retries remain (the place policies' demonstrations are mostly within these)")
p.add_argument("--skill-margin", type=float, default=0.5, help="s a learned skill runs beyond its demonstrations' length")
p.add_argument("--skill-extra", type=float, default=3.0, help="s more a pick_gear may run while its fingers are still closing")
p.add_argument("--place-extra", type=float, default=6.0, help="s more an insert / mesh may run while the gear is not down yet and still held")
p.add_argument("--timeout", type=float, default=6.0, help="seconds a subtask may overrun its nominal time before the run aborts")
p.add_argument("--settle", type=float, default=3.0, help="seconds simulated after the last subtask")
p.add_argument("--video", default=None)
p.add_argument("--frames", default=None, metavar="DIR",
               help="instead of a video: PNG frames of the whole run from the one fixed camera, named by simulated time "
                    "(t0012.50.png); run.json and run.npz go there too")
p.add_argument("--frames-every", type=float, default=0.5, help="s of simulated time between two frames")
p.add_argument("--frames-size", type=int, nargs=2, default=[3840, 2160])
p.add_argument("--frames-transparent", action="store_true",
               help="with --frames: RGBA frames of the robots and what they handle alone; everything else is hidden while a "
                    "frame is taken and shown again afterwards, so the robots' own cameras see the scene as in any other run")
p.add_argument("--frames-keep", nargs="*", default=[], metavar="PRIM", help="with --frames-transparent: further prims of the env "
               "that stay in the picture, by name")
p.add_argument("--frames-settle", type=int, default=8, help="renders after the background changes, before a transparent frame is taken")
p.add_argument("--drone-policy", default=None, metavar="ACTOR.pt", help="a flight policy other than the robot's default")
p.add_argument("--video-every", type=int, default=4, help="control steps per video frame")
p.add_argument("--image-size", type=int, nargs=2, default=[320, 240])
args = p.parse_args()

from arm_skill_robots import ROBOTS as FLIGHT_ROBOTS, apply_drives, camera_poses  # noqa: E402
from assembly_skill_robots import GRIP_REACH, LIFT, POST_GRIP_BELOW_TOP, ROBOTS  # noqa: E402

LEARNED = ("pick_gear", "insert_gear", "mesh_gear")
PLACE = ("insert_gear", "mesh_gear")
POSTURE_RATE = 0.6  # rad/s, stow

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=[
        "task=AerialAssemblyAirbot", "headless=true", "++task.env.num_envs=1", "++task.env.max_episode_length=1000000",
        "++task.sim.dt=0.004", "++task.sim.substeps=4", "++task.drone_action=ctbr", "++task.scripted_kinematic_grasp=false"])
OmegaConf.resolve(cfg)
OmegaConf.set_struct(cfg, False)
app = init_simulation_app(cfg)

try:
    import numpy as np
    import torch
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation as R

    from omni_drones.utils.torch import euler_to_quaternion, quat_rotate_inverse, quaternion_to_rotation_matrix
    from aetos_multiam.environments import make as make_env
    from aetos_multiam.environments.collaborative.aerial_assembly import AGENT_GEARS, PILLAR_HEIGHT_M
    from aetos_multiam.environments.single.aerial_waypoint_track import (
        ARM_LOOKAHEAD, EXO_DIM, LOOKAHEAD, S_POS, S_RATE, S_ROT, S_VEL, STATE_DIM, X_REF_POS, X_REF_VEL, FlightPolicy)
    from aetos_multiam.objects.factory_gear import GEAR_TOP_Z, SHAFT_X, FactoryGear
    from aetos_multiam.planning.assembly import GRIPPER, POSTURE_S, SETTLE_S, SKILL_S, move_seconds, rz, site_goal, wrap
    from aetos_multiam.planning.handover import quintic
    from aetos_multiam.tasks.manipulation_criteria import gear_metrics

    scene = json.loads(Path(args.scene).read_text())
    program = json.loads(Path(args.program).read_text())
    subtasks = {e["id"]: e for e in program["subtasks"]}
    robots = program["robots"]
    assert robots == [f"am_{i}" for i in range(len(robots))], robots
    servers = dict(x.split("=") for x in args.arm_policy)
    objects = {o["name"]: o for o in scene["objects"]}

    env = make_env("AerialAssembly", cfg, headless=True)
    td = env.reset()
    dev, origin = env.device, env.envs_positions[0]
    origin_np = origin.cpu().numpy()
    dt = float(env.sim.get_physics_dt()) * env.substeps
    stage = env.sim.stage if hasattr(env.sim, "stage") else __import__("omni.usd").usd.get_context().get_stage()
    S = env.gear_scale
    BASE_POS, BASE_QUAT = np.array([0.0, 0.0, PILLAR_HEIGHT_M]), np.array([1.0, 0.0, 0.0, 0.0])
    G = 9.81

    def T(pos, quat_wxyz):
        m = np.eye(4)
        m[:3, :3] = R.from_quat(np.roll(np.asarray(quat_wxyz, float), -1)).as_matrix()
        m[:3, 3] = pos
        return m

    def at(m, point):
        return m[:3, 3] + m[:3, :3] @ np.asarray(point, float)

    # -- gears: scene name -> its view, the centre of its underside and its grasp point in the body frame -----
    gears = {}
    for i, g in enumerate(env.gears):
        size = AGENT_GEARS[i]
        gears[f"gear_{size}"] = dict(
            name=f"gear_{size}", view=g._view, off=np.array(g.mesh_offset),
            site=np.array([S * SHAFT_X[size], 0.0, S * GEAR_TOP_Z + FactoryGear.grab_post_length_m - POST_GRIP_BELOW_TOP]))

    def gear_pose(g):
        pos, quat = g["view"].get_world_poses()
        return T(pos.reshape(3).cpu().numpy() - origin_np, quat.reshape(4).cpu().numpy())

    def seated(g):
        m = gear_pose(g)
        return gear_metrics(m[:3, 3], np.roll(R.from_matrix(m[:3, :3]).as_quat(), 1), BASE_POS, BASE_QUAT, g["off"], S,
                            g["view"].get_velocities().reshape(-1, 6)[0].cpu().numpy())

    # -- robots ------------------------------------------------------------------------------------------
    env_prim = stage.GetPrimAtPath("/World/envs/env_0")
    bots = []
    for i, am in enumerate(env.aerial_manipulators):
        preset = scene["robots"][i]["preset"]
        rcfg = ROBOTS[preset]
        view = am.drone._view
        dofs = list(view._dof_names)
        n = len(rcfg["arm"])
        idx = torch.tensor([dofs.index(x) for x in (*rcfg["arm"], *rcfg["gripper"])], device=dev)
        apply_drives(view, rcfg["drives"], 1, dev)  # as the flight policy and the arm policies were trained
        home = torch.tensor(np.load(REPO / "aetos_multiam/data/aerial_transport" / rcfg["bases"])["q_default"], dtype=torch.float32, device=dev)
        names = list(view.body_names)
        rc = env.rate_controllers[i]
        hover = float(am.drone.params["mass"]) * G / rc.max_total_thrust
        actor = FlightPolicy(args.drone_policy or REPO / FLIGHT_ROBOTS[preset]["drone_policy"], dev)
        b = dict(name=robots[i], i=i, cfg=rcfg, preset=preset, am=am, drone=am.drone, view=view, idx=idx, n=n, g=names.index(rcfg["link"]), L=len(names),
                 rc=rc, hover=hover, actor=actor, last_action=torch.tensor([[0.0, 0.0, 0.0, 2 * hover - 1]], device=dev),
                 jaw_sign=torch.tensor(list(rcfg["gripper"].values()), device=dev), home_q=home,
                 arm_target=torch.cat([home, torch.tensor([rcfg["open"]], device=dev)]), arm_goal=None,
                 cur=None, seg=None, t0=0.0, ref=None, cams={}, act_k=-1, odom0=None, frames=[], gear=None, lost=None)
        if servers:
            from isaacsim.sensors.camera import Camera

            link_prim = [x for x in Usd.PrimRange(env_prim) if x.GetName() == rcfg["link"] and x.HasAPI(UsdPhysics.RigidBodyAPI)
                         and f"/am_{i}_" in x.GetPath().pathString][0].GetPath().pathString
            root = link_prim.rsplit("/", 1)[0]
            while not stage.GetPrimAtPath(f"{root}/base_link").IsValid():
                root = root.rsplit("/", 1)[0]
            for cam_name, (parent, eye, quat) in camera_poses(rcfg["drives"]).items():  # the views the arm policies were trained on
                parent = link_prim if parent == "link" else f"{root}/base_link"
                rcam = UsdGeom.Camera.Define(stage, f"{parent}/{cam_name}_cam")
                rcam.AddTranslateOp().Set(Gf.Vec3d(*eye))
                rcam.AddOrientOp().Set(Gf.Quatf(*[float(v) for v in quat]))
                rcam.CreateFocalLengthAttr(12.0)
                rcam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
                b["cams"][cam_name] = Camera(prim_path=f"{parent}/{cam_name}_cam", resolution=tuple(args.image_size))
        bots.append(b)
    for b in bots:
        for c in b["cams"].values():
            c.initialize()
            c.add_distance_to_image_plane_to_frame()
        kps, kds = (g.reshape(-1)[b["idx"]].tolist() for g in b["view"].get_gains())
        print(f"[run] {b['name']} drives: kp {np.round(kps, 1).tolist()} kd {np.round(kds, 1).tolist()} max effort "
              f"{np.round(b['view'].get_max_efforts().reshape(-1)[b['idx']].tolist(), 1).tolist()}", flush=True)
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

    def site_miss(b, g):  # gripper centre to the gear's grasp point, m
        return float(np.linalg.norm(grip_pose(b)[:3, 3] - at(gear_pose(g), g["site"])))

    def grips(b, g):  # collect_assembly_arm_demo.py: the gripper is not open and the grasp point is at it
        return not opened(b) and site_miss(b, g) < GRIP_REACH

    # -- initial state: as the planner was told ------------------------------------------------------------
    for _ in range(20):
        env.sim.step(False)
    for name, g in gears.items():
        o = objects[name]
        yaw = math.radians(o["yaw_deg"])
        pos = np.asarray(o["position"], float) - R.from_euler("z", yaw).apply(g["off"])  # `position` is the centre of its underside
        g["view"].set_world_poses(torch.as_tensor(pos + origin_np, dtype=torch.float32, device=dev).reshape(1, 3),
                                  euler_to_quaternion(torch.tensor([[0.0, 0.0, yaw]], device=dev)))
        g["view"].set_velocities(torch.zeros(1, 6, device=dev))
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
    centre = next(o for o in scene["objects"] if o.get("work_centre"))

    vp = frames_dir = alpha_frames = None
    if args.video or args.frames:
        import shutil
        import subprocess

        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        vp = get_active_viewport()
        cs = ViewportCameraState("/OmniverseKit_Persp", vp)
        cs.set_position_world(Gf.Vec3d(float(origin[0]) + 2.6, float(origin[1]) - 4.4, 3.0), True)
        cs.set_target_world(Gf.Vec3d(float(origin[0]), float(origin[1]) - 0.4, 0.8), True)
        if args.frames:
            frames_dir = Path(args.frames)
            frames_dir.mkdir(parents=True, exist_ok=True)
            vp.resolution = tuple(args.frames_size)
            if args.frames_transparent:
                from aetos_multiam.utils.transparent_frames import TransparentFrames

                alpha_frames = TransparentFrames(stage, env.sim, vp, frames_dir, [*[g._view for g in env.gears], *[b["view"] for b in bots]],
                                                 args.frames_keep, args.frames_settle)
        else:
            frames_dir = Path(args.video).with_suffix("")
            shutil.rmtree(frames_dir, ignore_errors=True)
            frames_dir.mkdir(parents=True)
    for _ in range(10):
        env.sim.render()

    # -- skills --------------------------------------------------------------------------------------------
    HORIZON = max(max(LOOKAHEAD), max(ARM_LOOKAHEAD)) + 1

    def world(b, e):
        """What site_goal needs for this subtask's site, measured now."""
        pos, yaw = base_pose(b)
        gp = grip_pose(b)[:3, 3]
        w = dict(base_pos=pos, base_yaw=yaw, grip=rz(-yaw, gp - pos), back=GRIPPER[b["preset"]]["back"], centre=centre["position"],
                 home_pos=b["home"][0], home_yaw=b["home"][1])
        ref = objects.get(e["drone"]["reference"], {})
        if e["drone"]["site"].startswith("pick"):
            g = gears[ref["name"]]
            w.update(grasp_point=at(gear_pose(g), g["site"]), pick_yaw=math.radians(ref["approach_yaw_deg"]))
        if e["drone"]["site"].startswith("place"):
            g = b["gear"]
            w.update(shaft_top=ref["position"], place_yaw=math.radians(ref["approach_yaw_deg"]), hang=rz(-yaw, at(gear_pose(g), g["off"]) - gp))
        return w

    def resolve(b, e):
        """The subtask's reference segment, from the robot's current reference to the site as it is now."""
        p0, y0 = b["ref"]
        d = e["drone"]
        if d["skill"] == "hover":
            p1, y1, dur = p0, y0, SKILL_S.get(e["arm"]["skill"], SETTLE_S)
        else:
            p1, y1 = site_goal(d["site"], world(b, e))
            y1 = y0 + wrap(y1 - y0)
            dur = move_seconds(p0, p1, y0, y1, d["speed"])
        return dict(p0=np.asarray(p0, float), y0=y0, p1=np.asarray(p1, float), y1=y1, dur=dur)

    def reference(b, t, k=0):
        """(position, yaw) of the robot's reference k control steps from now."""
        s = b["seg"]
        if b["cur"] is None or s is None:
            return b["ref"]
        u = float(quintic((t - (b["t0"] if b.get("seg_t0") is None else b["seg_t0"]) + k * dt) / max(s["dur"], 1e-6)))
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
        state = joints(b).tolist() + [float(v) for v in dstate]
        b["arm_target"] = torch.tensor(conn.recv()[:b["n"] + 1], dtype=torch.float32, device=dev)
        b.setdefault("obs_log", []).append((state, b["arm_target"].tolist(), {n: im.copy() for n, im in ims.items()} if len(b.get("obs_log", [])) % 25 == 0 else None))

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
        ol, b["obs_log"] = b.get("obs_log", []), []
        if ol:  # what the policy was given and what it answered (images: one step in 25)
            np.savez_compressed(Path(args.video).parent / f"skill_{e['id']}_{e['arm']['skill']}_{b['name']}_try{tries + 1}_io.npz",
                                state=np.array([o[0] for o in ol], np.float32), action=np.array([o[1] for o in ol], np.float32),
                                image_steps=np.array([i for i, o in enumerate(ol) if o[2] is not None]),
                                **{f"image_{n}": np.stack([o[2][n] for o in ol if o[2] is not None]) for n in ol[0][2]})

    # -- run -----------------------------------------------------------------------------------------------
    status = {i: "pending" for i in subtasks}
    events = []
    log = {k: [] for k in ("t", *(f"{g}_pose" for g in gears), *(f"{r}_{q}" for r in robots for q in ("pos", "ref", "err", "grip", "quat", "vel", "act", "arm_q", "holds")))}
    t, step, frame, outcome = 0.0, 0, 0, "completed"
    min_sep = float("inf")
    tail = None  # when the last subtask ended

    def finish(e, how):
        status[e["id"]] = "done"
        b = bots[robots.index(e["robot"])]
        if b["seg"] is not None:
            b["ref"] = (b["seg"]["p1"], b["seg"]["y1"])
        b["cur"], b["seg"], b["arm_goal"], b["seg_t0"], b["resite_at"] = None, None, None, None, None
        events.append(dict(id=e["id"], robot=e["robot"], drone=e["drone"]["skill"], site=e["drone"]["site"], arm=e["arm"]["skill"],
                           start=round(e["_t0"], 2), end=round(t, 2), result=how, pos_err_cm=round(e.get("_err", 0.0) * 100, 1),
                           **{k[1:]: v for k, v in e.items() if k in ("_tries", "_note")}))
        print(f"[run] {t:6.2f}s {e['robot']} {e['id']:18s} {how} (took {t - e['_t0']:.1f}s)", flush=True)

    def stalled(b):  # the fingers have not moved over the last 0.3 s
        g = log[f"{b['name']}_grip"]
        n = int(0.3 / dt)
        return len(g) > n and abs(g[-1] - g[-n]) < 0.02 * abs(b["cfg"]["open"])

    while outcome == "completed":
        # start what can start
        for e in program["subtasks"]:
            b = bots[robots.index(e["robot"])]
            if status[e["id"]] != "pending" or b["cur"] is not None or not all(status[d] == "done" for d in e["deps"]):
                continue
            if next(x for x in program["subtasks"] if x["robot"] == e["robot"] and status[x["id"]] == "pending") is not e:
                continue
            skill = e["arm"]["skill"]
            if skill in LEARNED and skill not in conns:
                outcome = f"stopped: no arm policy given for {skill}"
                break
            b["cur"], e["_t0"], status[e["id"]] = e, t, "running"
            b["odom0"], b["act_k"], b["frames"], b["seg"] = None, -1, [], None
            before = b["arm_target"][:b["n"]].clone()
            b["arm_goal"] = None
            if skill == "stow":
                b["arm_goal"] = b["home_q"]
                b["arm_target"][b["n"]] = b["cfg"]["open"]
            elif skill == "carry":
                b["arm_target"][b["n"]] = b["cfg"]["grip_close"]  # keep squeezing, whatever the policy's last command was
            if skill == "pick_gear":
                e["_gear"] = gears[e["arm"]["object"]]
                e["_z0"] = float(gear_pose(e["_gear"])[2, 3])
            # a goto whose posture changes: the arm gets there first, the drone holding its place
            moving = b["arm_goal"] is not None and float((b["arm_goal"] - before).abs().max()) > 0.05
            b["t0"] = t + (POSTURE_S if moving and e["drone"]["skill"] == "goto" else 0.0)
            print(f"[run] {t:6.2f}s {e['robot']} {e['id']:18s} start: drone {e['drone']['skill']} {e['drone']['site']}, arm {skill}", flush=True)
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
                b["t0"], b["seg_t0"] = t, None
                s = b["seg"]
                if b["cur"]["drone"]["skill"] == "goto":
                    print(f"[run] {t:6.2f}s {b['name']} {b['cur']['id']:18s} goal {np.round(s['p1'], 3).tolist()} yaw {math.degrees(s['y1']):.0f} deg, "
                          f"{s['dur']:.1f}s (nominal goal {np.round(b['cur']['drone']['goal_pos'], 3).tolist()})", flush=True)

        # arm policies: one step every 40 ms of simulated time, from freshly rendered cameras
        acting = [b for b in bots if b["cur"] and b["seg"] is not None and b["cur"]["arm"]["skill"] in LEARNED
                  and 0 <= t - b["t0"] < SKILL_S[b["cur"]["arm"]["skill"]] + args.skill_margin + b["cur"].get("_extra", 0.0) and int((t - b["t0"]) / 0.04) > b["act_k"]]
        if acting:
            env.sim.render()
            for b in acting:
                b["act_k"] = int((t - b["t0"]) / 0.04)
                arm_policy_step(b, b["cur"]["arm"]["skill"])

        errs = {}
        for i, b in enumerate(bots):
            if b.get("restow_at") is not None and t >= b["restow_at"]:
                b["arm_goal"], b["restow_at"] = b["home_q"], None
            if b.get("resite_at") is not None and t >= b["resite_at"]:
                # A missed pick pushes the gear a few centimetres, and the policy's demonstrations all start with the
                # gripper over the post: the drone takes its pick_base again, from where the gear is now.
                e, s0 = b["cur"], b["seg"]
                p1, y1 = site_goal("pick_base", world(b, e))
                y1 = s0["y1"] + wrap(y1 - s0["y1"])
                dur = move_seconds(s0["p1"], p1, s0["y1"], y1, "slow")
                print(f"[run] {t:6.2f}s {b['name']} {e['id']:18s} pick_base again: {np.linalg.norm(np.asarray(p1) - s0['p1']) * 1000:.0f} mm, {dur:.1f}s", flush=True)
                b["seg"] = dict(p0=s0["p1"], y0=s0["y1"], p1=np.asarray(p1, float), y1=y1, dur=dur)
                b["seg_t0"], b["t0"], b["resite_at"] = t, t + dur + SETTLE_S, None
            if b["arm_goal"] is not None and b["cur"] and b["cur"]["arm"]["skill"] in LEARNED and t >= b["t0"]:
                b["arm_goal"] = None  # the policy takes over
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

        log["t"].append(t)
        for name, g in gears.items():
            m = gear_pose(g)
            log[f"{name}_pose"].append(m)
            if m[2, 3] < 0.2:
                outcome = f"{name} fell to the floor"
        for b in bots:
            full = drone_state(b).cpu().numpy()
            st = full[:3]
            held = b["gear"] is not None and grips(b, b["gear"])
            log[f"{b['name']}_pos"].append(st)
            log[f"{b['name']}_quat"].append(full[3:7])
            log[f"{b['name']}_vel"].append(full[7:13])
            log[f"{b['name']}_act"].append(b["last_action"][0].cpu().numpy())
            log[f"{b['name']}_arm_q"].append(joints(b).cpu().numpy())
            log[f"{b['name']}_ref"].append(reference(b, t)[0])
            log[f"{b['name']}_err"].append(errs[b["name"]][0])
            log[f"{b['name']}_grip"].append(grip(b))
            log[f"{b['name']}_holds"].append(held)
            if not np.isfinite(st).all() or st[2] < 0.25:
                outcome = f"{b['name']} crashed"
            # a carried gear that is no longer in the gripper: nothing that follows makes sense without it
            carrying = b["gear"] is not None and not (b["cur"] and b["cur"]["arm"]["skill"] in PLACE)
            b["lost"] = None if held or not carrying else (t if b["lost"] is None else b["lost"])
            if b["lost"] is not None and t - b["lost"] > 0.5:
                outcome = f"{b['gear']['name']} slipped out of {b['name']}'s gripper"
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
            if skill in LEARNED:
                if tau < 0:  # re-stowing after a miss
                    continue
                g = e["_gear"] if skill == "pick_gear" else b["gear"]
                miss = site_miss(b, g)
                # an insert / mesh is over as soon as the gear is down, let go, and the gripper clear of its post
                early = skill in PLACE and tau > 2.0 and seated(g)["success"] and opened(b) and miss > 0.5 * LIFT
                if tau < SKILL_S[skill] + args.skill_margin + e.get("_extra", 0.0) and not early:
                    continue
                if skill == "pick_gear":  # a policy that is late: its fingers are still closing
                    closing = float(b["arm_target"][b["n"]]) < 0.5 * b["cfg"]["open"] and not stalled(b)
                    if closing and e.get("_extra", 0.0) < args.skill_extra:
                        e["_extra"] = e.get("_extra", 0.0) + 0.5
                        continue
                elif not early and not opened(b) and e.get("_extra", 0.0) < args.place_extra:  # still at it
                    e["_extra"] = e.get("_extra", 0.0) + 0.5
                    continue
                tries = e.get("_tries", 0)
                save_skill_video(b, e, tries)
                if skill == "pick_gear":
                    lifted = gear_pose(g)[2, 3] - e["_z0"]
                    tilt = math.degrees(math.acos(np.clip(gear_pose(g)[2, 2], -1, 1)))
                    ok = grips(b, g) and lifted > 0.5 * LIFT
                    if ok and tries < args.retries and (miss * 1000 > args.pick_quality[0] or tilt > args.pick_quality[1]):
                        ok = False  # held, but not the way the place skills know it
                    why = f"gripper {miss * 1000:.0f} mm from the grasp point, jaw {grip(b):.4f}, gear rose {lifted * 1000:.0f} mm, tilted {tilt:.1f} deg"
                else:
                    m = seated(g)
                    ok = m["success"] and opened(b) and miss > 0.5 * LIFT
                    why = (f"gear {m['dxy_m'] * 1000:.1f} mm off the shaft's axis, {m['dz_m'] * 1000:.1f} mm above its seat, tilted {m['tilt_deg']:.1f} deg; "
                           f"gripper {miss * 1000:.0f} mm from the post, jaw {grip(b):.4f}")
                if ok:
                    b["gear"] = g if skill == "pick_gear" else None
                    e["_note"] = why
                    finish(e, "done")
                elif skill == "pick_gear" and tries < args.retries and gear_pose(g)[2, 2] > 0.9:
                    # open, stow, and let the policy start over: its demonstrations all begin from that posture
                    e["_tries"], e["_extra"] = tries + 1, 0.0
                    # the fingers first, then the arm at the stow rate: jumped home at once, a gripper still around the
                    # post flings the gear off the table
                    b["arm_target"][b["n"]] = b["cfg"]["open"]
                    b["restow_at"] = t + 0.6
                    b["t0"], b["odom0"], b["act_k"] = t + args.restow_seconds + 60.0, None, -1  # set when the drone is back over the gear
                    b["resite_at"] = t + args.restow_seconds
                    print(f"[run] {t:6.2f}s {e['robot']} {e['id']:18s} {skill} missed ({why}); attempt {tries + 2}", flush=True)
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

    for b in bots:  # a skill cut short: its camera views all the same
        if b["frames"] and b["cur"]:
            save_skill_video(b, b["cur"], 98)
    final = {name: seated(g) for name, g in gears.items()}
    home_err = {b["name"]: float(np.linalg.norm(base_pose(b)[0] - b["home"][0])) for b in bots}
    result = dict(
        outcome=outcome, success=bool(outcome == "completed" and all(m["success"] for m in final.values())), sim_time_s=round(t, 2), subtasks=events,
        not_run=[i for i, s in status.items() if s != "done"],
        tracking_error_cm={r: dict(mean=round(float(np.mean(log[f"{r}_err"])) * 100, 2), max=round(float(np.max(log[f"{r}_err"])) * 100, 2)) for r in robots},
        min_drone_separation_m=round(min_sep, 2), home_error_cm={k: round(v * 100, 1) for k, v in home_err.items()},
        gears={name: dict(on_shaft=bool(m["success"]), off_axis_mm=round(m["dxy_m"] * 1000, 1), above_seat_mm=round(m["dz_m"] * 1000, 1),
                          tilt_deg=round(m["tilt_deg"], 1), speed_m_s=round(m["linear_speed"], 3)) for name, m in final.items()},
        grasp_model="contact and friction only (finger pads mu 1.2, the robot's own); nothing is attached, no force is added")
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
