"""Execute a planner's program in AerialCabinetGrasp with learned skills, or collect the arm skills' demonstrations.

    # one arm-policy server per learned arm skill (lerobot environment):
    for s in grasp_handle:6510 pick_button:6511; do
        python scripts/serve_lerobot_policy.py outputs/train/AerialCabinetGrasp_arm_skills/act_${s%:*}/checkpoints/last/pretrained_model --port ${s#*:} &
    done
    # the executor (Isaac Sim environment):
    python scripts/run_cabinet_program.py --scene <ep>/scene.json --program <ep>/qwen/program.json \
        --arm-policy grasp_handle=localhost:6510 pick_button=localhost:6511 --video <ep>/qwen/run.mp4

    # demonstrations of one arm skill by its scripted expert, in the same executor (the drone flown by its policy):
    python scripts/run_cabinet_program.py --collect grasp_handle --door 0 --episodes 60 --seed 1 --record <dir>
    python scripts/run_cabinet_program.py --collect pick_button --episodes 60 --seed 2 --record <dir>
    python scripts/run_cabinet_program.py --export-scene <ep>      # scene.json + scene.png for plan_task_vlm.py

Two fahexa750_gripper and one hummingbird340_2dof_gripper fly freely; the arms' dynamics act on the airframes.

* drone: the robot's world-model-trained CTBR policy (scripts/train_aerial_waypoint_wm.py), given the reference
  point of its current subtask: moving along the segment for goto, fixed for hover. To the site `door_open` the
  reference follows the arc the held handle can follow about its hinge, the robot turning with the door.
* arm: grasp_handle / pick_button run that skill's ACT policy at 25 Hz from the robot's own cameras (or, with
  --expert / --collect, the scripted expert the demonstrations come from); ready moves the arm to its working
  posture with the gripper open, hold keeps the joint targets and the squeeze, release opens the gripper.
* a named site becomes a base pose when its subtask starts, from where the robot's gripper and the handle / the
  button are then (aetos_multiam/planning/cabinet.py: site_goal).
* a handle and the button are held by contact and friction alone: nothing is attached to anything, no force is
  added, the doors turn on their hinges only because a gripper pulls them. Every contact is simulated. The drives
  are the robots' own except the finger gains (scripts/cabinet_skill_robots.py: assumed, and why).

Writes <video>, and next to it run.json (per-subtask outcome, tracking errors, doors, button), run.npz (time
series) and one mp4 per learned skill with the acting robot's two camera views.
"""
import argparse
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMNI_DRONES_HYDRA_SEARCHPATH", str(REPO / "cfg"))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--scene", default=None, help="scene.json (omit: the env's own layout)")
p.add_argument("--program", default=None, help="program.json (omit: the reference plan, compiled)")
p.add_argument("--arm-policy", nargs="+", default=[], metavar="SKILL=HOST:PORT")
p.add_argument("--expert", action="store_true", help="learned skills without a server run their scripted expert")
p.add_argument("--export-scene", default=None, metavar="DIR", help="write what a planner is given of this scene (scene.json, scene.png) and stop")
p.add_argument("--collect", choices=["grasp_handle", "pick_button"], default=None, help="repeat one skill instead of running a program")
p.add_argument("--door", type=int, choices=[0, 1], default=0, help="--collect grasp_handle: which door")
p.add_argument("--episodes", type=int, default=10, help="--collect: attempts")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--record", default=None, metavar="DIR", help="save every successful expert episode as DIR/<skill>/epNNNN.npz")
p.add_argument("--stop-after", default=None, help="subtask id: end the run when it has finished")
p.add_argument("--retries", type=int, default=2, help="a learned grasp that missed: open, back to ready and again, this many times")
p.add_argument("--skill-margin", type=float, default=0.5, help="s a learned skill runs beyond its demonstrations' length")
p.add_argument("--skill-extra", type=float, default=3.0, help="s more a learned skill may run while its fingers are still closing")
p.add_argument("--timeout", type=float, default=8.0, help="seconds a subtask may overrun its nominal time before the run aborts")
p.add_argument("--settle", type=float, default=2.0, help="seconds simulated after the last subtask")
p.add_argument("--video", default=None)
p.add_argument("--out", default=None, help="directory for run.json / run.npz (default: next to the video or the program)")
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

from cabinet_skill_robots import (  # noqa: E402
    DRONE_STATE_NAMES, ROBOTS, SKILLS as LEARNED, TASKS, TOOL_LINK1_M, hexa_arm_posture)

POSTURE_RATE = 0.6   # rad/s, ready
ACT_DT = 0.04
#: scripted experts: (phase, seconds)
PHASES = {"grasp_handle": (("reach", 3.0), ("settle", 0.5), ("close", 1.0), ("hold", 1.0)),
          "pick_button": (("centre", 1.5), ("close", 1.5), ("hold", 0.5))}
#: --record: where the base stops relative to the nominal site, base yaw frame, m (uniform, +-)
ARRIVE_JITTER = {"handle_base": (0.02, 0.006, 0.02), "button_base": (0.015, 0.002, 0.0015)}
GRASP_NEAR = {"grasp_handle": 0.035, "pick_button": 0.025}  # the grasped thing's centre from the gripper centre, m
HANDLE_SHORT_M = 0.02
HOLD_NEAR = {"door": 0.06, "button": 0.04}
CAMERA_WIDE = ((2.0, -9.6, 4.3), (0.0, -0.6, 1.0))
CAMERA_CLOSE = ((1.7, -5.6, 2.7), (0.0, 0.0, 1.3))

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=[
        "task=AerialCabinetGrasp", "headless=true", "++task.env.num_envs=1", "++task.env.max_episode_length=10000000",
        "++task.sim.dt=0.004", "++task.sim.substeps=4", "++task.drone_action=ctbr", "++task.filter_grasp_contacts=false"])
OmegaConf.resolve(cfg)
OmegaConf.set_struct(cfg, False)
app = init_simulation_app(cfg)

try:
    import numpy as np
    import torch
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics
    from scipy.spatial.transform import Rotation as R

    from omni_drones.utils.torch import euler_to_quaternion, quat_rotate_inverse, quaternion_to_rotation_matrix
    from omni_drones.views import RigidPrimView
    from aetos_multiam.compat import physics_sim_view
    from aetos_multiam.environments import make as make_env
    from aetos_multiam.environments.single.aerial_waypoint_track import (
        ARM_LOOKAHEAD, EXO_DIM, LOOKAHEAD, S_POS, S_RATE, S_ROT, S_VEL, STATE_DIM, X_REF_POS, X_REF_VEL, FlightPolicy)
    from aetos_multiam.planning import cabinet as plan
    from aetos_multiam.planning.cabinet import (
        BUTTON_CAP_Z_M, DOOR_OPEN_FRACTION, DOOR_PEAK_SPEED, POSTURE_S, SETTLE_S, SKILL_S, move_seconds, rz, site_goal, wrap)
    from aetos_multiam.planning.handover import quintic

    rng = np.random.default_rng(args.seed)
    env = make_env("AerialCabinetGrasp", cfg, headless=True)
    td = env.reset()
    dev, origin = env.device, env.envs_positions[0]
    origin_np = origin.cpu().numpy()
    dt = float(env.sim.get_physics_dt()) * env.substeps
    stage = env.sim.stage if hasattr(env.sim, "stage") else __import__("omni.usd").usd.get_context().get_stage()
    cabinet, button = env.cabinet, env.button
    env_ids = torch.arange(1, device=dev)
    G = 9.81

    scene = json.loads(Path(args.scene).read_text()) if args.scene else plan.scene_from_env(env)
    objects = {o["name"]: o for o in scene["objects"]}
    doors = {o["name"]: o["door"] for o in scene["objects"] if "door" in o}
    button_name = next(o["name"] for o in scene["objects"] if o.get("movable"))
    cab_obj = next(o for o in scene["objects"] if o.get("fixture"))
    robots = [r["name"] for r in scene["robots"]]
    servers = dict(x.split("=") for x in args.arm_policy)

    # -- the program ---------------------------------------------------------------------------------------
    def sub(i, rb, drone, site, ref, speed, arm, o="", done="arrived", deps=(), **kw):
        return dict(id=i, robot=rb, deps=list(deps), drone=dict(skill=drone, site=site, reference=ref, speed=speed),
                    arm=dict(skill=arm, object=o), done_when=done, **kw)

    if args.collect == "grasp_handle":
        rb, d = robots[args.door], [n for n, k in doors.items() if k == args.door][0]
        tasks, last = [], []
        for r in range(args.episodes):
            tasks += [sub(f"r{r}_approach", rb, "goto", "handle_standoff", d, "normal" if r else "fast", "ready", deps=last, _hook="reset_door"),
                      sub(f"r{r}_close_in", rb, "goto", "handle_base", d, "slow", "ready", deps=[f"r{r}_approach"]),
                      sub(f"r{r}_grasp", rb, "hover", "handle_base", d, "slow", "grasp_handle", d, "grasped", deps=[f"r{r}_close_in"]),
                      sub(f"r{r}_release", rb, "hover", "handle_base", d, "slow", "release", d, "released", deps=[f"r{r}_grasp"])]
            last = [f"r{r}_release"]
        program = dict(task="AerialCabinetGrasp", robots=robots, subtasks=tasks)
    elif args.collect == "pick_button":
        rb = robots[2]
        tasks, last = [sub("stage", rb, "goto", "cabinet_front", cab_obj["name"], "fast", "ready")], ["stage"]
        for r in range(args.episodes):
            tasks += [sub(f"r{r}_above", rb, "goto", "button_above", button_name, "slow", "ready", deps=last, _hook="reset_button"),
                      sub(f"r{r}_descend", rb, "goto", "button_base", button_name, "slow", "ready", deps=[f"r{r}_above"]),
                      sub(f"r{r}_pick", rb, "hover", "button_base", button_name, "slow", "pick_button", button_name, "grasped", deps=[f"r{r}_descend"]),
                      sub(f"r{r}_lift", rb, "goto", "button_above", button_name, "slow", "hold", button_name, deps=[f"r{r}_pick"]),
                      sub(f"r{r}_lower", rb, "goto", "button_base", button_name, "slow", "hold", button_name, deps=[f"r{r}_lift"]),
                      sub(f"r{r}_release", rb, "hover", "button_base", button_name, "slow", "release", button_name, "released", deps=[f"r{r}_lower"])]
            last = [f"r{r}_release"]
        program = dict(task="AerialCabinetGrasp", robots=robots, subtasks=tasks)
    elif args.program:
        program = json.loads(Path(args.program).read_text())
    else:
        ref_plan = plan.reference_plan(scene)
        errs = plan.validate_plan(ref_plan, scene)
        assert not errs, errs
        program = plan.compile_plan(ref_plan, scene)
    subtasks = {e["id"]: e for e in program["subtasks"]}
    assert program["robots"] == robots, (program["robots"], robots)
    expert_ok = args.expert or args.collect is not None

    # -- the cabinet and the button as the executor sees them ------------------------------------------------
    def handle(dd, f):
        return np.array(cabinet.handle_position(dd, f), float)

    def out_yaw(dd, f):
        n = cabinet.handle_normal(dd, f)
        return math.atan2(n[1], n[0])

    def door_fraction():
        return cabinet.get_door_open_fraction()[0].cpu().numpy().astype(float)

    button_views = [button._view]
    for body in button.root_body_names[1:]:
        view = RigidPrimView(f"{env.env_ns}/env_.*/{button.name}/{body}", reset_xform_properties=False)
        view.initialize(physics_sim_view(env.sim))
        button_views.append(view)

    def button_pos():
        return button._view.get_world_poses()[0].reshape(-1, 3)[0].cpu().numpy().astype(float) - origin_np

    def cap():
        return button_pos() + (0.0, 0.0, BUTTON_CAP_Z_M)

    # -- robots ------------------------------------------------------------------------------------------
    bots = []
    for i, am in enumerate(env.aerial_manipulators):
        preset = scene["robots"][i]["preset"]
        rcfg = ROBOTS[preset]
        view = am.drone._view
        dofs = list(view._dof_names)
        n = len(rcfg["arm"])
        idx = torch.tensor([dofs.index(x) for x in (*rcfg["arm"], *rcfg["gripper"])], device=dev)
        for joint, (kp, kd) in rcfg["gains"].items():
            view.set_gains(kps=torch.full((1, 1), kp, device=dev), kds=torch.full((1, 1), kd, device=dev),
                           joint_indices=torch.tensor([dofs.index(joint)], device=dev))
        names = [x.split("/")[-1] for x in view.body_names]
        rc = env.rate_controllers[i]
        hover = float(am.drone.params["mass"]) * G / rc.max_total_thrust
        ready = torch.tensor(np.asarray(rcfg["ready"]), dtype=torch.float32, device=dev)
        b = dict(name=robots[i], i=i, cfg=rcfg, preset=preset, am=am, drone=am.drone, view=view, idx=idx, n=n, ng=len(rcfg["gripper"]),
                 g=names.index(rcfg["link"]), base=names.index("base_link"), L=len(names), names=names, rc=rc, hover=hover,
                 actor=FlightPolicy(REPO / rcfg["drone_policy"], dev), last_action=torch.tensor([[0.0, 0.0, 0.0, 2 * hover - 1]], device=dev),
                 ready=ready, arm_target=torch.cat([ready, torch.tensor([rcfg["open"]], device=dev)]), arm_goal=None,
                 hexa=preset.startswith("fahexa"), cur=None, seg=None, t0=0.0, ref=None, cams={}, act_k=-1, odom0=None, frames=[],
                 held=None, lost=None, rec=None)
        bots.append(b)
    conns = {}
    if servers:
        from multiprocessing.connection import Client

        for skill, addr in servers.items():
            host, port = addr.split(":")
            conns[skill] = Client((host, int(port)))

    def joint_targets(b, cmd):  # arm command (arm joints, then the gripper's one number) -> a target per driven joint
        return torch.cat([cmd[:b["n"]], cmd[b["n"]].repeat(b["ng"])]).reshape(1, 1, -1)

    def drone_state(b):
        return b["drone"].get_state()[0, 0, :13]  # position relative to the env origin

    def base_pose(b):
        st = drone_state(b).cpu().numpy()
        return st[:3].astype(float), float(R.from_quat(np.roll(st[3:7], -1)).as_euler("zyx")[0])

    def link_pose(b, k):
        lt = b["view"]._physics_view.get_link_transforms().reshape(-1, b["L"], 7)[0, k].cpu().numpy().astype(float)
        return lt[:3] - origin_np, R.from_quat(lt[3:7])

    def grip_point(b):  # the gripper centre, relative to the env origin
        pos, rot = link_pose(b, b["g"])
        return pos + rot.apply(b["cfg"]["point"])

    def joints(b):  # arm joint positions, then the gripper's one number (the fingers' mean)
        q = b["view"].get_joint_positions().reshape(-1, b["view"].num_dof)[0, b["idx"]]
        return torch.cat([q[:b["n"]], q[b["n"]:].mean(0, keepdim=True)])

    def grip(b):
        return float(joints(b)[b["n"]])

    def opened(b):
        return abs(grip(b) - b["cfg"]["open"]) < (0.004 if b["hexa"] else 0.06)

    def target_point(b, name):  # what the gripper closes on: a door's handle centre, or the button's cap
        if name in doors:
            return handle(doors[name], door_fraction()[doors[name]])
        return cap()

    def miss(b, name):
        d = target_point(b, name) - grip_point(b)
        return float(np.linalg.norm(d[:2] if name in doors else d))  # a handle is a long upright bar

    def grasped(b, name):
        lo, hi = b["cfg"]["held"]
        return lo < grip(b) < hi and miss(b, name) < HOLD_NEAR["door" if name in doors else "button"]

    # -- initial state: as the planner was told ------------------------------------------------------------
    for _ in range(10):
        env.sim.step(False)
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
    if args.collect == "pick_button":
        cabinet.reset_doors(env_ids, open_fraction=DOOR_OPEN_FRACTION)
    elif args.collect == "grasp_handle" and args.door == 1:
        cabinet.set_door_open_fraction(env_ids, 0, DOOR_OPEN_FRACTION)
    env.sim.step(False)
    button_home = [(v.get_world_poses()[0].reshape(-1, 3)[0].clone(), v.get_world_poses()[1].reshape(-1, 4)[0].clone()) for v in button_views]

    # -- lights: the bay's one light is a sun straight down, which the cabinet's top keeps out of every compartment ---
    UsdLux.DomeLight.Define(stage, "/World/VideoLights/dome").CreateIntensityAttr(400.0)
    for c, (_, z_top) in enumerate(cabinet.compartment_z):
        x, y, z = cabinet.to_parent((sum(cabinet.interior_x) / 2.0,
                                     cabinet.interior_y[0] + 0.25 * (cabinet.interior_y[1] - cabinet.interior_y[0]), z_top - 0.02))
        lamp = UsdLux.SphereLight.Define(stage, f"/World/VideoLights/compartment_{c}")
        lamp.CreateRadiusAttr(0.03)
        lamp.CreateIntensityAttr(60000.0)
        UsdGeom.Xformable(lamp).AddTranslateOp().Set(Gf.Vec3d(float(origin[0]) + x, float(origin[1]) + y, z + float(origin[2])))

    # -- each robot's cameras: wrist on the gripper's link, base on the airframe -----------------------------
    # Given in world terms with the arm in its ready posture and turned into the link's frame once, here.
    def _look(eye, target, up):
        z = np.asarray(eye, float) - np.asarray(target, float)
        z /= np.linalg.norm(z)
        x = np.cross(up, z)
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(z, x), z], 1)   # USD camera: looks along -z, +y up

    need_cams = bool(servers) or bool(args.record)
    if need_cams:
        from aetos_multiam.compat import Camera

        env_prim = stage.GetPrimAtPath("/World/envs/env_0")
        bodies = [x for x in Usd.PrimRange(env_prim) if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        for b in bots:
            bp, brot = link_pose(b, b["base"])
            fwd, left, up = (brot.apply(e) for e in np.eye(3))
            gp = grip_point(b)
            lrot = link_pose(b, b["g"])[1]
            for cam_name, k in (("wrist", b["g"]), ("base", b["base"])):
                lp, lq = link_pose(b, k)
                if b["hexa"]:
                    f = lrot.apply((1.0, 0.0, 0.0))     # along the fingers
                    if cam_name == "wrist":
                        eye, target, upv = gp - 0.30 * f + 0.10 * up, gp + 0.05 * f, up
                    else:
                        eye, target, upv = bp - 0.25 * fwd + 0.30 * left + 0.45 * up, bp + 0.70 * fwd + 0.10 * left + 0.25 * up, up
                else:
                    f = lrot.apply((0.0, 0.0, 1.0))     # along the tool, downwards
                    if cam_name == "wrist":
                        eye, target, upv = gp - 0.16 * f - 0.06 * fwd, gp + 0.03 * f, -fwd
                    else:
                        eye, target, upv = bp + 0.12 * fwd - 0.03 * up, bp - 0.38 * up, fwd
                prim = min((x for x in bodies if x.GetName() == b["names"][k] and f"/am_{b['i']}_" in x.GetPath().pathString),
                           key=lambda x: len(x.GetPath().pathString))
                path = f"{prim.GetPath().pathString}/{cam_name}_cam"
                Rl = lq.as_matrix().T
                qx, qy, qz, qw = R.from_matrix(Rl @ _look(eye, target, upv)).as_quat()
                rcam = UsdGeom.Camera.Define(stage, path)
                rcam.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in Rl @ (eye - lp)]))
                rcam.AddOrientOp().Set(Gf.Quatf(float(qw), float(qx), float(qy), float(qz)))
                rcam.CreateFocalLengthAttr(12.0)
                rcam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 50.0))
                b["cams"][cam_name] = Camera(prim_path=path, resolution=tuple(args.image_size))
        for b in bots:
            for c in b["cams"].values():
                c.initialize()
                c.add_distance_to_image_plane_to_frame()
    for b in bots:
        kps, kds = (g.reshape(-1)[b["idx"]].tolist() for g in b["view"].get_gains())
        print(f"[run] {b['name']} ({b['preset']}) drives: kp {np.round(kps, 1).tolist()} kd {np.round(kds, 1).tolist()} max effort "
              f"{np.round(b['view'].get_max_efforts().reshape(-1)[b['idx']].tolist(), 1).tolist()}", flush=True)

    vp = frames_dir = alpha_frames = None
    cam_w, cam_goal = 0.0, 0.0
    if args.video or args.frames:
        import shutil
        import subprocess

        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        vp = get_active_viewport()
        cs = ViewportCameraState("/OmniverseKit_Persp", vp)

        def set_camera(w):
            eye, target = ((1.0 - w) * np.array(CAMERA_WIDE[k]) + w * np.array(CAMERA_CLOSE[k]) for k in range(2))
            cs.set_position_world(Gf.Vec3d(float(origin[0]) + eye[0], float(origin[1]) + eye[1], eye[2]), True)
            cs.set_target_world(Gf.Vec3d(float(origin[0]) + target[0], float(origin[1]) + target[1], target[2]), True)

        set_camera(1.0 if args.collect == "pick_button" else 0.0)
        if args.frames:
            frames_dir = Path(args.frames)
            frames_dir.mkdir(parents=True, exist_ok=True)
            vp.resolution = tuple(args.frames_size)
            if args.frames_transparent:
                from aetos_multiam.utils.transparent_frames import TransparentFrames

                alpha_frames = TransparentFrames(stage, env.sim, vp, frames_dir, [button._view, cabinet._view, *[b["view"] for b in bots]],
                                                 args.frames_keep, args.frames_settle)
        else:
            frames_dir = Path(args.video).with_suffix("")
            shutil.rmtree(frames_dir, ignore_errors=True)
            frames_dir.mkdir(parents=True)
    if args.export_scene:
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState

        out_dir = Path(args.export_scene)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scene.json").write_text(json.dumps(scene, indent=1))
        vp = get_active_viewport()
        cs = ViewportCameraState("/OmniverseKit_Persp", vp)
        eye, target = CAMERA_WIDE
        cs.set_position_world(Gf.Vec3d(float(origin[0]) + eye[0], float(origin[1]) + eye[1], eye[2]), True)
        cs.set_target_world(Gf.Vec3d(float(origin[0]) + target[0], float(origin[1]) + target[1], target[2]), True)
        for _ in range(30):
            env.sim.render()
        capture_viewport_to_file(vp, str(out_dir / "scene.png"))
        for _ in range(10):
            env.sim.render()
        print(f"[run] scene: {out_dir}/scene.json, scene.png", flush=True)
        raise SystemExit(0)
    for _ in range(10):
        env.sim.render()

    # -- skills --------------------------------------------------------------------------------------------
    HORIZON = max(max(LOOKAHEAD), max(ARM_LOOKAHEAD)) + 1

    def world(b, e):
        """What site_goal needs for this subtask's site, measured now."""
        pos, yaw = base_pose(b)
        w = dict(base_pos=pos, base_yaw=yaw, grip=rz(-yaw, grip_point(b) - pos), home_pos=b["home"][0], home_yaw=b["home"][1],
                 front=cab_obj["position"], front_yaw=math.radians(cab_obj["front_yaw_deg"]), cap=cap())
        ref = e["drone"]["reference"]
        if ref in doors:
            dd, f = doors[ref], door_fraction()[doors[ref]]
            w.update(handle=handle(dd, f), handle_out=out_yaw(dd, f))
        return w

    def resolve(b, e):
        """The subtask's reference segment, from the robot's current reference to the site as it is now."""
        p0, y0 = b["ref"]
        p0 = np.asarray(p0, float)
        d = e["drone"]
        if d["skill"] == "hover":
            return dict(p0=p0, y0=y0, p1=p0, y1=y0, dur=SKILL_S.get(e["arm"]["skill"], SETTLE_S))
        if d["site"] == "door_open":
            # the robot, as it holds the handle now, turned about the hinge with the door
            dd = doors[d["reference"]]
            f0 = float(door_fraction()[dd])
            pn, yn = base_pose(b)
            rel = rz(-yn, handle(dd, f0) - pn)
            h0 = out_yaw(dd, f0)

            def path(u):
                f = f0 + (DOOR_OPEN_FRACTION - f0) * u
                yaw = yn + wrap(out_yaw(dd, f) - h0)
                # ... starting from the reference the robot has, not from where it happens to be
                return handle(dd, f) - rz(yaw, rel) + (1.0 - u) * (p0 - pn), yaw + (1.0 - u) * wrap(y0 - yn)

            pts = np.array([path(u)[0] for u in np.linspace(0.0, 1.0, 60)])
            length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            p1, y1 = path(1.0)
            return dict(p0=p0, y0=y0, p1=p1, y1=y1, dur=max(2.0, length * 1.875 / DOOR_PEAK_SPEED), path=path)
        p1, y1 = site_goal(d["site"], world(b, e))
        if args.record and d["site"] in ARRIVE_JITTER:
            e["_jitter"] = rng.uniform(-1.0, 1.0, 3) * ARRIVE_JITTER[d["site"]]
            p1 = p1 + rz(y1, e["_jitter"])
        y1 = y0 + wrap(y1 - y0)
        return dict(p0=p0, y0=y0, p1=np.asarray(p1, float), y1=y1, dur=move_seconds(p0, p1, y0, y1, d["speed"]))

    def reference(b, t, k=0):
        """(position, yaw) of the robot's reference k control steps from now."""
        s = b["seg"]
        if b["cur"] is None or s is None:
            return b["ref"]
        u = float(quintic((t - b["t0"] + k * dt) / max(s["dur"], 1e-6)))
        if "path" in s:
            return s["path"](u)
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

    def min_jerk(u):
        u = min(max(u, 0.0), 1.0)
        return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5

    def expert(b, e, tau):
        """The scripted expert's arm command (arm joints, gripper) at time tau into the skill."""
        skill, x = e["arm"]["skill"], e.setdefault("_x", {})
        pos, rot = link_pose(b, b["base"])
        gb = rot.inv().apply(grip_point(b) - pos)                      # gripper centre, body frame
        tb = rot.inv().apply(target_point(b, e["arm"]["object"]) - pos)  # what it closes on, body frame
        o, c = b["cfg"]["open"], b["cfg"]["close"]
        if skill == "grasp_handle":
            # the level gripper is brought onto the handle in the arm's plane (forward, up); sideways is the drone's
            g = gb[[0, 2]]
            if not x:
                x.update(g0=g.copy(), corr=np.array([0.75, 0.25]) - g, q=b["arm_target"][:b["n"]].cpu().numpy())
                x["c0"] = x["corr"].copy()
            # the bar is taken HANDLE_SHORT_M short of the gripper centre: with the centre on it the fingertips touch the door
            # ... and never further than the reach the skill starts from allows: a blocked gripper pushes the drone back, and
            # following the handle from there would push harder
            goal = np.clip(tb[[0, 2]] - (HANDLE_SHORT_M, 0.0) - x["g0"], (0.0, -0.05), (plan.REACH_M + 0.04, 0.05))
            des = x["g0"] + min_jerk(tau / 3.0) * goal
            if 0.0 < tau < 3.5:  # the arm sags under its own weight: close the loop on where the gripper is
                x["corr"] = np.clip(x["corr"] + 0.06 * (des - g), x["c0"] - 0.04, x["c0"] + 0.04)
            try:
                x["q"] = hexa_arm_posture(*(des + x["corr"]))
            except ValueError:
                pass
            return np.array([*x["q"], o + min_jerk((tau - 3.5) / 1.0) * (c - o)])
        # pick_button: the upright tool is moved along the body's x by swinging its first link; the rest is the drone's
        if not x:
            x.update(r1=float(b["arm_target"][0]))
        if tau < 1.5:
            x["r1"] = float(np.clip(x["r1"] + np.clip(0.25 * (tb[0] - gb[0]) / TOOL_LINK1_M, -0.03, 0.03), -0.6, 0.6))
        return np.array([x["r1"], -x["r1"], o + min_jerk((tau - 1.5) / 1.5) * (c - o)])

    def arm_step(b, e, tau):
        """One 25 Hz step of a learned skill: joints + the drone's own odometry + its cameras -> joint targets."""
        skill = e["arm"]["skill"]
        st = drone_state(b).cpu().numpy()
        rot = R.from_quat(np.roll(st[3:7], -1))
        pos, yaw = st[:3].astype(float), float(rot.as_euler("zyx")[0])
        if b["odom0"] is None:
            b["odom0"] = (pos, yaw)
            if skill in conns:
                conns[skill].send("reset")
        p0, y0 = b["odom0"]
        dstate = [*R.from_euler("z", -y0).apply(pos - p0), (yaw - y0 + math.pi) % (2 * math.pi) - math.pi,
                  *rot.inv().apply(st[7:10]), rot.inv().apply(st[10:13])[2]]
        q = joints(b).cpu().numpy()
        ims = images(b) if b["cams"] else {}
        if ims:
            b["frames"].append(np.hstack([ims[n] for n in b["cams"]]))
        if skill in conns:
            conns[skill].send({"state": q.tolist() + [float(v) for v in dstate], "shape": (args.image_size[1], args.image_size[0]),
                               **{n: im.tobytes() for n, im in ims.items()}})
            cmd = np.asarray(conns[skill].recv()[:b["n"] + 1], dtype=np.float32)
        else:
            cmd = expert(b, e, tau).astype(np.float32)
            if args.record:
                rec = b["rec"] = b["rec"] or {k: [] for k in ("q", "action", "drone_state", *(f"image_{n}" for n in ims))}
                rec["q"].append(q.astype(np.float32))
                rec["action"].append(cmd)
                rec["drone_state"].append(np.asarray(dstate, np.float32))
                for n, im in ims.items():
                    rec[f"image_{n}"].append(im)
        b["arm_target"] = torch.as_tensor(cmd, dtype=torch.float32, device=dev)

    saved = {s: len(list((Path(args.record) / s).glob("ep*.npz"))) if args.record else 0 for s in LEARNED}

    def end_skill(b, e, ok, tries):
        skill = e["arm"]["skill"]
        if args.video and b["frames"]:
            import imageio_ffmpeg

            fr = b["frames"]
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{fr[0].shape[1]}x{fr[0].shape[0]}", "-r", "25", "-i", "-", "-pix_fmt", "yuv420p",
                            str(Path(args.video).parent / f"skill_{e['id']}_{skill}_{b['name']}_try{tries + 1}.mp4")],
                           input=b"".join(np.ascontiguousarray(x).tobytes() for x in fr), check=True)
        if args.record and ok and b["rec"]:
            out = Path(args.record) / skill
            out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / f"ep{saved[skill]:04d}.npz", **{k: np.stack(v) for k, v in b["rec"].items()}, success=True,
                                phase_names=np.array([n for n, _ in PHASES[skill]]), fps=1.0 / ACT_DT, skill=skill, robot=b["preset"],
                                drone_state_names=np.array(DRONE_STATE_NAMES), joint_names=np.array([*b["cfg"]["arm"], b["cfg"]["gripper"][0]]),
                                object=e["arm"]["object"], arrive_jitter=np.asarray(subtasks.get(e["deps"][-1] if e["deps"] else "", {}).get("_jitter", np.zeros(3))))
            b["last_ep"] = (skill, out / f"ep{saved[skill]:04d}.npz")
            saved[skill] += 1
        b["frames"], b["rec"] = [], None

    def hook(name):
        if name == "reset_door":  # --collect grasp_handle: every attempt starts on a shut door
            cabinet.set_door_open_fraction(env_ids, args.door, 0.0)
        elif name == "reset_button":  # --collect pick_button: the button back on its shelf, somewhere near its place
            off = torch.tensor([*rng.uniform(-0.03, 0.03, 2), 0.0], dtype=torch.float32, device=dev)
            for v, (pos, quat) in zip(button_views, button_home):
                v.set_world_poses((pos + off).reshape(1, 3), quat.reshape(1, 4))
                v.set_velocities(torch.zeros(1, 6, device=dev))

    # -- run -----------------------------------------------------------------------------------------------
    status = {i: "pending" for i in subtasks}
    events = []
    log = {k: [] for k in ("t", "doors", "button", *(f"{r}_{q}" for r in robots for q in ("pos", "ref", "err", "grip", "quat", "arm_q", "holds", "fingers", "arm_cmd", "gp", "act")))}
    t, step, frame, outcome = 0.0, 0, 0, "completed"
    min_sep = float("inf")
    tail = None
    counts = {s: [0, 0] for s in LEARNED}  # skill -> [ok, attempts]

    def finish(e, how):
        status[e["id"]] = "done"
        b = bots[robots.index(e["robot"])]
        if b["seg"] is not None:
            b["ref"] = (b["seg"]["p1"], b["seg"]["y1"])
        b["cur"], b["seg"], b["arm_goal"] = None, None, None
        events.append(dict(id=e["id"], robot=e["robot"], drone=e["drone"]["skill"], site=e["drone"]["site"], arm=e["arm"]["skill"],
                           start=round(e["_t0"], 2), end=round(t, 2), result=how, pos_err_cm=round(e.get("_err", 0.0) * 100, 1),
                           **{k[1:]: v for k, v in e.items() if k in ("_tries", "_note")}))
        print(f"[run] {t:6.2f}s {e['robot']} {e['id']:14s} {how} (took {t - e['_t0']:.1f}s)" + (f" [{e['_note']}]" if "_note" in e else ""), flush=True)

    def stalled(b):  # the fingers have not moved over the last 0.3 s
        g = log[f"{b['name']}_grip"]
        n = int(0.3 / dt)
        return len(g) > n and abs(g[-1] - g[-n]) < 0.02 * abs(b["cfg"]["close"] - b["cfg"]["open"])

    while outcome == "completed":
        # start what can start
        for e in program["subtasks"]:
            b = bots[robots.index(e["robot"])]
            if status[e["id"]] != "pending" or b["cur"] is not None or not all(status[d] == "done" for d in e["deps"]):
                continue
            if next(x for x in program["subtasks"] if x["robot"] == e["robot"] and status[x["id"]] == "pending") is not e:
                continue
            skill = e["arm"]["skill"]
            if skill in LEARNED and skill not in conns and not expert_ok:
                outcome = f"stopped: no arm policy given for {skill}"
                break
            if "_hook" in e:
                hook(e["_hook"])
            b["cur"], e["_t0"], status[e["id"]] = e, t, "running"
            b["odom0"], b["act_k"], b["frames"], b["seg"], b["rec"] = None, -1, [], None, None
            before = b["arm_target"][:b["n"]].clone()
            b["arm_goal"] = None
            if skill == "ready":
                b["arm_goal"] = b["ready"]
                b["arm_target"][b["n"]] = b["cfg"]["open"]
            elif skill == "hold":
                b["arm_target"][b["n"]] = b["cfg"]["close"]  # keep squeezing, whatever the policy's last command was
            elif skill == "release":
                b["arm_target"][b["n"]] = b["cfg"]["open"]
                b["held"] = None
            # a goto whose posture changes: the arm gets there first, the drone holding its place
            moving = b["arm_goal"] is not None and float((b["arm_goal"] - before).abs().max()) > 0.05
            b["t0"] = t + (POSTURE_S if moving and e["drone"]["skill"] == "goto" else 0.0)
            if e["drone"]["site"] in ("button_above", "button_base"):
                cam_goal = 0.0 if args.frames else 1.0  # frames: the wide view throughout
            print(f"[run] {t:6.2f}s {e['robot']} {e['id']:14s} start: drone {e['drone']['skill']} {e['drone']['site']}, arm {skill}", flush=True)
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
                    print(f"[run] {t:6.2f}s {b['name']} {b['cur']['id']:14s} goal {np.round(s['p1'], 3).tolist()} yaw {math.degrees(s['y1']):.0f} deg, {s['dur']:.1f}s", flush=True)

        # arm skills: one step every 40 ms of simulated time, from freshly rendered cameras
        acting = [b for b in bots if b["cur"] and b["seg"] is not None and b["cur"]["arm"]["skill"] in LEARNED
                  and 0 <= t - b["t0"] < SKILL_S[b["cur"]["arm"]["skill"]] + (args.skill_margin if b["cur"]["arm"]["skill"] in conns else 0.0) + b["cur"].get("_extra", 0.0)
                  and int((t - b["t0"]) / ACT_DT) > b["act_k"]]
        if acting:
            if any(b["cams"] for b in acting):
                env.sim.render()
            for b in acting:
                b["act_k"] = int((t - b["t0"]) / ACT_DT)
                arm_step(b, b["cur"], b["act_k"] * ACT_DT)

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

        fr_now = door_fraction()
        log["t"].append(t)
        log["doors"].append(fr_now)
        log["button"].append(button_pos())
        if button_pos()[2] < 0.5:
            outcome = "the button fell to the floor"
        for b in bots:
            full = drone_state(b).cpu().numpy()
            st = full[:3]
            held = b["held"] is not None and grasped(b, b["held"])
            log[f"{b['name']}_pos"].append(st)
            log[f"{b['name']}_quat"].append(full[3:7])
            log[f"{b['name']}_arm_q"].append(joints(b).cpu().numpy())
            log[f"{b['name']}_ref"].append(reference(b, t)[0])
            log[f"{b['name']}_err"].append(errs[b["name"]][0])
            log[f"{b['name']}_grip"].append(grip(b))
            log[f"{b['name']}_fingers"].append(b["view"].get_joint_positions().reshape(-1)[b["idx"][b["n"]:]].cpu().numpy())
            log[f"{b['name']}_arm_cmd"].append(b["arm_target"].cpu().numpy())
            log[f"{b['name']}_gp"].append(grip_point(b))
            log[f"{b['name']}_act"].append(b["last_action"][0].cpu().numpy())
            log[f"{b['name']}_holds"].append(held)
            tilt = 1.0 - 2.0 * (full[4] ** 2 + full[5] ** 2)
            if not np.isfinite(st).all() or st[2] < 0.25 or tilt < 0.5:
                outcome = f"{b['name']} crashed"
            # something held that is no longer in the gripper: nothing that follows makes sense without it
            b["lost"] = None if held or b["held"] is None else (t if b["lost"] is None else b["lost"])
            if b["lost"] is not None and t - b["lost"] > 0.5 and args.collect:  # repeating one skill: on to the next try
                print(f"[run] {t:6.2f}s {b['name']} dropped {b['held']}", flush=True)
                if b.get("last_ep") and b["last_ep"][1].exists():  # a grasp that did not survive the lift is no demonstration
                    b["last_ep"][1].unlink()
                    saved[b["last_ep"][0]] -= 1
                b["held"], b["lost"], b["last_ep"] = None, None, None
            elif b["lost"] is not None and t - b["lost"] > 0.5:
                outcome = f"{b['held']} slipped out of {b['name']}'s gripper (gripper {miss(b, b['held']) * 1000:.0f} mm from it, fingers {grip(b):.4f})"
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                min_sep = min(min_sep, float(np.linalg.norm(base_pose(bots[i])[0] - base_pose(bots[j])[0])))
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
            if cam_w != cam_goal:
                cam_w = min(cam_goal, cam_w + 0.25 * dt * args.video_every)
                set_camera(min_jerk(cam_w))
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
                if tau < 0:  # back to ready after a miss
                    continue
                name = e["arm"]["object"]
                limit = SKILL_S[skill] + (args.skill_margin if skill in conns else 0.0) + e.get("_extra", 0.0)
                if tau < limit:
                    continue
                o, c = b["cfg"]["open"], b["cfg"]["close"]
                closing = abs(float(b["arm_target"][b["n"]]) - c) < 0.5 * abs(c - o) and not stalled(b)
                if skill in conns and (closing or abs(float(b["arm_target"][b["n"]]) - o) < 0.5 * abs(c - o)) and e.get("_extra", 0.0) < args.skill_extra:
                    e["_extra"] = e.get("_extra", 0.0) + 0.5  # a policy that is late
                    continue
                tries = e.get("_tries", 0)
                ok = grasped(b, name) and miss(b, name) < GRASP_NEAR[skill]
                why = f"gripper {miss(b, name) * 1000:.0f} mm from the {'handle' if name in doors else 'cap'}, fingers {grip(b):.4f}"
                counts[skill][0] += ok
                counts[skill][1] += 1
                end_skill(b, e, ok, tries)
                if ok:
                    b["held"], b["lost"] = name, None
                    e["_note"] = why
                    finish(e, "done")
                elif (tries < args.retries and skill in conns) or args.collect:
                    if args.collect:  # a failed attempt is not a demonstration: on to the next
                        e["_note"] = why
                        finish(e, f"{skill.upper()} MISSED")
                    else:
                        e["_tries"], e["_extra"], e["_x"] = tries + 1, 0.0, {}
                        b["arm_target"] = torch.cat([b["ready"], torch.tensor([o], device=dev)])
                        b["t0"], b["odom0"], b["act_k"] = t + 2.5, None, -1
                        print(f"[run] {t:6.2f}s {e['robot']} {e['id']:14s} {skill} missed ({why}); attempt {tries + 2}", flush=True)
                else:
                    e["_note"] = why
                    finish(e, f"{skill.upper()} FAILED")
                    outcome = f"{e['id']}: {skill} failed ({why})"
            elif skill == "release":
                if tau >= SKILL_S["release"] and (opened(b) or tau > SKILL_S["release"] + 2.0):
                    finish(e, "done" if opened(b) else "RELEASE FAILED")
                    if not opened(b):
                        outcome = f"{e['id']}: the gripper did not open"
            elif tau >= b["seg"]["dur"] and errs[b["name"]][0] < 0.05 and errs[b["name"]][1] < 0.15:
                if e["drone"]["site"] == "door_open":
                    f = float(fr_now[doors[e["drone"]["reference"]]])
                    e["_note"] = f"{e['drone']['reference']} open {f:.2f} of its travel"
                    if f < env.door_open_threshold:
                        finish(e, "DOOR NOT OPEN")
                        outcome = f"{e['id']}: the door did not follow ({e['_note']})"
                        continue
                finish(e, "done")
            elif tau > b["seg"]["dur"] + args.timeout:
                finish(e, f"TIMEOUT ({errs[b['name']][0] * 100:.1f} cm from the reference)")
                outcome = f"{e['id']}: timed out"
            if args.stop_after == e["id"] and status[e["id"]] == "done" and outcome == "completed":
                outcome = f"stopped after {e['id']}"

    fr_end = door_fraction()
    bpos = button_pos()
    front_xy = np.asarray(cab_obj["position"][:2], float)
    fy = math.radians(cab_obj["front_yaw_deg"])
    out_m = float(np.dot(bpos[:2] - front_xy, (math.cos(fy), math.sin(fy))))
    retr = next(b for b in bots if not b["hexa"])
    held_end = bool(retr["held"] == button_name and grasped(retr, button_name))
    doors_open = bool((fr_end >= env.door_open_threshold).all())
    home_err = {b["name"]: float(np.linalg.norm(base_pose(b)[0] - b["home"][0])) for b in bots}
    result = dict(
        outcome=outcome, success=bool(outcome == "completed" and doors_open and held_end and out_m > 0.5) if not args.collect else None,
        sim_time_s=round(t, 2), subtasks=events, not_run=[i for i, s in status.items() if s != "done"],
        tracking_error_cm={r: dict(mean=round(float(np.mean(log[f"{r}_err"])) * 100, 2), max=round(float(np.max(log[f"{r}_err"])) * 100, 2)) for r in robots},
        min_drone_separation_m=round(min_sep, 2), home_error_cm={k: round(v * 100, 1) for k, v in home_err.items()},
        doors_open_fraction=[round(float(v), 3) for v in fr_end], button=dict(position=[round(float(v), 3) for v in bpos], held=held_end, out_of_cabinet_m=round(out_m, 2)),
        learned_skills={s: dict(ok=c[0], attempts=c[1], by="policy" if s in conns else "scripted expert") for s, c in counts.items() if c[1]},
        grasp_model="contact and friction only; nothing is attached, no force is added, the doors turn only because a gripper pulls them")
    out = Path(args.frames) if args.frames else Path(args.out) if args.out else Path(args.video).parent if args.video else Path(args.program).parent if args.program else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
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
