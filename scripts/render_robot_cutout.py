"""A render of one aerial manipulator on a transparent background (RGBA PNG), for a figure.

    python scripts/render_robot_cutout.py --out out_dir

The robot is the one of its waypoint-tracking task, alone: everything else on the stage is hidden, and the
renderer writes zero alpha where nothing is. It is POSED, not flown: the airframe is held level and the arm is put
in --pose (its joint angles, rad; default: reaching forward and down, between the stowed posture and a grasp).
"""
import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMNI_DRONES_HYDRA_SEARCHPATH", str(REPO / "cfg"))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", required=True)
p.add_argument("--robot", default="amov950_airbot_bottom", help="amov950_airbot_bottom, iris650_soarm100, hummingbird340_2dof_gripper, uaquad600_gripper or fahexa750_gripper")
p.add_argument("--pose", type=float, nargs="+", action="append", default=None, help="arm joint angles, rad (repeat for several poses)")
p.add_argument("--blend", type=float, nargs="*", default=[0.6], help="without --pose: fractions of the way from the stowed posture to the grasp posture")
p.add_argument("--gripper", type=float, default=None, help="finger opening (default: open)")
p.add_argument("--views", nargs="*", default=None, help="subset of the views (default: all)")
p.add_argument("--size", type=int, nargs=2, default=[3840, 2880])
p.add_argument("--focal", type=float, default=50.0, help="focal length, mm (longer = flatter perspective)")
p.add_argument("--dome", type=float, default=350.0, help="dome light intensity")
p.add_argument("--key", type=float, default=900.0, help="key light intensity")
p.add_argument("--margin", type=float, default=0.06, help="empty border left around the robot, fraction of the image")
args = p.parse_args()

from arm_skill_robots import look_at  # noqa: E402  (scripts/arm_skill_robots.py)

# Per robot: its waypoint-tracking task, the arm's joints, the finger joints (each with the sign it opens in) and
# their opening, and the two arm postures --blend goes between: (file in aetos_multiam/data/aerial_transport with
# q_default and q_grasp) or the two postures themselves.
ROBOTS = {
    "amov950_airbot_bottom": dict(task="AerialWaypointTrackAirbot", arm=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                                  gripper={"endleft": 1.0, "endright": -1.0}, open=0.04, postures="airbot_default_pose.npz"),
    "iris650_soarm100": dict(task="AerialWaypointTrack", arm=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
                             gripper={"gripper": 1.0}, open=1.5, postures="so101_default_pose.npz"),
    # two arm joints, both pitching the arm forward; straight down (the posture it flies in) at zero
    "hummingbird340_2dof_gripper": dict(task="AerialWaypointTrackHummingbird", arm=["R1", "R2"],
                                        gripper={"finger_1": 1.0, "finger_2": 1.0, "finger_3": 1.0}, open=0.0,
                                        postures=((0.0, 0.0), (0.45, 0.45))),
    # arm on top, fingers up: its AerialHandover carry posture, and the one it drops the hammer from
    # (scripts/handover_skill_robots.py)
    "uaquad600_gripper": dict(task="AerialWaypointTrackUaquad",
                              arm=["arm_link1_yaw_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint", "arm_link4_pitch_joint"],
                              gripper={"arm_lfinger_joint": 1.0, "arm_rfinger_joint": 1.0}, open=0.05,
                              postures=((0.0, 0.3, 0.2, 1.4), (0.0, -0.3, -0.3, 0.26))),    # arm on top, planar 3R + wrist roll: folded back, and its AerialCabinetGrasp working posture (gripper 0.75 m
    # ahead of the base and 0.25 m above it; hexa_arm_posture in scripts/cabinet_skill_robots.py)
    "fahexa750_gripper": dict(task="AerialWaypointTrackFahexa",
                              arm=["arm_link1_pitch_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint", "arm_link4_roll_joint"],
                              gripper={"arm_lfinger_joint": 1.0, "arm_rfinger_joint": 1.0}, open=0.045,
                              postures=((0.4748, 0.6078, 0.133, 0.0), (1.4985, 1.0415, -0.457, 0.0))),
}
ROBOT = ROBOTS[args.robot]

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=[
        f"task={ROBOT['task']}", "headless=true", "++task.env.num_envs=1", "++task.visuals=true",
        "++task.env.max_episode_length=1000000"])
OmegaConf.resolve(cfg)
OmegaConf.set_struct(cfg, False)
app = init_simulation_app(cfg)

try:
    import carb
    import numpy as np
    import torch
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from PIL import Image
    from scipy.ndimage import binary_erosion
    from scipy.spatial.transform import Rotation as R
    from pxr import Gf, Usd, UsdGeom, UsdLux
    import omni.usd

    from aetos_multiam.environments import make as make_env

    env = make_env("AerialWaypointTrack", cfg, headless=True)
    env.reset()
    dev = env.device
    view = env.am.drone._view
    dofs = list(view._dof_names)
    idx = torch.tensor([dofs.index(n) for n in (*ROBOT["arm"], *ROBOT["gripper"])], device=dev)
    if isinstance(ROBOT["postures"], str):
        z = np.load(REPO / "aetos_multiam/data/aerial_transport" / ROBOT["postures"])
        stow, grasp = np.asarray(z["q_default"], float), np.asarray(z["q_grasp"], float)
    else:
        stow, grasp = (np.asarray(q, float) for q in ROBOT["postures"])
    poses = {f"pose{i}": np.asarray(q, float) for i, q in enumerate(args.pose)} if args.pose else \
        {f"blend{int(round(100 * u)):03d}": stow + u * (grasp - stow) for u in args.blend}
    opening = ROBOT["open"] if args.gripper is None else args.gripper

    stage = omni.usd.get_context().get_stage()
    robot_path = str(view.prim_paths[0])
    robot_root = robot_path.rsplit("/", 1)[0] if robot_path.endswith("base_link") else robot_path
    print(f"[cutout] robot prim {robot_root}", flush=True)
    # Hide whatever is neither the robot nor one of its ancestors.
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        path = str(prim.GetPath())
        if path == "/" or robot_root.startswith(path) or path.startswith(robot_root) or not prim.IsA(UsdGeom.Imageable):
            continue
        if prim.GetParent().GetPath().pathString in ("/", *[robot_root[: i] for i, ch in enumerate(robot_root) if ch == "/" and i]):
            print(f"[cutout] hidden {path}", flush=True)
            UsdGeom.Imageable(prim).MakeInvisible()
    # Studio light: a white dome (soft, from everywhere) and a key from the upper front left.
    UsdLux.DomeLight.Define(stage, "/World/CutoutLights/dome").CreateIntensityAttr(args.dome)
    key = UsdLux.DistantLight.Define(stage, "/World/CutoutLights/key")
    key.CreateIntensityAttr(args.key)
    key.CreateAngleAttr(6.0)
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(48.0, 0.0, 35.0))
    s = carb.settings.get_settings()

    def background(rgb):  # what the camera sees where nothing is; the dome goes on lighting the robot
        s.set("/rtx/background/source/type", "color")
        s.set("/rtx/background/source/color", rgb)

    cam = UsdGeom.Camera.Define(stage, "/World/CutoutCamera")
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 100.0))
    cam.CreateFocalLengthAttr(args.focal)
    aperture = float(cam.GetHorizontalApertureAttr().Get())
    cam.CreateVerticalApertureAttr(aperture * args.size[1] / args.size[0])
    translate, orient = cam.AddTranslateOp(), cam.AddOrientOp()
    vp = get_active_viewport()
    vp.camera_path, vp.resolution = "/World/CutoutCamera", tuple(args.size)

    def capture(path):
        capture_viewport_to_file(vp, str(path))
        for i in range(400):  # the file is written a few frames after it is asked for
            env.sim.render()
            if i >= 20 and path.exists() and path.stat().st_size > 0:
                try:
                    return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0
                except OSError:
                    pass
        raise RuntimeError(f"{path} was not written")

    def cutout(path):
        """(rgb, alpha) of the current view. The same picture over black and over white: where they agree the
        robot covers the pixel, and the difference is how much of the background shows through (edges)."""
        shots = []
        for tone, rgb in (("black", (0.0, 0.0, 0.0)), ("white", (1.0, 1.0, 1.0))):
            background(rgb)
            for _ in range(80):
                env.sim.render()
            tmp = path.with_suffix(f".{tone}.png")
            tmp.unlink(missing_ok=True)
            shots.append(capture(tmp))
            tmp.unlink()
        k, w = shots
        span = float((w[:8, :8] - k[:8, :8]).mean())  # a corner, where there is only background
        assert span > 0.5, f"the background colour did not change the picture (corner difference {span:.3f})"
        alpha = np.clip(1.0 - (w - k).mean(-1, keepdims=True) / span, 0.0, 1.0)
        alpha[alpha < 0.004], alpha[alpha > 0.996] = 0.0, 1.0
        # A white background also reflects in the robot's glossy parts, which reads as a few percent of
        # transparency: everything more than two pixels inside the silhouette is opaque.
        alpha[binary_erosion(alpha[..., 0] > 0.5, iterations=2)] = 1.0
        return np.clip((k - k[:8, :8].mean((0, 1)) * (1.0 - alpha)) / np.maximum(alpha, 1e-3), 0.0, 1.0), alpha  # un-premultiplied

    # directions the camera looks from, in the robot's frame (x: nose, z: up)
    views = {"front_quarter": (1.0, -0.85, 0.45), "front_quarter_low": (1.0, -0.9, 0.2), "side": (0.15, -1.0, 0.25),
             "front_quarter_high": (1.0, -0.8, 0.8), "front": (1.0, -0.25, 0.3)}
    views = {k: v for k, v in views.items() if args.views is None or k in args.views}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pos0 = torch.tensor([[0.0, 0.0, 1.5]], device=dev) + env.envs_positions[:1]
    quat0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=dev)
    for name, q in poses.items():
        target = torch.tensor([*q, *(opening * sg for sg in ROBOT["gripper"].values())], dtype=torch.float32, device=dev).reshape(1, 1, -1)
        for _ in range(4):  # held in place: the pose is set, not reached
            view.set_world_poses(pos0.reshape(view.get_world_poses()[0].shape), quat0.reshape(view.get_world_poses()[1].shape))
            view.set_velocities(torch.zeros_like(view.get_velocities()))
            view.set_joint_positions(target, joint_indices=idx)
            view.set_joint_velocities(torch.zeros_like(target), joint_indices=idx)
            view.set_joint_position_targets(target, joint_indices=idx)
            env.sim.step(render=False)
        for _ in range(4):
            env.sim.render()
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(
            stage.GetPrimAtPath(robot_root)).ComputeAlignedRange()
        lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
        corners = np.array([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for zz in (lo[2], hi[2])])
        centre = (lo + hi) / 2
        print(f"[cutout] {name} q={np.round(q, 3).tolist()} bounds {np.round(lo, 2).tolist()} .. {np.round(hi, 2).tolist()}", flush=True)
        for vname, d in views.items():
            d = np.asarray(d, float) / np.linalg.norm(d)
            quat = look_at(centre + d, centre)
            rot = R.from_quat(np.roll(quat, -1)).as_matrix()  # camera axes in the world: x right, y up, z back
            rel = (corners - centre) @ rot
            tan_h = aperture / (2 * args.focal)
            tan_v = tan_h * args.size[1] / args.size[0]
            # First from the distance at which the prim's bounds fit. They are larger than what is seen (they take
            # in colliders and sites), so the camera is then aimed and moved in on the silhouette it has rendered.
            target = centre
            dist = float(np.max(np.maximum(np.abs(rel[:, 0]) / tan_h, np.abs(rel[:, 1]) / tan_v) + rel[:, 2]))
            path = out_dir / f"{args.robot}_{name}_{vname}.png"
            for attempt in range(3):
                translate.Set(Gf.Vec3d(*(target + d * dist).tolist()))
                orient.Set(Gf.Quatf(*[float(v) for v in quat]))
                rgb, alpha = cutout(path)
                ys, xs = np.nonzero(alpha[..., 0] > 0.02)
                H, W = alpha.shape[:2]
                fill = max((xs.max() - xs.min() + 1) / W, (ys.max() - ys.min() + 1) / H)
                cx, cy = (xs.max() + xs.min() + 1) / W - 1.0, 1.0 - (ys.max() + ys.min() + 1) / H  # centre, -1..1, y up
                want = 1.0 - 2 * args.margin
                if attempt == 2 or (abs(fill - want) < 0.01 and max(abs(cx), abs(cy)) < 0.01):
                    break
                target = target + dist * (cx * tan_h * rot[:, 0] + cy * tan_v * rot[:, 1])
                dist *= fill / want
            Image.fromarray(np.round(np.concatenate([rgb, alpha], -1) * 255).astype(np.uint8), "RGBA").save(path)
            print(f"[cutout] {path} {W}x{H} RGBA, the robot fills {100 * fill:.0f}% of the frame: {100 * (alpha == 0).mean():.1f}% clear, "
                  f"{100 * (alpha == 1).mean():.1f}% opaque, {100 * ((alpha > 0) & (alpha < 1)).mean():.2f}% partial", flush=True)
except Exception:
    import traceback

    traceback.print_exc()
finally:
    app.close()
