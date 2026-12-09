"""Stills of many AerialTransport envs side by side, every drone flown by the trained flight policy, for a figure.

    python scripts/render_transport_parallel.py --num-envs 16 --out out_dir

Each env is a whole warehouse bay with its two robots, the tables and the box (placed at random on the pick table,
as scripts/export_transport_scene.py places it). Every drone flies, under the world-model-trained CTBR policy
(one batched copy), from its painted zone to the point above its handle from which the arm reaches it; the envs
start at different times, so the still catches them at different stages of the approach. Flight only: the arms
hold their default posture, nothing is grasped.

--open-bays hides every bay's walls (rendering only; envs never collide with one another), so that the bays can
be put closer than their 18 x 20 m (--spacing) and the robots are large enough to see:
    python scripts/render_transport_parallel.py --num-envs 64 --spacing 9 --open-bays --out out_dir
"""
import argparse
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMNI_DRONES_HYDRA_SEARCHPATH", str(REPO / "cfg"))
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", required=True)
p.add_argument("--num-envs", type=int, default=16)
p.add_argument("--robot", default="amov950_airbot_bottom")
p.add_argument("--spacing", type=float, default=24.0, help="distance between two bays (each is 18 x 20 m)")
p.add_argument("--open-bays", action="store_true", help="hide the bays' walls in the stills")
p.add_argument("--seconds", type=float, default=9.0, help="simulated time before the stills")
p.add_argument("--move-seconds", type=float, default=7.0, help="duration of a drone's approach")
p.add_argument("--max-delay", type=float, default=5.0, help="an env starts its approach after a random delay up to this")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--size", type=int, nargs=2, default=[3840, 2160])
args = p.parse_args()

from arm_skill_robots import ROBOTS, apply_drives  # noqa: E402  (scripts/arm_skill_robots.py)

ROBOT = ROBOTS[args.robot]
N_ARM = len(ROBOT["arm"])

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=[
        f"task={ROBOT['transport_task']}", "headless=true", f"++task.env.num_envs={args.num_envs}", f"++task.env.env_spacing={args.spacing}",
        "++task.env.max_episode_length=1000000", "++task.sim.dt=0.004", "++task.sim.substeps=4", "++task.drone_action=ctbr"])
OmegaConf.resolve(cfg)
OmegaConf.set_struct(cfg, False)
app = init_simulation_app(cfg)

try:
    import numpy as np
    import torch
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from omni.kit.viewport.utility.camera_state import ViewportCameraState
    from pxr import Gf, UsdLux
    import omni.usd

    from omni_drones.utils.torch import euler_to_quaternion, quat_rotate_inverse, quaternion_to_euler, quaternion_to_rotation_matrix
    from aetos_multiam.environments import make as make_env
    from aetos_multiam.environments.collaborative.aerial_transport import PICK_TABLE_Y_M, TABLE_TOP_Z_M
    from aetos_multiam.environments.single.aerial_waypoint_track import (
        ARM_LOOKAHEAD, EXO_DIM, LOOKAHEAD, S_POS, S_RATE, S_ROT, S_VEL, STATE_DIM, X_REF_POS, X_REF_VEL, FlightPolicy)
    from aetos_multiam.planning.compile import GRASP_BASE

    GRASP_BASE_OUT_M, GRASP_BASE_UP_M = GRASP_BASE[args.robot]

    torch.manual_seed(args.seed)
    env = make_env("AerialTransport", cfg, headless=True)
    td = env.reset()
    N, dev = env.num_envs, env.device
    dt = float(env.sim.get_physics_dt()) * env.substeps
    HORIZON = max(max(LOOKAHEAD), max(ARM_LOOKAHEAD)) + 1
    z = np.load(REPO / "aetos_multiam/data/aerial_transport" / ROBOT["bases"])
    q_stow = torch.tensor([*z["q_default"], *(ROBOT["open"] * s for s in ROBOT["gripper"].values())], dtype=torch.float32, device=dev)

    # the box: anywhere within 10 cm of the pick table's centre, turned up to 15 deg
    box = env.carry_box._view
    bxy, byaw = (torch.rand(N, 2, device=dev) - 0.5) * 0.2, (torch.rand(N, device=dev) - 0.5) * math.radians(30.0)
    bpos = torch.cat([bxy[:, :1], PICK_TABLE_Y_M + bxy[:, 1:], torch.full((N, 1), TABLE_TOP_Z_M + 0.002, device=dev)], 1)
    box.set_world_poses(bpos + env.envs_positions, euler_to_quaternion(torch.stack([torch.zeros_like(byaw), torch.zeros_like(byaw), byaw], -1)))
    box.set_velocities(torch.zeros(N, 6, device=dev))
    handles = env.carry_box.handle_local_offsets()

    bots = []
    for i, am in enumerate(env.aerial_manipulators):
        view = am.drone._view
        dofs = list(view._dof_names)
        idx = torch.tensor([dofs.index(n) for n in (*ROBOT["arm"], *ROBOT["gripper"])], device=dev)
        apply_drives(view, args.robot, N, dev)
        st = am.drone.get_state()[:, 0, :13]
        start, yaw0 = st[:, :3].clone(), quaternion_to_euler(st[:, 3:7])[:, 2]
        # the grasp base: out from the handle and above it (aetos_multiam/planning/compile.py)
        hx, hy, hz = handles[i]
        c, s = torch.cos(byaw), torch.sin(byaw)
        out = math.copysign(1.0, hx) * torch.stack([c, s, torch.zeros_like(c)], -1)
        goal = bpos + torch.stack([c * hx - s * hy, s * hx + c * hy, torch.full_like(c, hz)], -1) + out * GRASP_BASE_OUT_M
        goal[:, 2] += GRASP_BASE_UP_M
        yaw1 = yaw0 + (torch.atan2(-out[:, 1], -out[:, 0]) - yaw0 + math.pi) % (2 * math.pi) - math.pi
        rc = env.rate_controllers[i]
        hover = float(am.drone.params["mass"]) * 9.81 / rc.max_total_thrust
        bots.append(dict(am=am, view=view, idx=idx, start=start, goal=goal, yaw0=yaw0, yaw1=yaw1,
                         last=torch.tensor([[0.0, 0.0, 0.0, 2 * hover - 1]], device=dev).repeat(N, 1),
                         actor=FlightPolicy(str(REPO / ROBOT["drone_policy"]), dev)))
    delay = torch.rand(N, device=dev) * args.max_delay

    def reference(b, t):
        u = ((t - delay) / args.move_seconds).clamp(0.0, 1.0)
        u = (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5).unsqueeze(-1)
        return b["start"] + u * (b["goal"] - b["start"]), b["yaw0"] + u[:, 0] * (b["yaw1"] - b["yaw0"])

    t, err = 0.0, [0.0, 0.0]
    for step in range(round(args.seconds / dt)):
        for i, b in enumerate(bots):
            st = b["am"].drone.get_state()[:, 0, :13]
            s = torch.zeros(N, STATE_DIM, device=dev)
            s[:, S_POS], s[:, S_ROT] = st[:, :3], quaternion_to_rotation_matrix(st[:, 3:7]).reshape(N, 9)
            s[:, S_VEL], s[:, S_RATE] = st[:, 7:10], quat_rotate_inverse(st[:, 3:7], st[:, 10:13])
            exo = torch.zeros(N, HORIZON, EXO_DIM, device=dev)
            for k in LOOKAHEAD:
                exo[:, k, X_REF_POS] = reference(b, t + k * dt)[0]
            ref, yaw = reference(b, t)
            exo[:, 0, X_REF_VEL] = (reference(b, t + dt)[0] - ref) / dt
            a = b["actor"].act(s, b["last"], exo, yaw)
            b["last"] = a
            err[i] = float((ref - st[:, :3]).norm(dim=-1).max())
            act = torch.zeros(env.action_spec[(f"agent_{i}", "action")].shape, device=dev)
            act[:, 0, :4] = a
            td.set((f"agent_{i}", "action"), act)
            b["view"].set_joint_position_targets(q_stow.expand(N, 1, -1), joint_indices=b["idx"])
        td = env.step(td)["next"]
        t += dt
        if step % 100 == 0:
            print(f"[parallel] {t:5.2f}s largest tracking error {max(err) * 100:.1f} cm", flush=True)
    print(f"[parallel] {t:5.2f}s largest tracking error {max(err) * 100:.1f} cm; "
          f"approach finished in {int((delay + args.move_seconds <= t).sum())}/{N} envs", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    from pxr import Usd, UsdGeom

    stage = omni.usd.get_context().get_stage()
    UsdLux.DomeLight.Define(stage, "/World/StillLights/dome").CreateIntensityAttr(400.0)
    # Every bay brings its own sun, and a distant light shines on all of them: keep one.
    suns = [x for x in Usd.PrimRange(stage.GetPrimAtPath("/World/envs")) if x.GetName() == "SunLight"]
    for x in suns[1:]:
        UsdGeom.Imageable(x).MakeInvisible()
    if args.open_bays:
        for x in Usd.PrimRange(stage.GetPrimAtPath("/World/envs")):
            if x.GetName().split("_")[0] in ("wall", "base", "pilaster", "seam") and x.GetParent().GetName() == "warehouse":
                UsdGeom.Imageable(x).MakeInvisible()
    o = env.envs_positions.cpu().numpy()
    c, half = (o.min(0) + o.max(0)) / 2, float((o.max(0) - o.min(0))[:2].max()) / 2 + (4.0 if args.open_bays else 10.0)
    pitch = args.spacing
    vp = get_active_viewport()
    vp.resolution = tuple(args.size)
    cs = ViewportCameraState("/OmniverseKit_Persp", vp)
    views = {  # eye, target (offsets from the grid's centre)
        "overview": ((-0.9 * half, -1.7 * half, 1.5 * half), (0.0, -0.12 * half, 0.0)),
        "overview_high": ((-0.4 * half, -1.2 * half, 2.1 * half), (0.0, -0.08 * half, 0.0)),
        "front": ((0.0, -1.9 * half, 1.3 * half), (0.0, -0.1 * half, 0.0)),
        "near": ((-0.75 * half, -1.25 * half, 0.8 * half), (-0.1 * half, -0.2 * half, 0.0)),
        "rows": ((-0.5 * pitch, -half - 0.9 * pitch, 1.6 * pitch), (0.0, 0.1 * half, 0.0)),
        "rows_low": ((-0.5 * pitch, -half - 0.4 * pitch, 0.8 * pitch), (0.0, 0.3 * half, 0.0)),
        "diagonal": ((-half - 0.6 * pitch, -half - 0.6 * pitch, 1.4 * pitch), (0.0, 0.0, 0.0)),
    }
    for name, (eye, tgt) in views.items():
        cs.set_position_world(Gf.Vec3d(*(c + np.array(eye)).tolist()), True)
        cs.set_target_world(Gf.Vec3d(*(c + np.array(tgt)).tolist()), True)
        for _ in range(60):
            env.sim.render()
        capture_viewport_to_file(vp, str(out_dir / f"transport_{N}envs_{name}.png"))
        for _ in range(4):
            env.sim.render()
        print(f"[parallel] {out_dir / f'transport_{N}envs_{name}.png'}", flush=True)
except Exception:
    import traceback

    traceback.print_exc()
finally:
    app.close()
