"""Write what the planner sees of an AerialHandover episode: scene.json (names, poses, what each robot can do)
and scene.png.

    python scripts/export_handover_scene.py --out outputs/iris650_soarm100_uaquad600_AerialHandover_planning/ep0 --seed 0

The hammer is placed as scripts/collect_handover_arm_demo.py places it (same ranges); the image is an overview
of the bay from above and behind the pick table.
"""
import argparse
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMNI_DRONES_HYDRA_SEARCHPATH", str(REPO / "cfg"))
p = argparse.ArgumentParser()
p.add_argument("--out", default=str(REPO / "outputs/iris650_soarm100_uaquad600_AerialHandover_planning/ep0"))
p.add_argument("--seed", type=int, default=0)
p.add_argument("--instruction", default="Put the hammer that lies on the pick table into the tote on the other table.")
args = p.parse_args()

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

#: How a planner is told about each robot, and the arm skills it has (the policies that exist for it).
ROBOT_CARD = {
    "iris650_soarm100": dict(
        type="quadrotor (0.65 m) with a 5-DoF arm hanging UNDER the airframe; it reaches down, e.g. onto a table "
             "top, and closes a jaw gripper on what lies there. It has no skill for putting an object into a container.",
        arm_skills=["stow", "pick", "carry", "release"]),
    "uaquad600_gripper": dict(
        type="quadrotor (0.60 m) with a 4-DoF arm mounted ON TOP of the airframe; its parallel gripper reaches UP "
             "above the airframe and cannot reach down onto a table. From below, it can take an object another "
             "robot holds out in the air, carry it above itself, and tip it forward into a container.",
        arm_skills=["stow", "take", "hold", "carry", "drop"]),
}

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=["task=AerialHandover", "headless=true", "++task.env.num_envs=1"])
OmegaConf.resolve(cfg)
OmegaConf.set_struct(cfg, False)
app = init_simulation_app(cfg)

try:
    import numpy as np
    import torch
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from omni.kit.viewport.utility.camera_state import ViewportCameraState
    from pxr import Gf
    from scipy.spatial.transform import Rotation as R

    from omni_drones.utils.torch import euler_to_quaternion
    from aetos_multiam.environments import make as make_env
    from aetos_multiam.environments.collaborative.aerial_handover import TABLE_TOP_Z_M, TABLE_Y_M

    rng = np.random.default_rng(args.seed)
    env = make_env("AerialHandover", cfg, headless=True)
    env.reset()
    dev, origin = env.device, env.envs_positions[0].cpu().numpy()
    hammer, tote = env.hammer._view, env.tote._view
    for _ in range(20):
        env.sim.step(False)
    hp, hq = hammer.get_world_poses()
    rest_p, rest_q = hp.reshape(3).cpu().numpy() - origin, hq.reshape(4).cpu().numpy()
    # the hammer lying where it rests, moved and turned about the vertical (collect_handover_arm_demo.py: run_episode)
    yaw = math.radians(rng.uniform(-15, 15))
    pos = np.array([rng.uniform(-0.05, 0.05), -TABLE_Y_M + rng.uniform(-0.05, 0.05), rest_p[2]])
    quat = np.roll((R.from_euler("z", yaw) * R.from_quat(np.roll(rest_q, -1))).as_quat(), 1)
    hammer.set_world_poses(torch.as_tensor(pos + origin, dtype=torch.float32, device=dev).reshape(1, 3),
                           torch.as_tensor(quat, dtype=torch.float32, device=dev).reshape(1, 4))
    hammer.set_velocities(torch.zeros(1, 6, device=dev))
    robots = []
    for i, am in enumerate(env.aerial_manipulators):
        start = np.array(env._default_spawn_translation(i), float)
        heading = 0.0 if start[0] < 0 else 180.0  # facing the tables
        am.drone.set_world_poses(torch.as_tensor(start + origin, dtype=torch.float32, device=dev).reshape(1, 3),
                                 euler_to_quaternion(torch.tensor([[0.0, 0.0, math.radians(heading)]], device=dev)))
        am.drone.set_velocities(torch.zeros(1, 6, device=dev))
        preset = str(cfg.task.aerial_manipulators[i].preset)
        robots.append(dict(name=f"am_{i}", preset=preset, **ROBOT_CARD[preset], position=np.round(start, 3).tolist(), yaw_deg=heading))
    env.sim.step(False)
    tp, tq = tote.get_world_poses()
    tp, trot = tp.reshape(3).cpu().numpy() - origin, R.from_quat(np.roll(tq.reshape(4).cpu().numpy(), -1))
    lo, hi = (np.asarray(v, float) for v in env.tote_local_bounds)
    rim = tp + trot.apply([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])
    hx, hy, hz = env.handover_position
    scene = dict(task="AerialHandover", instruction=args.instruction, robots=robots, objects=[
        dict(name="hammer", movable=True, mass_kg=0.63,
             description="hammer lying on the pick table; yaw_deg is the heading of its handle (the head is at the "
                         "other end). Held near the head, the handle's free end can be taken by a second gripper.",
             position=np.round(pos, 3).tolist(), yaw_deg=round(math.degrees(yaw), 1)),
        dict(name="pick_table", position=[0.0, -TABLE_Y_M, TABLE_TOP_Z_M], yaw_deg=0.0),
        dict(name="handover_point", handover_point=True, description="open air between the two tables, clear of both",
             position=[hx, hy, 1.35]),
        dict(name="drop_table", position=[0.0, TABLE_Y_M, TABLE_TOP_Z_M], yaw_deg=0.0),
        dict(name="tote", container=True, description="open-top box on the drop table: where the hammer has to end up",
             position=np.round(tp, 3).tolist(), yaw_deg=round(float(trot.as_euler("zyx", degrees=True)[0]), 1),
             rim_centre=np.round(rim, 3).tolist(), inner_size_m=np.round(hi - lo, 3).tolist())])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scene.json").write_text(json.dumps(scene, indent=1))
    vp = get_active_viewport()
    cs = ViewportCameraState("/OmniverseKit_Persp", vp)
    cs.set_position_world(Gf.Vec3d(float(origin[0]), float(origin[1]) - 8.0, 7.0), True)
    cs.set_target_world(Gf.Vec3d(float(origin[0]), float(origin[1]), 0.6), True)
    for _ in range(30):
        env.sim.render()
    capture_viewport_to_file(vp, str(out / "scene.png"))
    for _ in range(10):
        env.sim.render()
    print(f"[scene] {out}/scene.json, scene.png", flush=True)
    print(json.dumps(scene, indent=1), flush=True)
except Exception:
    import traceback

    traceback.print_exc()
finally:
    app.close()
