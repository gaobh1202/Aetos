"""Write what the planner sees of an AerialAssembly episode: scene.json (names, poses, what each robot can do,
which skill puts which gear on) and scene.png.

    python scripts/export_assembly_scene.py --out outputs/amov950_airbot_AerialAssembly_planning/ep0 --seed 0

The gears are placed as scripts/collect_assembly_arm_demo.py places them (same ranges); the image is an overview
of the bay from above and behind the gear table.
"""
import argparse
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMNI_DRONES_HYDRA_SEARCHPATH", str(REPO / "cfg"))
p = argparse.ArgumentParser()
p.add_argument("--out", default=str(REPO / "outputs/amov950_airbot_AerialAssembly_planning/ep0"))
p.add_argument("--seed", type=int, default=0)
p.add_argument("--instruction", default="Assemble the gear set: put both gears from the table onto their shafts on the base plate, in mesh.")
args = p.parse_args()

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

from assembly_skill_robots import POST_GRIP_BELOW_TOP, SKILL_OF  # noqa: E402

#: How a planner is told about each robot, and the arm skills it has (the policies that exist for it).
ROBOT_CARD = {
    "amov950_airbot_bottom": dict(
        type="quadrotor (0.95 m) with a 6-DoF arm hanging UNDER the airframe and a parallel gripper; it reaches down "
             "and forward, e.g. onto a table top or a pillar, and holds a gear by the upright post on its top.",
        arm_skills=["stow", "pick_gear", "carry", "insert_gear", "mesh_gear"]),
}

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=["task=AerialAssemblyAirbot", "headless=true", "++task.env.num_envs=1"])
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
    from aetos_multiam.environments.collaborative.aerial_assembly import (AGENT_GEARS, GEAR_EDGE_X_M, PILLAR_HEIGHT_M, TABLE_SIZE_M,
                                                                          TABLE_TOP_Z_M, TABLE_Y_M)
    from aetos_multiam.objects.factory_gear import GEAR_BOTTOM_Z, GEAR_TOP_Z, SHAFT_TOP_Z, SHAFT_X, FactoryGear

    rng = np.random.default_rng(args.seed)
    env = make_env("AerialAssembly", cfg, headless=True)
    env.reset()
    dev, origin = env.device, env.envs_positions[0].cpu().numpy()
    s = env.gear_scale
    for _ in range(20):
        env.sim.step(False)
    base = np.array([0.0, 0.0, PILLAR_HEIGHT_M])
    # the grasp point on the post, above the centre of the gear's underside
    grasp_h = s * (GEAR_TOP_Z - GEAR_BOTTOM_Z) + FactoryGear.grab_post_length_m - POST_GRIP_BELOW_TOP
    gears = []
    for i, gear in enumerate(env.gears):
        # standing where it rests, moved and turned about its axis (collect_assembly_arm_demo.py: run_episode)
        size, off = AGENT_GEARS[i], np.array(gear.mesh_offset)
        yaw = rng.uniform(-math.pi, math.pi)
        c0 = np.array([(-1.0 if i == 0 else 1.0) * GEAR_EDGE_X_M + rng.uniform(-0.05, 0.05), TABLE_Y_M + rng.uniform(-0.05, 0.05), TABLE_TOP_Z_M + 0.002])
        pos = c0 - R.from_euler("z", yaw).apply(off)
        gear._view.set_world_poses(torch.as_tensor(pos + origin, dtype=torch.float32, device=dev).reshape(1, 3),
                                   euler_to_quaternion(torch.tensor([[0.0, 0.0, yaw]], device=dev)))
        gear._view.set_velocities(torch.zeros(1, 6, device=dev))
        other = AGENT_GEARS[1 - i]
        gears.append(dict(
            name=f"gear_{size}", movable=True, mass_kg=round(float(gear._view.get_masses().reshape(-1)[0]), 3),
            description=f"{size} gear ({s * {'medium': 0.042, 'small': 0.022}[size] * 1000:.0f} mm across) standing on the gear table, an upright post on its "
                        f"top to hold it by. It belongs on shaft_{size}; there its teeth mesh with gear_{other}'s. "
                        + ("It is put on with insert_gear, which needs the neighbouring shaft still empty." if SKILL_OF[size] == "insert_gear"
                           else "It is put on with mesh_gear, which needs the neighbouring gear seated first."),
            position=np.round(c0, 3).tolist(), yaw_deg=round(math.degrees(yaw), 1), grasp_height_m=round(grasp_h, 3), approach_yaw_deg=-90.0,
            shaft=f"shaft_{size}", place_skill=SKILL_OF[size], meshes_with=f"gear_{other}"))
    shafts = [dict(name=f"shaft_{size}", shaft=True, for_gear=f"gear_{size}",
                   description=f"upright shaft on the base plate for gear_{size}; position is its top", approach_yaw_deg=-90.0,
                   position=np.round(base + [s * SHAFT_X[size], 0.0, s * SHAFT_TOP_Z], 3).tolist()) for size in AGENT_GEARS]
    robots = []
    for i, am in enumerate(env.aerial_manipulators):
        start = np.array(env._default_spawn_translation(i), float)
        heading = 0.0 if start[0] < 0 else 180.0  # facing the pillar
        am.drone.set_world_poses(torch.as_tensor(start + origin, dtype=torch.float32, device=dev).reshape(1, 3),
                                 euler_to_quaternion(torch.tensor([[0.0, 0.0, math.radians(heading)]], device=dev)))
        am.drone.set_velocities(torch.zeros(1, 6, device=dev))
        preset = str(cfg.task.aerial_manipulators[i].preset)
        robots.append(dict(name=f"am_{i}", preset=preset, **ROBOT_CARD[preset], position=np.round(start, 3).tolist(), yaw_deg=heading))
    env.sim.step(False)
    scene = dict(task="AerialAssembly", instruction=args.instruction, robots=robots, objects=[
        *gears,
        dict(name="gear_table", description="table the gears stand on; the two gears are 1.1 m apart on it",
             position=[0.0, TABLE_Y_M, TABLE_TOP_Z_M], size_m=list(TABLE_SIZE_M[:2]), yaw_deg=0.0),
        dict(name="gear_base", work_centre=True, position=np.round(base, 3).tolist(), yaw_deg=0.0,
             description=f"base plate on a pillar, 1.1 m from the table, with the shafts; shaft_medium and shaft_small are "
                         f"{s * (SHAFT_X['small'] - SHAFT_X['medium']) * 1000:.0f} mm apart, so only one robot can work at the pillar at a time"),
        *shafts])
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
