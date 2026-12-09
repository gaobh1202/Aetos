"""Evaluate a drone controller in AerialWaypointTrack: the classical cascaded controller, or a trained actor.

    python scripts/eval_aerial_waypoint_track.py --num-envs 256                      # classical baseline
    python scripts/eval_aerial_waypoint_track.py --actor outputs/iris650_soarm100_AerialWaypointTrack/sac/actor.pt

Every env runs whole episodes (10 s each) until --episodes have finished; results are split by what the
arm was doing (dataset replay / random walk / static pose).

Film one episode instead (the camera follows the reference point, drawn as a red ball):
    python scripts/eval_aerial_waypoint_track.py --actor .../actor.pt --num-envs 4 --video out.mp4
The same --seed gives every controller the same route, arm motion and payload.

Stills of all the parallel envs for a figure, taken after --still-seconds of the controller flying them:
    python scripts/eval_aerial_waypoint_track.py --task AerialWaypointTrackAirbot --actor .../actor.pt --num-envs 256 \
        --override ++task.env.env_spacing=4.5 --still out_dir
"""
import argparse
import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
os.environ.setdefault("OMNI_DRONES_HYDRA_SEARCHPATH", str(REPO / "cfg"))
p = argparse.ArgumentParser()
p.add_argument("--actor", default=None, help="actor.pt from train_aerial_transport_track.py (omit: classical controller)")
p.add_argument("--num-envs", type=int, default=256)
p.add_argument("--episodes", type=int, default=512)
p.add_argument("--seed", type=int, default=1000)
p.add_argument("--video", default=None, help="mp4 of the first episode of --video-env (then stop)")
p.add_argument("--video-env", type=int, default=0)
p.add_argument("--video-every", type=int, default=2, help="control steps per frame")
p.add_argument("--still", default=None, metavar="DIR", help="save views of all the envs after --still-seconds (then stop)")
p.add_argument("--still-seconds", type=float, default=4.0)
p.add_argument("--still-size", type=int, nargs=2, default=[3840, 2160])
p.add_argument("--still-floor-glow", type=float, default=0.7, help="--still-floor: the share of the colour that is emitted, not lit")
p.add_argument("--still-views", nargs="+", default=None, help="--still: only these views (default: all)")
p.add_argument("--still-floor", type=float, nargs=3, default=None, metavar=("R", "G", "B"),
               help="--still: one plain colour under the envs instead of the grid plane (rendering only: the plane is "
                    "taken away once the simulation is over)")
p.add_argument("--task", default="AerialWaypointTrack", help="task config: AerialWaypointTrack (iris650_soarm100) or AerialWaypointTrackAirbot (amov950_airbot_bottom)")
p.add_argument("--override", nargs="*", default=[], help="extra hydra overrides, e.g. ++task.arm_obs=state")
args = p.parse_args()

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from aetos_multiam import init_simulation_app  # noqa: E402

with initialize_config_dir(version_base=None, config_dir=str(REPO / "cfg")):
    cfg = compose(config_name="train", overrides=[f"task={args.task}", "headless=true", f"seed={args.seed}",
                                                  f"++task.env.num_envs={args.num_envs}",
                                                  *(["++task.visuals=true"] if args.video or args.still else []), *args.override])
OmegaConf.resolve(cfg)
OmegaConf.set_struct(cfg, False)
app = init_simulation_app(cfg)

try:
    import torch
    from torch import nn

    from aetos_multiam.environments import make as make_env
    from aetos_multiam.environments.single.aerial_waypoint_track import ARM_MODES

    torch.manual_seed(args.seed)
    env = make_env("AerialWaypointTrack", cfg, headless=True)
    N, dev = env.num_envs, env.device
    OBS, ACT = ("agents", "observation"), ("agents", "action")
    td = env.reset()
    actor = None
    if args.actor:
        from aetos_multiam.environments.single.aerial_waypoint_track import FlightPolicy

        actor = FlightPolicy(args.actor, dev)  # with its latent context, if it was trained with one

    def act(td):
        return actor.act(td["wm", "state"], None, None, None, obs=td[OBS][:, 0]).unsqueeze(1)
    if args.still:
        import numpy as np
        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import Gf, UsdLux
        import omni.usd

        for _ in range(round(args.still_seconds / env.ctrl_dt)):
            with torch.no_grad():
                a = env.expert_action() if actor is None else act(td)
            td.set(ACT, a)
            out, td = env.step_and_maybe_reset(td)
            if actor is not None:
                actor.reset(out["next"]["done"].reshape(N))
        out_dir = Path(args.still)
        out_dir.mkdir(parents=True, exist_ok=True)
        UsdLux.DomeLight.Define(omni.usd.get_context().get_stage(), "/World/StillLights/dome").CreateIntensityAttr(400.0)
        o = env.envs_positions.cpu().numpy()
        c, half = (o.min(0) + o.max(0)) / 2, float((o.max(0) - o.min(0))[:2].max()) / 2 + 2.0
        pitch = float(np.unique(np.round(o[:, 0], 3))[1] - np.unique(np.round(o[:, 0], 3))[0]) if N > 1 else 4.0
        c[2] = 1.5
        if args.still_floor is not None:
            from pxr import Sdf, UsdGeom, UsdShade
            stage = omni.usd.get_context().get_stage()
            stage.GetPrimAtPath("/World/defaultGroundPlane").SetActive(False)
            slab = UsdGeom.Cube.Define(stage, "/World/StillFloor")
            slab.CreateSizeAttr(1.0)
            slab.AddTranslateOp().Set(Gf.Vec3d(float(c[0]), float(c[1]), -0.05))
            slab.AddScaleOp().Set(Gf.Vec3f(40.0 * half, 40.0 * half, 0.1))  # past the horizon of every view
            mat = UsdShade.Material.Define(stage, "/World/StillFloorMaterial")
            sh = UsdShade.Shader.Define(stage, "/World/StillFloorMaterial/shader")
            sh.CreateIdAttr("UsdPreviewSurface")
            # mostly its own light, so that it is one colour up to the horizon whatever the lamps do; the rest is
            # lit, which is what the robots' shadows are seen in
            g = args.still_floor_glow
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[(1 - g) * v for v in args.still_floor]))
            sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[g * v for v in args.still_floor]))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
            sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
            sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
            mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(slab.GetPrim()).Bind(mat)
        vp = get_active_viewport()
        vp.resolution = tuple(args.still_size)
        cs = ViewportCameraState("/OmniverseKit_Persp", vp)
        views = {  # eye, target (offsets from the grid's centre)
            "overview": ((-1.25 * half, -1.9 * half, 1.25 * half), (0.0, -0.1 * half, 0.0)),
            "overview_high": ((-0.6 * half, -1.5 * half, 1.9 * half), (0.0, -0.05 * half, 0.0)),
            "rows": ((-0.5 * pitch, -half - 1.2 * pitch, 2.4 * pitch), (0.0, 0.15 * half, -1.0)),
            "rows_low": ((-0.5 * pitch, -half - 0.6 * pitch, 1.1 * pitch), (0.0, 0.3 * half, -0.5)),
            "diagonal": ((-half - 0.9 * pitch, -half - 0.9 * pitch, 2.0 * pitch), (0.0, 0.0, -1.0)),
            # as rows, from inside the grid: the nearest robots are a few metres from the camera
            "rows_near": ((-0.5 * pitch, -half + 1.0 * pitch, 1.3 * pitch), (0.0, 0.1 * half, -0.5)),
            "rows_close": ((-0.5 * pitch, -half + 2.5 * pitch, 0.9 * pitch), (0.0, 0.2 * half, 0.0)),
            "rows_closest": ((-0.5 * pitch, -half + 3.5 * pitch, 0.7 * pitch), (0.0, 0.0, 0.5)),
        }
        if args.still_views:
            views = {k: views[k] for k in args.still_views}
        for name, (eye, tgt) in views.items():
            cs.set_position_world(Gf.Vec3d(*(c + np.array(eye)).tolist()), True)
            cs.set_target_world(Gf.Vec3d(*(c + np.array(tgt)).tolist()), True)
            for _ in range(60):
                env.sim.render()
            capture_viewport_to_file(vp, str(out_dir / f"parallel_{N}envs_{name}.png"))
            for _ in range(4):
                env.sim.render()
            print(f"[still] {out_dir / f'parallel_{N}envs_{name}.png'}", flush=True)
        raise SystemExit
    if args.video:
        import shutil
        import subprocess

        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import Gf, UsdGeom
        import omni.usd

        ve = args.video_env
        origin = env.envs_positions[ve]
        ball = UsdGeom.Sphere.Define(omni.usd.get_context().get_stage(), "/World/ref_marker")
        ball.CreateRadiusAttr(0.03)
        ball.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.1, 0.1)])
        ball_pos = UsdGeom.Xformable(ball).AddTranslateOp()
        vp = get_active_viewport()
        cs = ViewportCameraState("/OmniverseKit_Persp", vp)

        def aim():
            c = (env._at(env.ref_pos)[ve] + origin).tolist()
            ball_pos.Set(Gf.Vec3d(*c))
            cs.set_position_world(Gf.Vec3d(c[0] + 1.6, c[1] - 1.6, c[2] + 0.7), True)
            cs.set_target_world(Gf.Vec3d(c[0], c[1], c[2] - 0.1), True)

        aim()
        for _ in range(20):
            env.sim.render()  # render() pauses physics; simulation_app.update() would step it
        frames_dir = Path(args.video).with_suffix("")
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True)
        frame = k = 0
        while True:
            with torch.no_grad():
                a = env.expert_action() if actor is None else act(td)
            td.set(ACT, a)
            mode, load = ARM_MODES[int(env.arm_mode[ve])], float(env.load_n[ve])
            out, td = env.step_and_maybe_reset(td)
            nxt = out["next"]
            if nxt["done"][ve].any():
                st = nxt["stats"]
                print(f"[video] {'classical controller' if actor is None else args.actor}: arm {mode}, payload {load:.1f} N, "
                      f"{'FAILED' if nxt['terminated'][ve].any() else 'completed'} after {int(st['episode_len'][ve])} steps, "
                      f"pos_err {float(st['pos_error'][ve]) * 100:.1f} cm, tilt {float(st['tilt_deg'][ve]):.2f} deg", flush=True)
                break
            k += 1
            if k % args.video_every == 0:
                aim()
                env.sim.render()
                capture_viewport_to_file(vp, str(frames_dir / f"{frame:05d}.png"))
                env.sim.render()
                frame += 1
        import imageio_ffmpeg  # its bundled ffmpeg; a system build may lack the png decoder

        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate",
                        str(round(1 / (env.ctrl_dt * args.video_every))), "-i", str(frames_dir / "%05d.png"),
                        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", args.video], check=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
        print(f"[video] {args.video} ({frame} frames)", flush=True)
        raise SystemExit
    keys = ("pos_error", "tilt_deg", "yaw_error_deg", "terminated_early", "episode_len", "return")
    ep, modes = {k: [] for k in keys}, []
    while len(modes) < args.episodes:
        with torch.no_grad():
            a = env.expert_action() if actor is None else act(td)
        td.set(ACT, a)
        mode = env.arm_mode.clone()
        out, td = env.step_and_maybe_reset(td)
        nxt = out["next"]
        done = nxt["done"].reshape(N)
        if actor is not None:
            actor.reset(done)  # a new episode starts with no history
        if done.any():
            for k in keys:
                src = nxt["terminated"].float() if k == "terminated_early" else nxt["stats", k]
                ep[k] += src.reshape(N)[done].tolist()
            modes += mode[done].tolist()
    m = torch.tensor(modes)
    ep = {k: torch.tensor(v) for k, v in ep.items()}
    print(f"[eval] {'classical controller' if actor is None else args.actor}, {len(m)} episodes", flush=True)
    for name, s in [*((n, m == i) for i, n in enumerate(ARM_MODES)), ("all", torch.ones_like(m, dtype=torch.bool))]:
        if s.any():
            print(f"[eval] arm {name:8s} episodes {int(s.sum()):4d}  failed {ep['terminated_early'][s].mean() * 100:5.1f}%  "
                  f"pos_err {ep['pos_error'][s].mean() * 100:5.1f} cm  tilt {ep['tilt_deg'][s].mean():5.2f} deg  "
                  f"yaw_err {ep['yaw_error_deg'][s].mean():5.2f} deg  return {ep['return'][s].mean():6.0f}", flush=True)
except SystemExit:
    pass
except Exception:
    import traceback

    traceback.print_exc()
finally:
    app.close()
