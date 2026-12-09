"""High-resolution stills of a run of scripts/run_transport_program.py, for figures (``--stills DIR``).

The run is the real one: the stills are taken between two control steps, while physics is paused, of whatever the
policies have produced by then. Nothing is posed. What is added for a still (its own camera, a dome light that
fills the shadows of the bay's one sun, the viewport's resolution) is taken away again before the next step, so
the arm policies' cameras see the scene they were trained on.

Moments (a tag each, in the file names):
  hover        both robots at their grasp base, arms stowed, about to start grasping
  grasp_amI    robot I's gripper has just closed on its handle bar (the arm policy is still running)
  grasped      both grasps verified, the box still on the table
  lift_NNcm    both robots holding, the box NN cm above where it stood
Shots per moment:
  hero_*       both robots and the box, centred on the box
  drone_amI_*  robot I's airframe
  arm_amI_*    robot I's arm, from the airframe down to the handle; grip_amI_*: its gripper on the bar
  amI_wrist / amI_base   robot I's two policy cameras: *_policy.png is the 320x240 image the arm policy was given
                         at that step (*_depth_policy.png its depth), *_hd.png the same camera at high resolution

A sequence instead of stills (``--clip DIR --clip-robot I --clip-view arm_quarter``): one fixed camera, one frame
every ``--clip-every`` seconds from the start of robot I's grasp skill and one when the grasp is over (verified),
as PNGs. The camera is framed on the handle before the arm moves; the run stops after the last frame.
"""
import json
from pathlib import Path

import numpy as np

from arm_skill_robots import look_at

DOME_INTENSITY = 400.0   # as scripts/collab_demo/stills.py
LIFT_CM = (1, 3, 6, 12)  # box heights above its resting place at which the lift is shot
SETTLE_FRAMES = 40       # frames the renderer is given on a new view before the capture


class TransportStills:
    def __init__(self, env, stage, directory, resolution=(3840, 2160), camera_resolution=(1920, 1440)):
        from omni.kit.viewport.utility import get_active_viewport
        from pxr import Gf, UsdGeom, UsdLux

        self.env, self.stage, self.dir = env, stage, Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.res, self.cam_res = tuple(resolution), tuple(camera_resolution)
        self.vp = get_active_viewport()
        self.cam = UsdGeom.Camera.Define(stage, "/World/StillCamera")
        self.cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 200.0))
        self.translate, self.orient = self.cam.AddTranslateOp(), self.cam.AddOrientOp()
        self.dome = UsdLux.DomeLight.Define(stage, "/World/StillLights/dome")
        self.dome.CreateIntensityAttr(DOME_INTENSITY)
        UsdGeom.Imageable(self.dome.GetPrim()).MakeInvisible()
        self.done, self.shots, self.lift_left = set(), [], list(LIFT_CM)
        self.close_t = {}
        self.finished = False
        self.clip = None  # dict(robot, view, every), set by the caller: record a clip instead of the stills
        self.clip_view, self.clip_n, self.clip_k = None, 0, 0

    # -- rendering -------------------------------------------------------------------------------------------
    def _capture(self, name, camera_path, resolution):
        from omni.kit.viewport.utility import capture_viewport_to_file

        self.vp.camera_path, self.vp.resolution = camera_path, resolution
        for _ in range(SETTLE_FRAMES):
            self.env.sim.render()
        capture_viewport_to_file(self.vp, str(self.dir / name))
        for _ in range(4):
            self.env.sim.render()

    def _view(self, name, eye, target, focal_mm):
        from pxr import Gf

        self.translate.Set(Gf.Vec3d(*[float(v) for v in eye]))
        self.orient.Set(Gf.Quatf(*[float(v) for v in look_at(eye, target)]))
        self.cam.GetFocalLengthAttr().Set(float(focal_mm))
        self._capture(name, "/World/StillCamera", self.res)

    def shoot(self, tag, t, views, policy_cameras=(), info=None):
        """views: name -> (eye, target, focal length mm), world frame. policy_cameras: (name, prim path)."""
        from pxr import UsdGeom

        before = (self.vp.camera_path, self.vp.resolution)
        UsdGeom.Imageable(self.dome.GetPrim()).MakeVisible()
        for name, (eye, target, focal) in views.items():
            self._view(f"{tag}_{name}.png", eye, target, focal)
        for name, path in policy_cameras:
            self._capture(f"{tag}_{name}_hd.png", path, self.cam_res)
        UsdGeom.Imageable(self.dome.GetPrim()).MakeInvisible()
        self.vp.camera_path, self.vp.resolution = before
        for _ in range(12):  # the policy cameras' next frame is of the scene as it was
            self.env.sim.render()
        self.shots.append(dict(tag=tag, t=round(t, 3), views=list(views) + [n for n, _ in policy_cameras], **(info or {})))
        (self.dir / "stills.json").write_text(json.dumps(self.shots, indent=1))
        print(f"[stills] {t:6.2f}s {tag}: {len(views) + len(policy_cameras)} images", flush=True)

    def save_policy_images(self, tag, name, images):
        from PIL import Image

        for cam, im in images.items():
            Image.fromarray(im).save(self.dir / f"{tag}_{name}_{cam}_policy.png")

    def clip_poll(self, t, dt, pos, handle, side, rs):
        from omni.kit.viewport.utility import capture_viewport_to_file
        from pxr import Gf, UsdGeom

        c = self.clip
        i = c["robot"]
        last = rs[i]["skill"] != "grasp"
        if last and not self.clip_n:
            return
        if self.clip_view is None:
            self.clip_view = self.arm_views(i, pos[i], handle[i], side[i])[f"{c['view'].split('_')[0]}_am{i}_{c['view'].split('_', 1)[1]}"]
            (self.dir / "frames").mkdir(exist_ok=True)
            print(f"[clip] {t:6.2f}s recording am_{i} from {np.round(self.clip_view[0], 3).tolist()} at {np.round(self.clip_view[1], 3).tolist()}", flush=True)
            self.clip_t0 = t
        # one frame every c["every"] seconds from the start of the grasp, and one when it is over (verified)
        if not last and t - self.clip_t0 < self.clip_k * c["every"] - 1e-6:
            return
        self.clip_k += 1
        eye, target, focal = self.clip_view
        before = (self.vp.camera_path, self.vp.resolution)
        UsdGeom.Imageable(self.dome.GetPrim()).MakeVisible()
        self.translate.Set(Gf.Vec3d(*[float(v) for v in eye]))
        self.orient.Set(Gf.Quatf(*[float(v) for v in look_at(eye, target)]))
        self.cam.GetFocalLengthAttr().Set(float(focal))
        self.vp.camera_path, self.vp.resolution = "/World/StillCamera", self.res
        for _ in range(SETTLE_FRAMES):
            self.env.sim.render()
        capture_viewport_to_file(self.vp, str(self.dir / "frames" / f"{self.clip_n:03d}_t{t - self.clip_t0:04.1f}s.png"))
        for _ in range(3):
            self.env.sim.render()
        UsdGeom.Imageable(self.dome.GetPrim()).MakeInvisible()
        self.vp.camera_path, self.vp.resolution = before
        for _ in range(8):  # the policy cameras' next frame is of the scene as it was
            self.env.sim.render()
        self.shots.append(dict(frame=self.clip_n, t=round(t, 3), since_grasp_start_s=round(t - self.clip_t0, 2), held=bool(rs[i]["held"]), jaw_m=round(float(rs[i]["jaw"]), 4), bar_off_mm=round(float(rs[i]["bar_off"]) * 1000, 1)))
        self.clip_n += 1
        (self.dir / "frames.json").write_text(json.dumps(self.shots, indent=1))
        print(f"[clip] {t:6.2f}s frame {self.clip_n - 1} ({t - self.clip_t0:.1f}s into the grasp)", flush=True)
        self.finished = last

    # -- framing ---------------------------------------------------------------------------------------------
    @staticmethod
    def hero_views(box):
        c = np.array([box[0], box[1], 0.0])
        return {
            "hero_front": (c + (0.0, -4.9, 1.55), c + (0.0, 0.0, 0.95), 24.0),
            "hero_front_high": (c + (0.0, -4.5, 2.9), c + (0.0, 0.0, 0.85), 24.0),
            "hero_quarter_left": (c + (-2.7, -4.2, 2.1), c + (0.0, 0.0, 0.9), 24.0),
            "hero_quarter_right": (c + (2.7, -4.2, 2.1), c + (0.0, 0.0, 0.9), 24.0),
            "hero_tele": (c + (1.2, -7.6, 2.3), c + (0.0, 0.0, 0.95), 40.0),
        }

    @staticmethod
    def drone_views(i, pos, side):
        """side: +1 if the robot's arm points to +x (it stands on the -x side of the box)."""
        p = np.asarray(pos, float)
        tgt = p + (0.0, 0.0, -0.2)
        return {
            f"drone_am{i}_quarter": (p + (-1.5 * side, -2.6, 0.75), tgt, 24.0),
            f"drone_am{i}_front": (p + (0.2 * side, -3.0, 0.3), tgt, 24.0),
            f"drone_am{i}_top": (p + (-1.2 * side, -2.0, 1.9), tgt, 24.0),
        }

    @staticmethod
    def arm_views(i, pos, ee, side):
        p, e = np.asarray(pos, float), np.asarray(ee, float)
        mid = 0.4 * p + 0.6 * e
        return {
            f"arm_am{i}_side": (mid + (0.1 * side, -1.7, 0.2), mid, 28.0),
            f"arm_am{i}_quarter": (mid + (1.0 * side, -1.45, 0.5), mid, 28.0),
            f"arm_am{i}_outside": (mid + (-1.1 * side, -1.4, 0.45), mid, 28.0),
            f"grip_am{i}_close": (e + (0.30 * side, -0.55, 0.22), e, 28.0),
            f"grip_am{i}_side": (e + (0.05 * side, -0.70, 0.12), e, 35.0),
        }

    # -- the run's hook --------------------------------------------------------------------------------------
    def poll(self, t, bots, state):
        """Before a control step. `state`: origin (3,), box (pos, height above start), per robot
        dict(pos, ee, skill, jaw, jaw_open, bar_off, held, cams, images())."""
        o = state["origin"]
        box, dz = state["box"][0] + o, state["box"][1]
        rs = state["robots"]
        pos = [r["pos"] + o for r in rs]
        ee = [r["ee"] + o for r in rs]
        side = [1.0 if p[0] < box[0] else -1.0 for p in pos]

        if self.clip is not None:
            self.clip_poll(t, state["dt"], pos, [r["handle"] + o for r in rs], side, rs)
            return

        def once(tag):
            if tag in self.done:
                return False
            self.done.add(tag)
            return True

        if all(r["skill"] == "grasp" for r in rs) and once("hover"):
            views = self.hero_views(box)
            for i in range(len(rs)):
                views.update(self.drone_views(i, pos[i], side[i]))
            self.shoot("hover", t, views)
        for i, r in enumerate(rs):
            closed = r["skill"] == "grasp" and r["jaw"] < 0.6 * r["jaw_open"] and r["bar_off"] < 0.03
            if closed:
                self.close_t.setdefault(i, t)
            if closed and t - self.close_t[i] > 0.3 and once(f"grasp_am{i}"):
                tag = f"grasp_am{i}"
                self.save_policy_images(tag, f"am{i}", r["images"]())
                self.shoot(tag, t, self.arm_views(i, pos[i], ee[i], side[i]),
                           [(f"am{i}_{n}", path) for n, path in r["cams"].items()],
                           dict(jaw_m=round(r["jaw"], 4), bar_off_mm=round(r["bar_off"] * 1000, 1)))
        if all(r["skill"] == "hold" and r["held"] for r in rs):
            if once("grasped"):
                views = self.hero_views(box)
                for i in range(len(rs)):
                    views.update(self.arm_views(i, pos[i], ee[i], side[i]))
                self.shoot("grasped", t, views, info=dict(box_height_cm=round(float(dz) * 100, 2)))
            if self.lift_left and dz * 100 >= self.lift_left[0]:
                cm = self.lift_left.pop(0)
                views = self.hero_views(box)
                for i in range(len(rs)):
                    views.update(self.drone_views(i, pos[i], side[i]))
                    views.update(self.arm_views(i, pos[i], ee[i], side[i]))
                self.shoot(f"lift_{cm:02d}cm", t, views, info=dict(box_height_cm=round(float(dz) * 100, 2)))
                self.finished = not self.lift_left
