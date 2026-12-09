"""Frames of a run with a transparent background (RGBA PNG): only chosen prims of the scene are drawn.

For each frame everything else is hidden and the viewport is rendered twice, over black and over white; the scene
is then shown again, so cameras that feed a policy see the whole scene as in any other run. Where the two pictures
agree a kept prim covers the pixel; their difference is how much of the background shows through (edges, thin
parts). The pairs are turned into RGBA files by :meth:`finish`, after the run.
"""
from pathlib import Path

import numpy as np

ENV = "/World/envs/env_0"


class TransparentFrames:
    def __init__(self, stage, sim, viewport, out_dir, views, names=(), settle=8, log=print):
        """views: views whose first prim lies in what stays; names: further prims right under the env, by name."""
        import carb
        from pxr import Usd, UsdGeom, UsdLux

        self.sim, self.vp, self.dir, self.settle = sim, viewport, Path(out_dir), settle
        # what stays, whole: the prim right under the env
        keep = sorted({"/".join(str(v.prim_paths[0]).split("/")[:5]) for v in views} | {f"{ENV}/{n}" for n in names})
        assert all(k.startswith(ENV + "/") and stage.GetPrimAtPath(k).IsValid() for k in keep), keep
        above = {k[:i] for k in keep for i, ch in enumerate(k) if ch == "/" and i} | {"/"}
        self.backdrop = []
        walk = iter(Usd.PrimRange(stage.GetPseudoRoot()))
        for prim in walk:
            path = str(prim.GetPath())
            if path in above:
                continue
            if path in keep or prim.IsA(UsdGeom.Camera) or prim.HasAPI(UsdLux.LightAPI):
                walk.PruneChildren()
                continue
            # a container that is not drawable itself, or that holds a light or a camera: its children one by one
            if not prim.IsA(UsdGeom.Imageable) or any(q.IsA(UsdGeom.Camera) or q.HasAPI(UsdLux.LightAPI) for q in Usd.PrimRange(prim)):
                continue
            walk.PruneChildren()
            if UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible:
                self.backdrop.append(UsdGeom.Imageable(prim))
                log(f"[run] transparent frames: hides {path}", flush=True)
        log(f"[run] transparent frames: shows {keep}", flush=True)
        self.rs = carb.settings.get_settings()
        self.bg0 = (self.rs.get("/rtx/background/source/type"), self.rs.get("/rtx/background/source/color"))

    def capture(self, stem):
        """The current state as <stem>.black.png and <stem>.white.png."""
        from omni.kit.viewport.utility import capture_viewport_to_file

        for im in self.backdrop:
            im.MakeInvisible()
        self.rs.set("/rtx/background/source/type", "color")
        for tone, rgb in (("black", (0.0, 0.0, 0.0)), ("white", (1.0, 1.0, 1.0))):
            self.rs.set("/rtx/background/source/color", rgb)
            for _ in range(self.settle):
                self.sim.render()
            capture_viewport_to_file(self.vp, str(self.dir / f"{stem}.{tone}.png"))
            for _ in range(3):  # the capture is of the next rendered frame
                self.sim.render()
        for im in self.backdrop:
            im.MakeVisible()
        if self.bg0[0] is not None:
            self.rs.set("/rtx/background/source/type", self.bg0[0])
        if self.bg0[1] is not None:
            self.rs.set("/rtx/background/source/color", self.bg0[1])
        for _ in range(4):  # the robots' cameras are back on the whole scene before a policy reads them
            self.sim.render()

    def finish(self):
        """Every pair -> <stem>.png (RGBA, colour not premultiplied); the pairs are removed. Returns how many."""
        from PIL import Image
        from scipy.ndimage import binary_erosion

        for _ in range(10):  # the last files are written a few frames after they are asked for
            self.sim.render()
        made = 0
        for kp in sorted(self.dir.glob("*.black.png")):
            wp = kp.with_name(kp.name.replace(".black.", ".white."))
            if not wp.exists():
                continue
            k, w = (np.asarray(Image.open(x).convert("RGB"), np.float32) / 255.0 for x in (kp, wp))
            d = (w - k).mean(-1, keepdims=True)
            span = float(np.percentile(d, 99.5))  # the bare background: far more than 0.5 % of the picture
            assert span > 0.5, f"{kp.name}: the background colour did not change the picture ({span:.3f})"
            alpha = np.clip(1.0 - d / span, 0.0, 1.0)
            alpha[alpha < 0.01], alpha[alpha > 0.99] = 0.0, 1.0
            # the white background also reflects in glossy parts: two pixels inside the silhouette everything is opaque
            alpha[binary_erosion(alpha[..., 0] > 0.5, iterations=2)] = 1.0
            bare = k[alpha[..., 0] == 0.0]
            rgb = np.clip((k - (bare.mean(0) if len(bare) else 0.0) * (1.0 - alpha)) / np.maximum(alpha, 1e-3), 0.0, 1.0)
            Image.fromarray(np.round(np.concatenate([rgb, alpha], -1) * 255).astype(np.uint8), "RGBA").save(kp.with_name(kp.name.replace(".black.", ".")))
            kp.unlink()
            wp.unlink()
            made += 1
        return made
