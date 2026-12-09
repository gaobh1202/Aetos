"""Close-up stills of the key steps, for figures (``--stills DIR``).

Rendering only: the camera, the resolution and one dome light. Nothing here
touches the simulated state or the recorded episode.
"""
from pathlib import Path

import numpy as np

RESOLUTION = (1280, 720)
DOME_INTENSITY = 400.0  # as scripts/run_cabinet_grasp_demo.py: the bay's one sun leaves undersides black

#: task -> {phase: seconds after the phase starts}. The start of a phase is
#: the end of the one before it.
SHOTS = dict(
    assembly={'a0_insertion_alignment': (0.,), 'a1_compliant_insertion': (0., 3.), 'a1_compliant_settle': (0.,)},
    handover={'a1_pregrasp': (0.,), 'donor_retreat': (0., 1.5), 'physical_drop': (0.4,)},
)
#: task -> {view: (eye, target)}, metres from the focus (the gear base / the hammer).
#: 'hero' frames both aircraft around the part; the others are plainer alternatives.
VIEWS = dict(
    assembly={'hero': ((1.6, -2.1, 1.15), (-.25, 0., .4)), 'quarter': ((1.5, -1.9, 1.0), (0., 0., .25)),
              'near': ((.5, -1.3, .6), (0., 0., .15))},
    handover={'hero': ((.7, -1.75, .45), (.1, 0., 0.)), 'front': ((0., -2.4, .5), (0., 0., .05)),
              'near': ((.3, -1.4, .35), (0., 0., .0))},
)


class Stills:
    def __init__(self, rt, directory):
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        from pxr import UsdLux
        self.rt, self.dir = rt, Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.vp = get_active_viewport()
        self.vp.resolution = RESOLUTION
        self.camera = ViewportCameraState('/OmniverseKit_Persp', self.vp)
        UsdLux.DomeLight.Define(rt.env.sim.stage, '/World/VideoLights/dome').CreateIntensityAttr(DOME_INTENSITY)
        self.pending = []   # (step due, phase, seconds)
        self.count = 0

    def focus(self):
        rt = self.rt
        if rt.task == 'assembly':
            return rt.env.gear_base.get_world_pose()[0].reshape(-1, 3)[0].cpu().numpy()
        return rt.object_pose(0)[0]

    def phase_started(self, phase):
        for seconds in SHOTS[self.rt.task].get(phase, ()):
            self.pending.append((self.rt.step+round(seconds/self.rt.dt), phase, seconds))

    def poll(self):
        """Before a control step: take the shots that are due."""
        due = [x for x in self.pending if x[0] <= self.rt.step]
        if not due:
            return
        self.pending = [x for x in self.pending if x[0] > self.rt.step]
        for _, phase, seconds in due:
            self.shoot(phase, seconds)

    def shoot(self, phase, seconds):
        from omni.kit.viewport.utility import capture_viewport_to_file
        from pxr import Gf
        focus = self.focus()
        for view, (eye, target) in VIEWS[self.rt.task].items():
            self.camera.set_position_world(Gf.Vec3d(*(focus+np.array(eye)).tolist()), True)
            self.camera.set_target_world(Gf.Vec3d(*(focus+np.array(target)).tolist()), True)
            for _ in range(24):   # let the denoiser settle on the new view
                self.rt.env.sim.render()
            name = f'{self.count:02d}_{phase}_{seconds:.1f}s_{view}.png'
            capture_viewport_to_file(self.vp, str(self.dir/name))
            for _ in range(3):
                self.rt.env.sim.render()
        self.count += 1
        print(f'[demo] still phase={phase}+{seconds}s focus={focus.round(3).tolist()} '
              f'agents={[a.position.round(3).tolist() for a in self.rt.agents]}', flush=True)


def replay(rt, episode, directory):
    """Stills of a recorded episode (recording.py's NPZ): its states at the key
    steps are written into the scene and rendered; nothing is simulated again
    but the one physics step that carries the poses to the renderer."""
    import json
    import torch
    data = np.load(episode, allow_pickle=True)
    names = json.loads(Path(episode).with_suffix('.json').read_text())['phase_names']
    stills = Stills(rt, directory)
    tensor = lambda x: torch.as_tensor(np.asarray(x)[None], dtype=torch.float32, device=rt.device)
    for phase, offsets in SHOTS[rt.task].items():
        start = int(np.argmax(data['phase'] == names.index(phase)))
        for seconds in offsets:
            k = start+round(seconds/rt.dt)
            for _ in range(2):   # the second pass removes what one step of gravity moved
                for i, a in enumerate(rt.agents):
                    state = data[f'a{i}_drone_state'][k]
                    a.drone.set_world_poses(tensor(state[:3]), tensor(state[3:7]))
                    a.drone.set_velocities(torch.zeros(1, 6, device=rt.device))
                    q = tensor(data[f'a{i}_arm_q'][k])
                    a.view.set_joint_positions(q.reshape(1, 1, -1), joint_indices=a.indices)
                    a.view.set_joint_velocities(torch.zeros(1, 1, a.view.num_dof, device=rt.device))
                    a.am.hold_joints(q)
                for j, obj in enumerate(rt.objects):
                    pose = data['object_pose'][k, j]
                    obj._view.set_world_poses(tensor(pose[:3]), tensor(pose[3:]))
                    obj._view.set_velocities(torch.zeros(1, 6, device=rt.device))
                rt.env.sim.step(render=False)
            print(f'[demo] replay step={k} t={float(data["t"][k]):.3f}', flush=True)
            stills.shoot(phase, seconds)
