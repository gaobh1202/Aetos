"""AetosObject -- thin USD-prim wrapper for task objects (robosuite ``MujocoObject`` analog).

Spawning splices a referenced USD into the template env namespace (same
cloning mechanism the robot uses); ``initialize`` then grabs an
``ArticulationView`` (for objects with internal joints, like a button's
plunger) or a plain ``RigidPrimView`` (for rigid fixtures).
"""

from aetos_multiam.compat import prim_utils
from aetos_multiam.compat import SimulationContext
from aetos_multiam.compat import physics_sim_view
from omni_drones.views import ArticulationView, RigidPrimView

from aetos_multiam.utils import yaw_deg_to_quat


class AetosObject:
    usd_path: str
    has_joints: bool = False

    def __init__(
        self,
        name: str,
        translation=(0.0, 0.0, 0.0),
        orientation=None,
        yaw_deg: float = 0.0,
        scale: float = 1.0,
    ):
        self.name = name
        self.translation = translation
        self.orientation = orientation if orientation is not None else (
            yaw_deg_to_quat(yaw_deg) if yaw_deg else None
        )
        self.scale = scale
        self._view = None

    def spawn(self, template_env_ns: str) -> str:
        prim_path = f"{template_env_ns}/{self.name}"
        prim_utils.create_prim(
            prim_path,
            usd_path=self.usd_path,
            translation=self.translation,
            orientation=self.orientation,
            scale=(self.scale, self.scale, self.scale) if self.scale != 1.0 else None,
        )
        return prim_path

    def initialize(self, prim_paths_expr: str) -> None:
        if self.has_joints:
            self._view = ArticulationView(prim_paths_expr, reset_xform_properties=False)
        else:
            self._view = RigidPrimView(prim_paths_expr, reset_xform_properties=False)
        # Hand it the context's own physics view rather than letting it build a
        # second one: creating another simulation view invalidates every handle
        # already taken out of the first, which is how a robot initialized
        # earlier ends up segfaulting on its next read (same trap as
        # AerialManipulationEnv._setup_references).
        self._view.initialize(physics_sim_view())

    def get_world_pose(self, clone: bool = False):
        """Root prim world pose -- good enough as a coarse position proxy for
        reward shaping; use a dedicated body-level view for anything precise."""
        return self._view.get_world_poses(clone=clone)
