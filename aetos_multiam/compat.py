"""One source tree for Isaac Sim 4.1 and Isaac Sim 6.

Isaac Sim 4.5 renamed ``omni.isaac.*`` to ``isaacsim.*`` and torchrl 0.4+
renamed its spec classes. Everything in this package and its scripts imports
the affected names from here, and gets whichever one the running install has:

    from aetos_multiam.compat import SimulationContext, prim_utils, Composite

==========================  =====================================  =========================================
name here                   Isaac Sim >= 4.5 / torchrl >= 0.4      Isaac Sim 4.1 / torchrl 0.3
==========================  =====================================  =========================================
``SimulationApp``           ``isaacsim``                           ``omni.isaac.kit``
``SimulationContext``       ``isaacsim.core.api.simulation_...``   ``omni.isaac.core.simulation_context``
``World``                   ``isaacsim.core.api.world``            ``omni.isaac.core.world``
``FixedCuboid`` ...         ``isaacsim.core.api.objects``          ``omni.isaac.core.objects``
``prim_utils`` (module)     ``isaacsim.core.utils.prims``          ``omni.isaac.core.utils.prims``
``get_current_stage``       ``isaacsim.core.utils.stage``          ``omni.isaac.core.utils.stage``
``set_camera_view``         ``isaacsim.core.utils.viewports``      ``omni.isaac.core.utils.viewports``
``Camera``                  ``isaacsim.sensors.camera``            ``omni.isaac.sensor``
``RigidPrimView``           ``isaacsim.core.prims.RigidPrim``      ``omni.isaac.core.prims.RigidPrimView``
``SingleRigidPrim``         ``isaacsim.core.prims``                ``omni.isaac.core.prims.RigidPrim``
``SingleArticulation``      ``isaacsim.core.prims``                ``omni.isaac.core.articulations.Articulation``
``Composite``               ``torchrl.data.Composite``             ``torchrl.data.CompositeSpec``
``Unbounded``               ``torchrl.data.Unbounded``             ``...UnboundedContinuousTensorSpec``
``Bounded``                 ``torchrl.data.Bounded``               ``torchrl.data.BoundedTensorSpec``
==========================  =====================================  =========================================

Names resolve on first access (PEP 562), not when this module is imported:
all of them but ``SimulationApp`` only exist once the app is running, and
the data-only parts of the package must import without a simulator.

The matching OmniDrones tree is chosen when its patch is applied
(``third_party/omnidrones/apply.sh <checkout> 4|6``).
"""

import importlib
import inspect

# name -> ((module, attribute or None for the module itself), ...), newest first
_NAMES = {
    "SimulationApp": (("isaacsim", "SimulationApp"), ("omni.isaac.kit", "SimulationApp")),
    "SimulationContext": (
        ("isaacsim.core.api.simulation_context", "SimulationContext"),
        ("omni.isaac.core.simulation_context", "SimulationContext"),
    ),
    "World": (("isaacsim.core.api.world", "World"), ("omni.isaac.core.world", "World")),
    "FixedCuboid": (("isaacsim.core.api.objects", "FixedCuboid"), ("omni.isaac.core.objects", "FixedCuboid")),
    "VisualCuboid": (("isaacsim.core.api.objects", "VisualCuboid"), ("omni.isaac.core.objects", "VisualCuboid")),
    "prim_utils": (("isaacsim.core.utils.prims", None), ("omni.isaac.core.utils.prims", None)),
    "get_current_stage": (
        ("isaacsim.core.utils.stage", "get_current_stage"),
        ("omni.isaac.core.utils.stage", "get_current_stage"),
    ),
    "set_camera_view": (
        ("isaacsim.core.utils.viewports", "set_camera_view"),
        ("omni.isaac.core.utils.viewports", "set_camera_view"),
    ),
    "Camera": (("isaacsim.sensors.camera", "Camera"), ("omni.isaac.sensor", "Camera")),
    "RigidPrimView": (("isaacsim.core.prims", "RigidPrim"), ("omni.isaac.core.prims", "RigidPrimView")),
    "SingleRigidPrim": (("isaacsim.core.prims", "SingleRigidPrim"), ("omni.isaac.core.prims", "RigidPrim")),
    "SingleArticulation": (
        ("isaacsim.core.prims", "SingleArticulation"),
        ("omni.isaac.core.articulations", "Articulation"),
    ),
    "Composite": (("torchrl.data", "Composite"), ("torchrl.data", "CompositeSpec")),
    "Unbounded": (("torchrl.data", "Unbounded"), ("torchrl.data", "UnboundedContinuousTensorSpec")),
    "Bounded": (("torchrl.data", "Bounded"), ("torchrl.data", "BoundedTensorSpec")),
}

__all__ = sorted(_NAMES) + ["physics_sim_view", "call_rotors"]


def _resolve(name):
    first_error = None
    for module_name, attr in _NAMES[name]:
        try:
            module = importlib.import_module(module_name)
            return module if attr is None else getattr(module, attr)
        except (ImportError, AttributeError) as e:
            first_error = first_error or e
    tried = ", ".join(m if a is None else f"{m}.{a}" for m, a in _NAMES[name])
    raise ImportError(
        f"aetos_multiam.compat.{name}: none of [{tried}] could be imported "
        f"(is the SimulationApp running?): {first_error}"
    ) from first_error


def __getattr__(name):
    if name not in _NAMES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = _resolve(name)
    globals()[name] = value  # resolved once
    return value


def __dir__():
    return __all__


def physics_sim_view(sim=None):
    """The simulation's PhysX tensor view (``None`` before physics has started).

    A public ``SimulationContext.physics_sim_view`` from Isaac Sim 4.5 on;
    4.1 only has the ``_physics_sim_view`` attribute.
    """
    if sim is None:
        sim = __getattr__("SimulationContext").instance()
    if hasattr(sim, "physics_sim_view"):
        return sim.physics_sim_view
    return sim._physics_sim_view


def call_rotors(rotors, rotor_cmds, rotor_params):
    """``(thrusts, moments)`` of an OmniDrones ``RotorGroup`` for per-drone ``rotor_params``.

    The Isaac Sim 6 OmniDrones tree passes the params straight to
    ``RotorGroup.forward``; the 4.1 tree goes through
    ``tensordict.nn.make_functional`` and a nested ``vmap``, which newer
    tensordict no longer has. Which one is installed is read off ``forward``.
    """
    if "params" in inspect.signature(rotors.forward).parameters:
        return rotors(rotor_cmds, rotor_params)
    from torch.func import vmap

    return vmap(vmap(rotors, randomness="different"), randomness="same")(rotor_cmds, rotor_params)
