"""aetos_multiam.compat picks the Isaac Sim / torchrl names of the running install.

No simulator here: stand-in modules play the Isaac Sim 4.1 layout
(``omni.isaac.*``, old torchrl spec names) and the Isaac Sim 6 one.
"""
import importlib
import sys
import types
import unittest
from unittest import mock

import torch


def _module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def _tree(leaves):
    """sys.modules entries for dotted leaf modules and all their parents."""
    mods = {}
    for name, attrs in leaves.items():
        parts = name.split(".")
        for i in range(1, len(parts)):
            mods.setdefault(".".join(parts[:i]), _module(".".join(parts[:i])))
        mods[name] = _module(name, **attrs)
    for name, m in mods.items():
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(mods[parent], child, m)
    return mods


class Marker:
    def __init__(self, tag):
        self.tag = tag


LEGACY = {  # Isaac Sim 4.1 + torchrl 0.3
    "omni.isaac.kit": {"SimulationApp": Marker("old")},
    "omni.isaac.core.simulation_context": {"SimulationContext": Marker("old")},
    "omni.isaac.core.world": {"World": Marker("old")},
    "omni.isaac.core.objects": {"FixedCuboid": Marker("old"), "VisualCuboid": Marker("old")},
    "omni.isaac.core.utils.prims": {"tag": "old"},
    "omni.isaac.core.utils.stage": {"get_current_stage": Marker("old")},
    "omni.isaac.core.utils.viewports": {"set_camera_view": Marker("old")},
    "omni.isaac.sensor": {"Camera": Marker("old")},
    "omni.isaac.core.prims": {"RigidPrimView": Marker("old view"), "RigidPrim": Marker("old single")},
    "omni.isaac.core.articulations": {"Articulation": Marker("old")},
    "torchrl.data": {
        "CompositeSpec": Marker("old"),
        "UnboundedContinuousTensorSpec": Marker("old"),
        "BoundedTensorSpec": Marker("old"),
    },
}
CURRENT = {  # Isaac Sim 6 + torchrl 0.15
    "isaacsim": {"SimulationApp": Marker("new")},
    "isaacsim.core.api.simulation_context": {"SimulationContext": Marker("new")},
    "isaacsim.core.api.world": {"World": Marker("new")},
    "isaacsim.core.api.objects": {"FixedCuboid": Marker("new"), "VisualCuboid": Marker("new")},
    "isaacsim.core.utils.prims": {"tag": "new"},
    "isaacsim.core.utils.stage": {"get_current_stage": Marker("new")},
    "isaacsim.core.utils.viewports": {"set_camera_view": Marker("new")},
    "isaacsim.sensors.camera": {"Camera": Marker("new")},
    "isaacsim.core.prims": {
        "RigidPrim": Marker("new view"),
        "SingleRigidPrim": Marker("new single"),
        "SingleArticulation": Marker("new"),
    },
    "torchrl.data": {"Composite": Marker("new"), "Unbounded": Marker("new"), "Bounded": Marker("new")},
}
ROOTS = ("omni", "isaacsim", "torchrl")


class CompatTest(unittest.TestCase):
    def _compat(self, leaves):
        """A fresh aetos_multiam.compat that can only see `leaves`."""
        hidden = {k: None for k in sys.modules if k.split(".")[0] in ROOTS}
        hidden.update({root: None for root in ROOTS})  # None in sys.modules: import fails
        hidden.update(_tree(leaves))
        patcher = mock.patch.dict(sys.modules, hidden)
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.modules.pop("aetos_multiam.compat", None)
        self.addCleanup(sys.modules.pop, "aetos_multiam.compat", None)
        return importlib.import_module("aetos_multiam.compat")

    def test_every_name_resolves_on_the_isaac_sim_4_layout(self):
        compat = self._compat(LEGACY)
        for name in compat._NAMES:
            value = getattr(compat, name)
            tag = value.tag
            self.assertTrue(tag.startswith("old"), (name, tag))
        self.assertEqual(compat.RigidPrimView.tag, "old view")
        self.assertEqual(compat.SingleRigidPrim.tag, "old single")

    def test_every_name_resolves_on_the_isaac_sim_6_layout(self):
        compat = self._compat(CURRENT)
        for name in compat._NAMES:
            self.assertTrue(getattr(compat, name).tag.startswith("new"), name)
        self.assertEqual(compat.RigidPrimView.tag, "new view")
        self.assertEqual(compat.SingleRigidPrim.tag, "new single")

    def test_the_new_name_wins_when_both_exist(self):
        both = dict(LEGACY)
        both.update(CURRENT)  # torchrl.data: new names only, as in a real install
        compat = self._compat(both)
        self.assertEqual(compat.SimulationContext.tag, "new")
        self.assertEqual(compat.prim_utils.tag, "new")

    def test_importing_the_module_needs_no_simulator(self):
        compat = self._compat({})
        with self.assertRaises(ImportError) as ctx:
            compat.SimulationContext
        self.assertIn("omni.isaac.core.simulation_context", str(ctx.exception))
        with self.assertRaises(AttributeError):
            compat.no_such_name

    def test_physics_sim_view_reads_either_attribute(self):
        compat = self._compat({})
        new = types.SimpleNamespace(physics_sim_view="view6", _physics_sim_view="stale")
        old = types.SimpleNamespace(_physics_sim_view="view4")
        self.assertEqual(compat.physics_sim_view(new), "view6")
        self.assertEqual(compat.physics_sim_view(old), "view4")

    def test_call_rotors_matches_the_installed_rotor_group(self):
        compat = self._compat({})

        class NewRotors(torch.nn.Module):  # Isaac Sim 6 tree: params passed to forward
            def forward(self, cmds, params=None):
                return cmds * params["KF"], cmds * params["KM"]

        cmds = torch.rand(3, 1, 4)
        params = {"KF": torch.full((3, 1, 4), 2.0), "KM": torch.full((3, 1, 4), 0.5)}
        thrusts, moments = compat.call_rotors(NewRotors(), cmds, params)
        self.assertTrue(torch.equal(thrusts, cmds * 2.0))
        self.assertTrue(torch.equal(moments, cmds * 0.5))

        class OldRotors:  # 4.1 tree: a make_functional module, called per drone under vmap
            def forward(self, cmds):
                raise AssertionError("called through __call__ under vmap")

            def __call__(self, cmds, params):
                assert cmds.shape == (4,), cmds.shape  # both batch dims stripped
                return cmds * params, cmds + params

        scale = torch.full((3, 1, 4), 2.0)
        thrusts, moments = compat.call_rotors(OldRotors(), cmds, scale)
        self.assertTrue(torch.equal(thrusts, cmds * 2.0))
        self.assertTrue(torch.equal(moments, cmds + 2.0))


if __name__ == "__main__":
    unittest.main()
