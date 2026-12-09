import math
import unittest

import torch

from aetos_multiam.tasks.rotor_interaction import RotorInteractionCfg, interaction_accelerations


def reference(points, mode, ah, az, length, active=None):
    """The law as written in Wind_disturbance_simulation_part2, one pair at a time."""
    n = len(points)
    active = [True] * n if active is None else active
    out = [[0.0, 0.0, 0.0] for _ in range(n)]
    for i in range(n):
        if not active[i]:  # the source simulation zeroes vehicles that are not airborne
            continue
        for j in range(n):
            if i == j or not active[j]:
                continue
            dx, dy = points[i][0] - points[j][0], points[i][1] - points[j][1]
            d = math.hypot(dx, dy)
            g = 1.0 / (1.0 + (d / length) ** 2)
            if mode in ("horizontal", "both"):
                out[i][0] += ah * g * dx / d
                out[i][1] += ah * g * dy / d
            if mode in ("vertical", "both"):
                out[i][2] -= az * g
    return torch.tensor(out)


class RotorInteractionTest(unittest.TestCase):
    def test_matches_the_reference_law(self):
        torch.manual_seed(0)
        pos = torch.rand(5, 4, 3) * 6.0
        for mode in ("horizontal", "vertical", "both"):
            cfg = RotorInteractionCfg(mode, 0.7, 0.4, 1.5)
            got = interaction_accelerations(pos, cfg)
            for e in range(pos.shape[0]):
                want = reference(pos[e].tolist(), mode, 0.7, 0.4, 1.5)
                self.assertTrue(torch.allclose(got[e], want, atol=1e-5), (mode, e))

    def test_two_vehicles_at_the_half_length(self):
        # d = L: g = 1/2, so each is pushed apart by A_h/2 and down by A_z/2.
        pos = torch.tensor([[[0.0, 0.0, 1.0], [2.0, 0.0, 3.0]]])
        acc = interaction_accelerations(pos, RotorInteractionCfg("both", 0.5, 0.5, 2.0))
        self.assertTrue(torch.allclose(acc[0, 0], torch.tensor([-0.25, 0.0, -0.25])))
        self.assertTrue(torch.allclose(acc[0, 1], torch.tensor([0.25, 0.0, -0.25])))

    def test_off_and_single_vehicle_are_zero(self):
        pos = torch.rand(3, 2, 3)
        self.assertEqual(float(interaction_accelerations(pos, RotorInteractionCfg()).abs().max()), 0.0)
        one = interaction_accelerations(torch.rand(3, 1, 3), RotorInteractionCfg("both"))
        self.assertEqual(float(one.abs().max()), 0.0)

    def test_inactive_vehicle_neither_disturbs_nor_is_disturbed(self):
        pos = torch.tensor([[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.5, 1.0]]])
        active = torch.tensor([[True, False, True]])
        cfg = RotorInteractionCfg("both", 0.5, 0.5, 2.0)
        got = interaction_accelerations(pos, cfg, active)
        want = reference(pos[0].tolist(), "both", 0.5, 0.5, 2.0, active[0].tolist())
        self.assertTrue(torch.allclose(got[0], want, atol=1e-6))
        self.assertEqual(float(got[0, 1].abs().max()), 0.0)

    def test_coincident_xy_gives_no_horizontal_push_and_stays_finite(self):
        pos = torch.tensor([[[1.0, 1.0, 1.0], [1.0, 1.0, 2.0]]])
        acc = interaction_accelerations(pos, RotorInteractionCfg("both", 0.5, 0.5, 2.0))
        self.assertTrue(torch.isfinite(acc).all())
        self.assertEqual(float(acc[..., :2].abs().max()), 0.0)
        self.assertTrue(torch.allclose(acc[..., 2], torch.full((1, 2), -0.5)))

    def test_rejects_bad_settings(self):
        with self.assertRaises(ValueError):
            RotorInteractionCfg("sideways")
        with self.assertRaises(ValueError):
            RotorInteractionCfg("both", length_m=0.0)


if __name__ == "__main__":
    unittest.main()
