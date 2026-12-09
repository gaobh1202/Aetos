"""Inter-vehicle rotor-wash disturbance between the aerial manipulators of one env.

A batched torch port of the "artificial distance-dependent acceleration" law of
Wind_disturbance_simulation_part2 (``dual_uav_interaction/interaction.py``, MIT,
Chenghao Huang and PolyU-ISE RAIDS Lab). Receiver ``i`` is pushed away from
every other active vehicle ``j`` in the horizontal plane and pressed down:

    d_ij   = horizontal distance between i and j
    g_ij   = 1 / (1 + (d_ij / L)^2)
    a_i,xy = sum_j  A_h * g_ij * e_(j->i)
    a_i,z  = -sum_j A_z * g_ij

This is a phenomenological disturbance for robustness tests and domain
randomization, NOT a calibrated wake: it depends on the horizontal distance
only (a vehicle directly below another is treated like one beside it) and it is
a uniform acceleration, so it carries no tilting moment of its own.
"""
from dataclasses import dataclass

import torch

MODES = ("off", "horizontal", "vertical", "both")


@dataclass(frozen=True)
class RotorInteractionCfg:
    mode: str = "off"
    horizontal_m_s2: float = 0.5  # A_h: outward acceleration from one source at zero distance
    vertical_m_s2: float = 0.5    # A_z: downward acceleration from one source at zero distance
    length_m: float = 2.0         # L: horizontal distance at which the strength has halved

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"interaction.mode must be one of {MODES}, got {self.mode!r}")
        if self.horizontal_m_s2 < 0 or self.vertical_m_s2 < 0 or self.length_m <= 0:
            raise ValueError(f"interaction amplitudes must be >= 0 and length_m > 0, got {self}")

    @classmethod
    def from_cfg(cls, node) -> "RotorInteractionCfg":
        """``cfg.task.interaction`` (a mapping, or None for off)."""
        return cls() if node is None else cls(**{k: node[k] for k in node})

    @property
    def enabled(self) -> bool:
        return self.mode != "off"


def interaction_accelerations(pos: torch.Tensor, cfg: RotorInteractionCfg, active: torch.Tensor = None) -> torch.Tensor:
    """World acceleration on each vehicle from all the others.

    pos:    (..., A, 3) vehicle positions, z up; only differences within one env are used.
    active: (..., A) bool, vehicles that take part (rotors loaded). An inactive vehicle
            neither disturbs the others nor is disturbed. None = all active.
    Returns (..., A, 3), m/s^2.
    """
    acc = torch.zeros_like(pos)
    n = pos.shape[-2]
    if not cfg.enabled or n < 2:
        return acc
    delta = pos[..., :, None, :2] - pos[..., None, :, :2]  # [receiver, source], points away from the source
    dist = delta.norm(dim=-1)
    gain = 1.0 / (1.0 + (dist / cfg.length_m) ** 2)
    pair = ~torch.eye(n, dtype=torch.bool, device=pos.device)
    if active is not None:
        pair = pair & active[..., :, None] & active[..., None, :]
    gain = gain * pair
    if cfg.mode in ("horizontal", "both"):
        # Coincident in XY: no horizontal direction, so no horizontal push.
        direction = torch.where(dist[..., None] > 1e-6, delta / dist.clamp_min(1e-6)[..., None], torch.zeros_like(delta))
        acc[..., :2] = cfg.horizontal_m_s2 * (gain[..., None] * direction).sum(-2)
    if cfg.mode in ("vertical", "both"):
        acc[..., 2] = -cfg.vertical_m_s2 * gain.sum(-1)
    return acc
