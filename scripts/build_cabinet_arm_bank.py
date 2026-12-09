"""Arm motion banks for the AerialCabinetGrasp airframes' flight training (AerialWaypointTrackFahexa / ...Hummingbird).

No arm demos exist for these two robots yet, so the bank is made from the joint targets of one scripted run
(scripts/run_cabinet_grasp_demo.py --out demo.npz): windows of that recording, plus the same windows with every
arm joint's excursion scaled and offset at random, so the drone also flies under arm motions near the scripted ones.
The hummingbird's two arm joints never move in the scripted run (the arm hangs straight down); its bank adds
smooth swings of up to --swing rad on both, an assumed range for what a learned arm policy will do.

    python scripts/build_cabinet_arm_bank.py --demo demo.npz

Same file layout as scripts/build_arm_motion_bank.py; rebuild from real demos once the arm skills are collected.
"""
import argparse
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--demo", required=True)
p.add_argument("--swing", type=float, default=0.5)
p.add_argument("--copies", type=int, default=6)
args = p.parse_args()
z, rng, FPS, T = np.load(args.demo, allow_pickle=True), np.random.default_rng(0), 25.0, 125
step = int(round(1.0 / (FPS * float(z["t"][1] - z["t"][0]))))


def windows(x):
    x = x[::step]
    w = [x[i:i + T] for i in range(0, len(x) - T, T // 2)]
    moving = [a for a in w if np.ptp(a, 0).max() > 1e-3]
    return moving + w[:: max(1, len(w) // 4)]  # every window something moves in, and a few still ones


def save(name, eps, joints):
    out = REPO / f"aetos_multiam/data/arm_motion/{name}.npz"
    a = np.stack(eps).astype(np.float32)
    np.savez_compressed(out, action=a, q=a, length=np.full(len(a), T), fps=FPS, joint_names=np.array(joints))
    print(f"{name}: {len(a)} episodes, range {a.min((0, 1)).round(3)} .. {a.max((0, 1)).round(3)} -> {out}")


hexa = []
for k in ("a0_arm_target", "a1_arm_target"):
    for w in windows(z[k]):
        hexa.append(w)
        for _ in range(args.copies):
            v = w.copy()
            v[:, :4] = v[:, :4] * rng.uniform(0.8, 1.15, 4) + rng.uniform(-0.1, 0.1, 4) * (np.abs(w[:, :4]).max(0) > 0)
            hexa.append(v)
save("cabinet_fahexa_bank", hexa, ["arm_link1_pitch_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint",
                                   "arm_link4_roll_joint", "arm_lfinger_joint", "arm_rfinger_joint"])

hum, u = [], np.linspace(0, 1, T)[:, None]
for w in windows(z["a2_arm_target"]):
    w = np.concatenate([w, w[:, -1:]], 1)  # sixth column: the last finger again
    hum.append(w)
    for _ in range(args.copies):
        v = w.copy()
        a, b = rng.uniform(-args.swing, args.swing, (2, 2))
        v[:, :2] = a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * u))
        hum.append(v)
save("cabinet_hummingbird_bank", hum, ["R1", "R2", "finger_1", "finger_2", "finger_3", "finger_3"])
