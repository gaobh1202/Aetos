"""Stills of the key stages of an AerialTransport run, for the planning panel of the method figure.

Runs scripts/run_transport_program.py unchanged (same arguments, --stills DIR required) with another set of
moments: initial, at the pregrasp bases, at the grasp bases, grasped, mid-carry, placed, released. With
--miss ROBOT the hover reference of that robot is displaced during its FIRST grasp attempt (PLANFIG_MISS_OFFSET,
metres outward and up), so the attempt is made from a wrong base position; the executor's own check then finds the
grasp missed and re-runs the skill from the planned base. The moment before that check is the `fail` still.

    python scripts/transport_plan_figure.py --miss 1 --scene ... --program ... --arm-policy ... --release-policy ... --stills DIR
"""
import os
import runpy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MISS = None
if "--miss" in sys.argv:
    k = sys.argv.index("--miss")
    MISS = int(sys.argv[k + 1])
    del sys.argv[k:k + 2]
OUT_M, UP_M = [float(v) for v in os.environ.get("PLANFIG_MISS_OFFSET", "0.12,0.08").split(",")]
GRASP_S = float(sys.argv[sys.argv.index("--grasp-seconds") + 1]) if "--grasp-seconds" in sys.argv else 8.0

import transport_stills as ts  # noqa: E402


class PlanStills(ts.TransportStills):
    def poll(self, t, bots, state):
        o = state["origin"]
        box, rs = state["box"][0] + o, state["robots"]
        pos = [r["pos"] + o for r in rs]
        ee = [r["ee"] + o for r in rs]
        side = [1.0 if p[0] < box[0] else -1.0 for p in pos]
        if not hasattr(self, "c0"):
            self.c0, self.moved = box.copy(), {}
        cur = [b["cur"] for b in bots]
        ids = [e["id"] if e else "" for e in cur]
        tau = [t - b["t0"] for b in bots]

        def once(tag):
            if tag in self.done:
                return False
            self.done.add(tag)
            return True

        def wide(arms=()):
            v = {k: w for k, w in self.hero_views(box).items() if k in ("hero_front_high", "hero_front", "hero_quarter_left")}
            v["global"] = (self.c0 + (0.0, -6.5, 6.5), self.c0 + (0.0, 1.2, 0.4), 18.0)
            for i in arms:
                v.update(self.arm_views(i, pos[i], ee[i], side[i]))
            return v

        # the displaced hover reference of the first attempt
        if MISS is not None and cur[MISS] is not None and cur[MISS]["arm"]["skill"] == "grasp":
            e, d = cur[MISS], cur[MISS]["drone"]
            if e.get("_tries", 0) == 0 and "goal" not in self.moved:
                out = pos[MISS] - box
                out[2] = 0.0
                out /= np.linalg.norm(out)
                self.moved = dict(goal=list(d["goal_pos"]), start=list(d["start_pos"]))
                shift = out * OUT_M + np.array([0.0, 0.0, UP_M])
                d["goal_pos"], d["start_pos"] = list(np.array(d["goal_pos"]) + shift), list(np.array(d["start_pos"]) + shift)
                print(f"[planfig] {t:6.2f}s {e['robot']} hover reference displaced by {np.round(shift, 3).tolist()} m for the first grasp attempt", flush=True)
            elif e.get("_tries", 0) >= 1 and "goal" in self.moved and "restored" not in self.moved:
                d["goal_pos"], d["start_pos"], self.moved["restored"] = self.moved["goal"], self.moved["start"], True
                print(f"[planfig] {t:6.2f}s {e['robot']} hover reference restored", flush=True)
            if e.get("_tries", 0) == 0 and GRASP_S - 0.15 < tau[MISS] < GRASP_S and once("fail"):
                r = rs[MISS]
                self.shoot("fail", t, wide(arms=[MISS]), info=dict(robot=e["robot"], held=bool(r["held"]), bar_off_mm=round(r["bar_off"] * 1000, 1), jaw=round(r["jaw"], 4)))

        if once("s0_initial"):
            self.shoot("s0_initial", t, wide())
        if all("graspbase" in i for i in ids) and once("s1_pregrasp"):
            self.shoot("s1_pregrasp", t, wide())
        if all(r["skill"] == "grasp" for r in rs) and once("s1b_graspbase"):
            self.shoot("s1b_graspbase", t, wide())
        if all(r["skill"] == "hold" and r["held"] for r in rs) and once("s2_grasped"):
            self.shoot("s2_grasped", t, wide(arms=range(len(rs))))
        if all("above" in i for i in ids) and min(x - 0.5 * e["drone"]["duration_s"] for x, e in zip(tau, cur)) > 0 and once("s3_carry"):
            self.shoot("s3_carry", t, wide())
        if all("release" in i for i in ids) and min(tau) > 0.05 and once("s4_placed"):
            self.shoot("s4_placed", t, wide())
        if all("retreat" in i for i in ids) and min(tau) > 0.6 and once("s4b_released"):
            self.shoot("s4b_released", t, wide())
            self.finished = True


ts.TransportStills = PlanStills
runpy.run_path(str(HERE / "run_transport_program.py"), run_name="__main__")
