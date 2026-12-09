"""Skill library, plan format, validation and geometry for AerialAssembly.

Two like robots, two gears on a table, a base plate with their shafts on a pillar. Each gear is picked up by the
upright post on its top, carried over its shaft and put onto it. The gears mesh, so the second one cannot simply
be let go: it comes to rest on the first gear's teeth and has to be turned until the teeth pass. The planner is
told which arm skill puts which gear on (``scene["objects"][i]["place_skill"]``) and that the work area holds one
robot at a time; allocation and order are its own.

As in ``plan.py`` a plan holds no numbers. ``site_goal`` turns a named site into a base pose from where things are
*now*; the executor calls it when a subtask starts (the gear hangs in the gripper wherever the grasp left it),
``compile_plan`` calls it on a nominal world to schedule the plan.

Scene (input)::

    {"task": "AerialAssembly", "instruction": str,
     "robots":  [{"name", "type", "preset", "arm_skills": [...], "position", "yaw_deg"}, ...],
     "objects": [{"name": "gear_medium", "movable": True, "position" (centre of its underside), "grasp_height_m",
                  "approach_yaw_deg", "shaft": "shaft_medium", "place_skill": "insert_gear", "meshes_with": "gear_small"},
                 ..., {"name": "shaft_medium", "shaft": True, "for_gear": "gear_medium", "position" (its top),
                       "approach_yaw_deg"}, ..., {"name": "gear_base", "work_centre": True, "position"}, ...]}
"""
import json
import math
from typing import Dict, List

import numpy as np

DRONE_SKILLS = {
    "goto": "Fly to a site. The policy tracks a reference point that MOVES along a smooth path (tracking mode).",
    "hover": "Hold the site reached by the previous subtask. The reference point is FIXED (station-keeping mode); "
             "use it whenever an arm manipulates, so the arm works from a steady base.",
}
ARM_SKILLS = {
    "stow": "Arm in its ready posture, gripper open and empty. For flight without a gear; every pick_gear starts from it.",
    "pick_gear": "Learned visuomotor policy: close the gripper on the upright post on top of a gear that stands on the "
                 "table and lift the gear a few centimetres. Needs the drone hovering at the gear's 'pick_base' site.",
    "carry": "Keep the arm as it is, gripper closed on the gear's post. For flying with the gear.",
    "insert_gear": "Learned visuomotor policy: bring the held gear over its shaft, lower it onto the shaft, let go and "
                   "lift the gripper clear. For a gear whose neighbours are NOT on the base yet: it only has to go "
                   "down the shaft. Needs the drone hovering at the shaft's 'place_base' site.",
    "mesh_gear": "Learned visuomotor policy: lower the held gear onto its shaft NEXT TO a gear that is already "
                 "seated, turn it to and fro until its teeth pass between the other gear's teeth and it goes down, "
                 "let go and lift the gripper clear. Needs the drone hovering at the shaft's 'place_base' site, and "
                 "the neighbouring gear seated beforehand.",
}
SITES = {
    "pick_standoff": "Above the gear's pick_base. Approach a gear on the table through this site (reference: the gear).",
    "pick_base": "Hover pose from which pick_gear reaches the gear's post (reference: the gear).",
    "place_standoff": "Above the shaft's place_base. Approach a shaft through this site (reference: the shaft).",
    "place_base": "Hover pose that holds the carried gear just above its shaft (reference: the shaft).",
    "retreat": "Up and back from where the robot is, clear of the gear it has just put down (reference: the shaft).",
    "staging": "Waiting pose for an empty-handed robot: on its own side, 2 m from the base plate, clear of the table, "
               "the pillar and the other robot's routes. May be flown to at any time (reference: the gear base).",
    "home": "The robot's own start pose (reference: the robot's own name).",
}
DONE_WHEN = {
    "arrived": "the drone is at the site and steady",
    "grasped": "pick_gear: the gripper holds the gear and has lifted it",
    "inserted": "insert_gear: the gear is down on its shaft and the gripper is open and clear of it",
    "meshed": "mesh_gear: the gear is down on its shaft, in mesh with its neighbour, and the gripper is open and clear",
}
SPEEDS = ("slow", "normal", "fast")
LEARNED = {"pick_gear": "grasped", "insert_gear": "inserted", "mesh_gear": "meshed"}  # arm skill -> its done_when
PLACE = ("insert_gear", "mesh_gear")
AWAY = ("home", "staging")  # sites outside the work area

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "Brief: how the task was decomposed and why."},
        "allocation": {
            "type": "array",
            "description": "Which robot takes which gear, and why.",
            "items": {
                "type": "object",
                "properties": {"robot": {"type": "string"}, "role": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["robot", "role", "reason"], "additionalProperties": False,
            },
        },
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "robot": {"type": "string"},
                    "description": {"type": "string"},
                    "drone_skill": {"type": "string", "enum": list(DRONE_SKILLS)},
                    "site": {"type": "string", "enum": list(SITES)},
                    "reference": {"type": "string", "description": "Object (or robot, for home) the site is relative to."},
                    "speed": {"type": "string", "enum": list(SPEEDS)},
                    "arm_skill": {"type": "string", "enum": list(ARM_SKILLS)},
                    "arm_object": {"type": "string", "description": "Gear the arm acts on or holds; empty string if none."},
                    "done_when": {"type": "string", "enum": list(DONE_WHEN)},
                    "after": {"type": "array", "items": {"type": "string"},
                              "description": "Ids of subtasks (any robot) that must be done before this starts."},
                },
                "required": ["id", "robot", "description", "drone_skill", "site", "reference", "speed", "arm_skill",
                             "arm_object", "done_when", "after"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["reasoning", "allocation", "subtasks"],
    "additionalProperties": False,
}


def system_prompt() -> str:
    def table(d):
        return "\n".join(f"- {k}: {v}" for k, v in d.items())

    return f"""You are the task planner of a team of aerial manipulators: multirotors that each carry a small \
robot arm with a gripper. You receive an instruction, a description of the scene (names and poses of the \
robots and objects, world frame, metres and degrees, z up) and usually an image of it. You plan for the whole team at once: \
which robot does what, in which order, with which skill, and what each robot does while the others are busy. You do not produce coordinates or trajectories: low-level \
policies execute each subtask, and a geometry module turns the named sites into poses.

The task is an assembly: gears stand on a table, each has its own shaft on a base plate (the gear's entry names \
it as `shaft`), and every gear has to end up on its shaft. Each gear's entry also names the arm skill that puts \
it on (`place_skill`) and the gear it meshes with (`meshes_with`). The order matters: a gear that is put on with \
mesh_gear needs its neighbour seated first.

Why the structure matters: each drone is flown by a learned controller that tracks a reference point, and each \
arm is driven by a learned visuomotor policy that only succeeds when its drone holds still at the right place. \
So a robot first flies to a site, then hovers there while its arm works, then moves on.

Drone skills (one per subtask):
{table(DRONE_SKILLS)}

Arm skills (one per subtask, running while the drone skill runs):
{table(ARM_SKILLS)}

Sites (where the drone skill is aimed; `reference` names what the site belongs to):
{table(SITES)}

A subtask ends on `done_when`:
{table(DONE_WHEN)}

Speed is one of {", ".join(SPEEDS)}: fast for free flight far from anything, normal when carrying a gear, \
slow for the last approach to a pick_base or place_base and for the retreat.

Rules the executor enforces:
- A subtask belongs to one robot. A robot's subtasks run in the order listed; `after` adds waits on other \
robots' subtasks. List subtasks so that everything named in `after` appears earlier.
- A robot may only use the arm skills in its own `arm_skills`, and carries one gear at a time.
- pick_gear, insert_gear and mesh_gear need the drone hovering (drone skill hover) at the site reached by an \
earlier goto: pick_base of the gear, place_base of that gear's shaft. Approach pick_base through pick_standoff \
and place_base through place_standoff. Their done_when is grasped / inserted / meshed; every other subtask ends \
on arrived.
- An empty-handed robot's arm skill is stow. A robot holding a gear uses carry, and its arm_object is the gear.
- A gear is put on with the skill its entry names as `place_skill`. For mesh_gear the neighbouring gear \
(`meshes_with`) must already be on its shaft: add the subtask that put it there to `after` of the flight to \
place_standoff.
- Right after putting a gear on, the robot flies (goto, slow, arm stow) to the retreat site of that shaft, \
then on to its next site.
- The table and the pillar are close together and the drones are a metre across, so the work area holds ONE \
robot at a time. A robot may fly to a pick_standoff only while the other robot is at its home, at staging, or \
at a retreat site (name the subtask that took it there in `after`, unless it has not moved yet). A robot may \
fly to a place_standoff only while the other robot is at its home or at staging (again in `after`).
- Plan the team's time, not one robot after the other. Subtasks of different robots run at the same time \
unless `after` orders them, so give `after` only the waits the task needs. A robot whose turn comes later \
flies to the staging site at the start and waits there, instead of leaving home only when the work area is free; \
a robot that has finished flies home, which frees the pillar for the other.
- At the end every gear is on its shaft, nothing is held, and every robot is back home with its arm stowed.
- In `reasoning`, give the team's timeline: for each phase, what every robot is doing.

Use the robot and object names exactly as given in the scene description.

Answer with one JSON object and nothing else. It must conform to this JSON Schema (every listed property is \
required; use "" or [] where a field does not apply):
{json.dumps(PLAN_SCHEMA)}"""


def validate_plan(plan: dict, scene: dict) -> List[str]:
    """Problems that make the plan unexecutable (empty list: executable), worded for the planner."""
    errs: List[str] = []
    robots = {r["name"]: r for r in scene["robots"]}
    obj = {o["name"]: o for o in scene["objects"]}
    gears = [o["name"] for o in scene["objects"] if o.get("movable")]
    shafts = [o["name"] for o in scene["objects"] if o.get("shaft") is True]
    centres = [o["name"] for o in scene["objects"] if o.get("work_centre")]
    subtasks = plan.get("subtasks", [])
    ids = [s["id"] for s in subtasks]
    if len(set(ids)) != len(ids):
        errs.append("subtask ids are not unique")
    seen: set = set()
    waited: Dict[str, set] = {}      # subtask id -> everything known to be done when it starts
    last: Dict[str, str] = {}        # robot -> its previous subtask
    at: Dict[str, tuple] = {}        # robot -> (site, reference) it last flew to
    visits: Dict[str, List[dict]] = {r: [] for r in robots}  # robot -> its stays in the work area: ids of the flights
    #                                  to pick_standoff, to place_standoff, to retreat and out (home / staging)
    held: Dict[str, str] = {}        # robot -> gear
    placed: Dict[str, str] = {}      # gear -> id of the subtask that put it on
    leaving: Dict[str, str] = {}     # robot that has just put a gear on -> the shaft
    for s in subtasks:
        tag, rb = f"subtask {s['id']}", s["robot"]
        if rb not in robots:
            errs.append(f"{tag}: unknown robot {rb!r} (robots: {list(robots)})")
            continue
        for a in s["after"]:
            if a not in seen:
                errs.append(f"{tag}: 'after' names {a!r}, which is not an earlier subtask (list subtasks in a valid order)")
        w = set()
        for a in [*s["after"], *([last[rb]] if rb in last else [])]:
            w |= {a} | waited.get(a, set())
        waited[s["id"]] = w
        site, ref, arm, o, drone = s["site"], s["reference"], s["arm_skill"], s["arm_object"], s["drone_skill"]
        mine = held.get(rb)
        # -- where the drone goes
        if site == "home":
            if ref != rb:
                errs.append(f"{tag}: site 'home' needs reference = the robot's own name")
        elif site == "staging":
            if ref not in centres:
                errs.append(f"{tag}: site 'staging' needs the gear base as reference ({centres}), got {ref!r}")
            if drone == "goto" and mine:
                errs.append(f"{tag}: staging is for an empty-handed robot")
        elif site in ("pick_standoff", "pick_base"):
            if ref not in gears:
                errs.append(f"{tag}: site {site!r} needs a gear as reference ({gears}), got {ref!r}")
            elif drone == "goto" and (ref in placed or ref in held.values()):
                errs.append(f"{tag}: {ref} is no longer on the table")
            if drone == "goto" and mine:
                errs.append(f"{tag}: {rb} still holds {mine}")
        elif site in ("place_standoff", "place_base", "retreat"):
            if ref not in shafts:
                errs.append(f"{tag}: site {site!r} needs a shaft as reference ({shafts}), got {ref!r}")
            elif site != "retreat" and drone == "goto":
                if not mine:
                    errs.append(f"{tag}: only a robot holding a gear goes to {site}")
                elif obj[mine].get("shaft") != ref:
                    errs.append(f"{tag}: {mine} belongs on {obj[mine].get('shaft')}, not {ref}")
        if drone == "hover" and at.get(rb) != (site, ref):
            errs.append(f"{tag}: hover must name the site the robot already reached ({at.get(rb)}), not ({site}, {ref})")
        if drone == "goto":
            if rb in leaving:
                if (site, ref) != ("retreat", leaving[rb]):
                    errs.append(f"{tag}: after putting its gear on, {rb} first flies to the retreat site of {leaving[rb]}")
                leaving.pop(rb)
            elif site == "retreat":
                errs.append(f"{tag}: retreat is the flight right after putting a gear on")
            if site == "pick_base" and at.get(rb) != ("pick_standoff", ref):
                errs.append(f"{tag}: approach pick_base through pick_standoff")
            if site == "place_base" and at.get(rb) != ("place_standoff", ref):
                errs.append(f"{tag}: approach place_base through place_standoff")
            if site == "place_standoff" and mine and ref in shafts and obj[mine].get("place_skill") == "mesh_gear":
                nb = obj[mine].get("meshes_with")
                if nb not in placed:
                    errs.append(f"{tag}: {mine} is put on with mesh_gear, which needs {nb} on its shaft first")
                elif placed[nb] not in w:
                    errs.append(f"{tag}: {nb} must be seated before {mine} goes to its shaft; add {placed[nb]!r} to 'after'")
        # -- what the arm does
        if arm not in robots[rb].get("arm_skills", list(ARM_SKILLS)):
            errs.append(f"{tag}: {rb} has no arm skill {arm!r} (it has {robots[rb].get('arm_skills')})")
        if arm in LEARNED:
            if s["done_when"] != LEARNED[arm]:
                errs.append(f"{tag}: a {arm} subtask ends on done_when = {LEARNED[arm]}")
            if drone != "hover":
                errs.append(f"{tag}: {arm} needs the drone hovering")
        elif s["done_when"] != "arrived":
            errs.append(f"{tag}: done_when {s['done_when']!r} needs the matching arm skill")
        if arm == "stow" and mine:
            errs.append(f"{tag}: stow while holding {mine}; use carry")
        if arm == "carry":
            if not mine:
                errs.append(f"{tag}: carry, but {rb} holds nothing")
            elif o != mine:
                errs.append(f"{tag}: arm_object must be {mine!r}, the gear {rb} holds")
        if arm == "pick_gear":
            if o not in gears:
                errs.append(f"{tag}: pick_gear needs arm_object = a gear ({gears})")
            else:
                if (site, ref) != ("pick_base", o):
                    errs.append(f"{tag}: pick_gear needs the drone hovering at pick_base of {o}")
                if o in placed or o in held.values():
                    errs.append(f"{tag}: {o} is not on the table any more")
                if mine:
                    errs.append(f"{tag}: {rb} already holds {mine}")
                held[rb] = o
        if arm in PLACE:
            if not mine:
                errs.append(f"{tag}: {arm}, but {rb} holds nothing")
            else:
                if o != mine:
                    errs.append(f"{tag}: arm_object must be {mine!r}, the gear {rb} holds")
                if (site, ref) != ("place_base", obj[mine].get("shaft")):
                    errs.append(f"{tag}: {arm} needs the drone hovering at place_base of {obj[mine].get('shaft')}")
                if obj[mine].get("place_skill") != arm:
                    errs.append(f"{tag}: {mine} is put on with {obj[mine].get('place_skill')}, not {arm}")
                placed[mine] = s["id"]
                leaving[rb] = obj[mine].get("shaft")
                held.pop(rb)
        if drone == "goto":
            at[rb] = (site, ref)
            v = visits[rb]
            if site in ("pick_standoff", "place_standoff") and (not v or "out" in v[-1]):
                v.append({})
            if v and "out" not in v[-1]:
                key = {"pick_standoff": "pick", "place_standoff": "place", "retreat": "retreat"}.get(site, "out" if site in AWAY else "")
                if key:
                    v[-1].setdefault(key, s["id"])
        seen.add(s["id"])
        last[rb] = s["id"]
    # the work area holds one robot at a time: of two stays, one is over before the other begins
    names, order = list(robots), {i: k for k, i in enumerate(ids)}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for va in visits[a]:
                for vb in visits[b]:
                    if "pick" not in va or "pick" not in vb:
                        continue
                    # at the table: whoever comes second waits until the first has put its gear on and retreated
                    a_first = "retreat" in va and va["retreat"] in waited[vb["pick"]]
                    b_first = "retreat" in vb and vb["retreat"] in waited[va["pick"]]
                    if not (a_first or b_first):
                        (x, vx), (y, vy) = sorted(((a, va), (b, vb)), key=lambda r: order[r[1]["pick"]])
                        errs.append(f"subtask {vy['pick']}: {x} may still be in the work area; {y} flies to the table only once {x} has put its gear on "
                                    + (f"and retreated: add {vx['retreat']!r} to 'after'" if "retreat" in vx else "and retreated (plan that flight first)"))
                        continue
                    # at the pillar: the second goes there only once the first has left for its home or staging
                    (x, vx), (y, vy) = ((a, va), (b, vb)) if a_first else ((b, vb), (a, va))
                    if "place" in vy and not ("out" in vx and vx["out"] in waited[vy["place"]]):
                        errs.append(f"subtask {vy['place']}: {x} may still be at the pillar; {y} flies there only once {x} has left for its home or staging"
                                    + (f": add {vx['out']!r} to 'after'" if "out" in vx else " (plan that flight first)"))
    for rb, g in held.items():
        errs.append(f"the plan ends with {g} still held by {rb}")
    for g in gears:
        if g not in placed:
            errs.append(f"the plan never puts {g} on its shaft")
    for rb in robots:
        if rb in at and at[rb][0] != "home":
            errs.append(f"the plan ends with {rb} at {at[rb][0]}, not back home")
    return errs


def reference_plan(first="am_0", second="am_1", scene: dict = None) -> dict:
    """One gear each, the insert_gear gear first; the other robot waits at staging. The planner's format."""
    gears = {o["name"]: o for o in scene["objects"] if o.get("movable")} if scene else {
        "gear_medium": dict(shaft="shaft_medium", place_skill="insert_gear"), "gear_small": dict(shaft="shaft_small", place_skill="mesh_gear")}
    base = next((o["name"] for o in scene["objects"] if o.get("work_centre")), "gear_base") if scene else "gear_base"
    g1 = next(n for n, g in gears.items() if g["place_skill"] == "insert_gear")
    g2 = next(n for n, g in gears.items() if g["place_skill"] == "mesh_gear")

    def st(i, rb, desc, drone, site, ref, speed, arm, o, done="arrived", after=()):
        return dict(id=i, robot=rb, description=desc, drone_skill=drone, site=site, reference=ref, speed=speed,
                    arm_skill=arm, arm_object=o, done_when=done, after=list(after))

    def fetch(k, rb, g, after):
        sh, place = gears[g]["shaft"], gears[g]["place_skill"]
        return [
            st(f"{k}_above", rb, f"fly above {g}", "goto", "pick_standoff", g, "fast", "stow", "", after=after[0]),
            st(f"{k}_descend", rb, "descend to the pick pose", "goto", "pick_base", g, "slow", "stow", ""),
            st(f"{k}_pick", rb, f"pick {g} up by its post", "hover", "pick_base", g, "slow", "pick_gear", g, "grasped"),
            st(f"{k}_to_shaft", rb, f"carry {g} above {sh}", "goto", "place_standoff", sh, "normal", "carry", g, after=after[1]),
            st(f"{k}_lower", rb, "descend to the placing pose", "goto", "place_base", sh, "slow", "carry", g),
            st(f"{k}_place", rb, f"put {g} onto {sh}", "hover", "place_base", sh, "slow", place, g, LEARNED[place]),
            st(f"{k}_retreat", rb, "back away upwards", "goto", "retreat", sh, "slow", "stow", ""),
            st(f"{k}_home", rb, "return to the start zone", "goto", "home", rb, "fast", "stow", ""),
        ]

    return dict(
        reasoning="One gear each. The gear that only has to go down its shaft goes first; the gear that has to mesh "
                  "with it follows. The work area holds one robot at a time, so the second robot waits at staging, "
                  "picks its gear once the first has retreated, and goes to the pillar once the first is home.",
        allocation=[dict(robot=first, role=f"fetch and insert {g1}", reason="it goes on first"),
                    dict(robot=second, role=f"fetch {g2} and mesh it with {g1}", reason="it needs the other gear seated")],
        subtasks=[*fetch("a", first, g1, ([], [])),
                  st("b_stage", second, "meanwhile: fly to the waiting pose", "goto", "staging", base, "fast", "stow", ""),
                  *fetch("b", second, g2, (["a_retreat"], ["a_home", "a_place"]))])


# -- geometry ---------------------------------------------------------------------------------------------
#: amov950_airbot_bottom, as scripts/collect_assembly_arm_demo.py prints it: the gripper centre in the base's yaw
#: frame with the arm in its default posture, and the direction from a grasp back to its pregrasp point (against
#: the fingers). Only the nominal schedule uses GRIPPER; the executor measures.
GRIPPER = {"amov950_airbot_bottom": dict(stow=(0.284, 0.0, -0.509), back=(-0.86, 0.0, 0.51))}
#: The arm skills' start conditions, as their demonstrations were collected (scripts/assembly_skill_robots.py):
PICK_BACK_M = 0.08        # pick_gear: the gripper centre this far behind the post's grasp point, along the fingers
LIFT_M = 0.05             # ... and the gear is lifted this far
PLACE_ABOVE_M = 0.045     # insert/mesh: the gear's underside this far above the shaft's top (demonstrated: 30..60 mm)
STANDOFF_UP_M = 0.30      # pick_standoff / place_standoff: above the base site
RETREAT_BACK_M, RETREAT_UP_M = 0.45, 0.30
STAGING_M, STAGING_Z_M = 2.0, 1.2  # staging: this far from the gear base towards the robot's home, at this height
PEAK_SPEED = {"slow": 0.3, "normal": 0.6, "fast": 1.0}  # m/s
MIN_MOVE_S, SETTLE_S, POSTURE_S = 1.0, 1.0, 2.0
SKILL_S = {"pick_gear": 6.0, "insert_gear": 8.8, "mesh_gear": 21.3}  # one demonstration of each learned skill


def rz(yaw: float, v) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def move_seconds(p0, p1, y0, y1, speed: str) -> float:
    path = max(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))), abs(y1 - y0) * 0.5)
    return max(MIN_MOVE_S, path * 1.875 / PEAK_SPEED[speed])


def site_goal(site: str, w: dict):
    """Base pose (position (3,), yaw) of `site` for one robot, from where things are now. `w`:

    base_pos, base_yaw   the robot's base
    grip                 its gripper centre in its base yaw frame (rz(-base_yaw, world offset)), as the arm is now
    back                 from a grasp to its pregrasp point, same frame, unit (GRIPPER[preset]["back"])
    grasp_point, pick_yaw   pick sites: the grasp point on the gear's post (world) and the heading to pick from
    hang                 place sites: centre of the held gear's underside from the gripper centre, base yaw frame
    shaft_top, place_yaw place sites: the top of the shaft, on its axis (world), and the heading to place from
    centre               staging: the gear base
    home_pos, home_yaw   the robot's start pose
    """
    p, y = np.asarray(w["base_pos"], float), float(w["base_yaw"])
    if site == "home":
        return np.asarray(w["home_pos"], float), float(w["home_yaw"])
    if site == "retreat":
        return p + rz(y, (-RETREAT_BACK_M, 0.0, 0.0)) + (0.0, 0.0, RETREAT_UP_M), y
    if site == "staging":
        c, h = np.asarray(w["centre"], float), np.asarray(w["home_pos"], float)
        d = (h[:2] - c[:2]) / max(float(np.linalg.norm(h[:2] - c[:2])), 1e-6)  # towards the robot's own side
        return np.array([*(c[:2] + STAGING_M * d), STAGING_Z_M]), float(w["home_yaw"])
    up = np.array([0.0, 0.0, STANDOFF_UP_M if site.endswith("standoff") else 0.0])
    if site in ("pick_base", "pick_standoff"):
        yaw = float(w["pick_yaw"])
        return np.asarray(w["grasp_point"], float) + PICK_BACK_M * rz(yaw, w["back"]) - rz(yaw, w["grip"]) + up, yaw
    if site in ("place_base", "place_standoff"):
        yaw = float(w["place_yaw"])
        under = np.asarray(w["shaft_top"], float) + (0.0, 0.0, PLACE_ABOVE_M)
        return under - rz(yaw, np.asarray(w["grip"], float) + np.asarray(w["hang"], float)) + up, yaw
    raise ValueError(f"unknown site {site!r}")


def compile_plan(plan: dict, scene: dict) -> dict:
    """Execution program: per subtask its dependencies, what the drone and the arm do, and a NOMINAL goal pose and
    schedule (every skill taking its nominal time, the gear sitting in the gripper where the demonstrations put
    it). The executor resolves each goal again from the measured state when the subtask starts."""
    robots = {r["name"]: r for r in scene["robots"]}
    obj = {o["name"]: o for o in scene["objects"]}
    centre = next(o for o in scene["objects"] if o.get("work_centre"))
    pose = {n: (np.array(r["position"], float), math.radians(r["yaw_deg"])) for n, r in robots.items()}
    home = dict(pose)
    held: Dict[str, str] = {}
    last: Dict[str, str] = {}
    prog: Dict[str, dict] = {}
    for s in plan["subtasks"]:
        rb = s["robot"]
        p0, y0 = pose[rb]
        arm, ref = s["arm_skill"], obj.get(s["reference"], {})
        g = GRIPPER[robots[rb]["preset"]]
        grip = np.array(g["stow"]) + ((0.0, 0.0, LIFT_M) if rb in held else (0.0, 0.0, 0.0))
        extra = POSTURE_S if arm == "stow" and last.get(rb) and prog[last[rb]]["arm"]["skill"] in PLACE else 0.0
        if s["drone_skill"] == "hover":
            p1, y1 = p0, y0
            dur = SKILL_S.get(arm, SETTLE_S)
        else:
            gear = obj.get(held.get(rb, ""), {})
            w = dict(base_pos=p0, base_yaw=y0, grip=grip, back=g["back"], centre=centre["position"], home_pos=home[rb][0], home_yaw=home[rb][1],
                     hang=(0.0, 0.0, -gear.get("grasp_height_m", 0.0)))
            if s["site"].startswith("pick"):
                w.update(grasp_point=np.array(ref["position"], float) + (0.0, 0.0, ref["grasp_height_m"]), pick_yaw=math.radians(ref["approach_yaw_deg"]))
            if s["site"].startswith("place"):
                w.update(shaft_top=ref["position"], place_yaw=math.radians(ref["approach_yaw_deg"]))
            p1, y1 = site_goal(s["site"], w)
            y1 = y0 + wrap(y1 - y0)
            dur = move_seconds(p0, p1, y0, y1, s["speed"])
        if arm == "pick_gear":
            held[rb] = s["arm_object"]
        elif arm in PLACE:
            held.pop(rb, None)
        deps = sorted(set(s["after"]) | ({last[rb]} if rb in last else set()))
        prog[s["id"]] = dict(
            id=s["id"], robot=rb, description=s["description"], deps=deps,
            drone=dict(skill=s["drone_skill"], mode="station_keeping" if s["drone_skill"] == "hover" else "tracking",
                       site=s["site"], reference=s["reference"], speed=s["speed"], posture_s=extra,
                       start_pos=p0.tolist(), start_yaw=y0, goal_pos=np.asarray(p1).tolist(), goal_yaw=y1, duration_s=dur),
            arm=dict(skill=arm, object=s["arm_object"]), done_when=s["done_when"])
        pose[rb], last[rb] = (np.asarray(p1, float), y1), s["id"]
    for sid in [s["id"] for s in plan["subtasks"]]:
        e = prog[sid]
        e["t_start"] = max([prog[d]["t_end"] for d in e["deps"]], default=0.0)
        e["t_end"] = e["t_start"] + e["drone"]["posture_s"] + e["drone"]["duration_s"]
    return dict(task="AerialAssembly", robots=sorted(robots), subtasks=[prog[s["id"]] for s in plan["subtasks"]],
                duration_s=max((e["t_end"] for e in prog.values()), default=0.0),
                home={r: dict(pos=home[r][0].tolist(), yaw=home[r][1]) for r in robots})
