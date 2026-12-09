"""Skill library, plan format, validation and geometry for AerialCabinetGrasp.

A two-door cabinet with a button on a shelf behind the doors. Two hexacopters with a long arm on top each pull one
door open by its handle; a small quadrotor with a short arm hanging under it flies in between the open doors, takes
the button and carries it out. The planner is told which robot has which arm skills and how much room there is in
front of the cabinet; who opens which door, and the order, are its own.

As in ``plan.py`` a plan holds no numbers. ``site_goal`` turns a named site into a base pose from where things are
*now*; the executor calls it when a subtask starts, ``compile_plan`` calls it on a nominal world to schedule the plan.

Scene (input)::

    {"task": "AerialCabinetGrasp", "instruction": str,
     "robots":  [{"name", "type", "preset", "arm_skills": [...], "position", "yaw_deg"}, ...],
     "objects": [{"name": "door_left", "door": 0, "handle_position", "handle_out_yaw_deg" (the way the handle faces),
                  "open_handle_position", "open_handle_out_yaw_deg", "state": "closed"}, ...,
                 {"name": "button", "movable": True, "position" (centre of its cap), "behind": ["door_left", "door_right"]},
                 {"name": "cabinet", "fixture": True, "position" (middle of its front, at the button's shelf),
                  "front_yaw_deg" (the way its front faces)}]}
"""
import json
import math
from typing import Dict, List

import numpy as np

DRONE_SKILLS = {
    "goto": "Fly to a site. The policy tracks a reference point that MOVES along a smooth path (tracking mode). To the "
            "site 'door_open' the path is the arc the door's handle can follow about its hinge.",
    "hover": "Hold the site reached by the previous subtask. The reference point is FIXED (station-keeping mode); "
             "use it whenever an arm grasps or lets go, so the arm works from a steady base.",
}
ARM_SKILLS = {
    "ready": "Arm in its working posture, gripper open and empty. For flight without anything held; every grasp starts from it.",
    "grasp_handle": "Learned visuomotor policy: reach forward, put the open fingers around a door's handle bar and close "
                    "them on it. Needs the drone hovering at the door's 'handle_base' site.",
    "pick_button": "Learned visuomotor policy: centre the open gripper over the button and close its fingers on the "
                   "button's cap. Needs the drone hovering at the button's 'button_base' site.",
    "hold": "Keep the arm as it is, gripper closed on what it holds: a door's handle while the drone swings the door "
            "open, the button while the drone carries it.",
    "release": "Open the gripper and let go of a door's handle. Needs the drone hovering where it is.",
}
SITES = {
    "handle_standoff": "In front of a door's handle, the gripper 35 cm short of it. Approach a handle through this site (reference: the door).",
    "handle_base": "Hover pose from which grasp_handle reaches the handle (reference: the door).",
    "door_open": "Where the robot ends up when it has swung the door it holds fully open: beside the cabinet, on the "
                 "door's own side (reference: the door).",
    "handle_retreat": "Straight back from where the robot is, clear of the handle it has just let go (reference: the door).",
    "cabinet_front": "In front of the cabinet, on its centreline, at the height of the button's compartment (reference: the cabinet).",
    "button_above": "Inside the cabinet, the open gripper 10 cm above the button (reference: the button).",
    "button_base": "Hover pose that holds the open gripper around the button's cap (reference: the button).",
    "home": "The robot's own start pose (reference: the robot's own name).",
}
DONE_WHEN = {
    "arrived": "the drone is at the site and steady",
    "grasped": "grasp_handle / pick_button: the fingers have closed on the handle / the button",
    "released": "release: the gripper is open",
}
SPEEDS = ("slow", "normal", "fast")
LEARNED = {"grasp_handle": "grasped", "pick_button": "grasped"}
HEXA_SITES = ("handle_standoff", "handle_base", "door_open", "handle_retreat")
BUTTON_SITES = ("button_above", "button_base")

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "Brief: how the task was decomposed and why."},
        "allocation": {
            "type": "array",
            "description": "Which robot does what, and why.",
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
                    "arm_object": {"type": "string", "description": "Door or button the arm acts on or holds; empty string if none."},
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
which robot does what, in which order, with which skill, and what each robot does while the others are busy. You do not \
produce coordinates or trajectories: low-level policies execute each subtask, and a geometry module turns the named sites into poses.

The task: something has to be taken out of a cabinet whose doors are shut. Each door has a handle; a door is opened \
by a robot that grasps the handle and then flies along the arc the handle follows about the door's hinge, holding \
on. An object's entry names the doors it is `behind`. The robots differ: read each robot's `type` and `arm_skills`. \
Only a robot with grasp_handle can open a door, only a robot with pick_button can take the button, and only a \
small robot fits between the open doors.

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

Speed is one of {", ".join(SPEEDS)}: fast for free flight far from anything, normal when carrying the button in \
the open, slow for the last approach to a handle_base, for swinging a door, for the retreat and for every flight \
inside the cabinet.

Rules the executor enforces:
- A subtask belongs to one robot. A robot's subtasks run in the order listed; `after` adds waits on other \
robots' subtasks. List subtasks so that everything named in `after` appears earlier.
- A robot may only use the arm skills in its own `arm_skills`.
- Opening a door is this sequence for one robot: goto handle_standoff (arm ready), goto handle_base (slow, arm \
ready), hover at handle_base with grasp_handle (done_when grasped), goto door_open (slow, arm hold, arm_object the \
door), hover at door_open with release (done_when released), goto handle_retreat (slow, arm ready). After that the \
door stays open by itself and the robot is free.
- grasp_handle, pick_button and release need the drone hovering (drone skill hover) at the site reached by the goto before.
- The two handles are a hand's width apart when the doors are shut, and a door-opening robot is more than a metre \
across: only ONE robot can be in front of the closed doors at a time. A robot may fly to the handle_standoff of a \
door only when no other robot is at a handle_standoff or handle_base: the other door's robot must have reached its \
door_open site (name that subtask in `after`) or not have left home yet.
- Taking the button: goto cabinet_front, goto button_above (slow), goto button_base (slow), hover at button_base \
with pick_button (done_when grasped, arm_object the button), goto button_above (slow, arm hold), goto \
cabinet_front (slow, arm hold), then goto home (arm hold): the button is delivered by carrying it to the robot's home.
- The robot that takes the button may fly to cabinet_front at any time, but into the cabinet (button_above) only \
when EVERY door the button is behind has been opened and its robot has flown to handle_retreat (name those \
subtasks in `after`).
- An empty-handed robot's arm skill is ready. A robot holding something uses hold, and its arm_object is what it holds.
- Plan the team's time, not one robot after the other. Subtasks of different robots run at the same time unless \
`after` orders them, so give `after` only the waits the task needs: a robot whose turn comes later moves up to \
where its turn starts instead of waiting at home.
- At the end the doors are open, the button is held by the robot that took it, and every robot is back home \
(the door-opening robots with their arms ready).
- In `reasoning`, give the team's timeline: for each phase, what every robot is doing.

Use the robot and object names exactly as given in the scene description.

Answer with one JSON object and nothing else. It must conform to this JSON Schema (every listed property is \
required; use "" or [] where a field does not apply):
{json.dumps(PLAN_SCHEMA)}"""


def validate_plan(plan: dict, scene: dict) -> List[str]:
    """Problems that make the plan unexecutable (empty list: executable), worded for the planner."""
    errs: List[str] = []
    robots = {r["name"]: r for r in scene["robots"]}
    doors = [o["name"] for o in scene["objects"] if "door" in o]
    buttons = {o["name"]: o for o in scene["objects"] if o.get("movable")}
    fixtures = [o["name"] for o in scene["objects"] if o.get("fixture")]
    subtasks = plan.get("subtasks", [])
    ids = [s["id"] for s in subtasks]
    if len(set(ids)) != len(ids):
        errs.append("subtask ids are not unique")
    seen: set = set()
    waited: Dict[str, set] = {}
    last: Dict[str, str] = {}
    at: Dict[str, tuple] = {}
    held: Dict[str, str] = {}
    opened: Dict[str, str] = {}      # door -> id of the subtask that swung it open
    cleared: Dict[str, str] = {}     # door -> id of the retreat after it
    front: Dict[str, dict] = {}      # robot -> its stay in front of the closed doors: {"in": id, "out": id}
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
        mine, prev = held.get(rb), at.get(rb)
        skills = robots[rb].get("arm_skills", list(ARM_SKILLS))
        if arm not in skills:
            errs.append(f"{tag}: {rb} has no arm skill {arm!r} (it has {skills})")
        # -- where the drone goes
        if site == "home" and ref != rb:
            errs.append(f"{tag}: site 'home' needs reference = the robot's own name")
        if site in HEXA_SITES:
            if ref not in doors:
                errs.append(f"{tag}: site {site!r} needs a door as reference ({doors}), got {ref!r}")
            if "grasp_handle" not in skills:
                errs.append(f"{tag}: {rb} cannot open doors (no grasp_handle); it has no business at {site}")
        if site in BUTTON_SITES:
            if ref not in buttons:
                errs.append(f"{tag}: site {site!r} needs the button as reference ({list(buttons)}), got {ref!r}")
            if "pick_button" not in skills:
                errs.append(f"{tag}: {rb} does not fit into the cabinet (only a robot with pick_button does)")
        if site == "cabinet_front" and ref not in fixtures:
            errs.append(f"{tag}: site 'cabinet_front' needs the cabinet as reference ({fixtures}), got {ref!r}")
        if drone == "hover" and prev != (site, ref):
            errs.append(f"{tag}: hover must name the site the robot already reached ({prev}), not ({site}, {ref})")
        if drone == "goto":
            if site == "handle_standoff":
                if ref in opened:
                    errs.append(f"{tag}: {ref} is already open")
                for other, v in front.items():
                    if other != rb and not ("out" in v and v["out"] in w):
                        errs.append(f"{tag}: {other} may still be in front of the closed doors; {rb} flies to a handle_standoff only once "
                                    + (f"{other} has reached its door_open site: add {v['out']!r} to 'after'" if "out" in v else f"{other} has swung its door open (plan that first)"))
                front[rb] = {"in": s["id"]}
            if site == "handle_base" and prev != ("handle_standoff", ref):
                errs.append(f"{tag}: approach handle_base through handle_standoff of the same door")
            if site == "door_open":
                if mine != ref:
                    errs.append(f"{tag}: only a robot holding the handle of {ref} can swing it open (grasp_handle first)")
                if arm != "hold":
                    errs.append(f"{tag}: the arm skill while swinging a door is hold")
                opened[ref] = s["id"]
                front.setdefault(rb, {})["out"] = s["id"]
            elif mine in doors:
                errs.append(f"{tag}: {rb} holds the handle of {mine}; the only flight it can make is goto door_open")
            if site == "handle_retreat":
                if prev != ("door_open", ref):
                    errs.append(f"{tag}: handle_retreat is the flight right after letting go of a door at its door_open site")
                else:
                    cleared[ref] = s["id"]
            if site == "button_above" and prev not in (("cabinet_front", fixtures[0] if fixtures else ""), ("button_base", ref)):
                errs.append(f"{tag}: fly into the cabinet from cabinet_front")
            if site == "button_above" and ref in buttons and prev and prev[0] == "cabinet_front":
                for d in buttons[ref].get("behind", []):
                    if d not in cleared:
                        errs.append(f"{tag}: {d} is not open and clear yet; the button is behind it")
                    elif cleared[d] not in w:
                        errs.append(f"{tag}: {rb} may fly into the cabinet only once {d} is open and its robot has retreated; add {cleared[d]!r} to 'after'")
            if site == "button_base" and prev != ("button_above", ref):
                errs.append(f"{tag}: approach button_base through button_above")
            if site == "cabinet_front" and prev and prev[0] == "button_base":
                errs.append(f"{tag}: leave the cabinet through button_above")
            if site == "home" and prev and prev[0] in BUTTON_SITES:
                errs.append(f"{tag}: leave the cabinet through button_above and cabinet_front")
            if site == "home" and prev and prev[0] in ("handle_standoff", "handle_base", "door_open"):
                errs.append(f"{tag}: finish opening the door (and retreat) before flying home")
        # -- what the arm does
        if arm in LEARNED or arm == "release":
            want = LEARNED.get(arm, "released")
            if s["done_when"] != want:
                errs.append(f"{tag}: a {arm} subtask ends on done_when = {want}")
            if drone != "hover":
                errs.append(f"{tag}: {arm} needs the drone hovering")
        elif s["done_when"] != "arrived":
            errs.append(f"{tag}: done_when {s['done_when']!r} needs the matching arm skill")
        if arm == "ready" and mine:
            errs.append(f"{tag}: ready while holding {mine}; use hold")
        if arm == "hold":
            if not mine:
                errs.append(f"{tag}: hold, but {rb} holds nothing")
            elif o != mine:
                errs.append(f"{tag}: arm_object must be {mine!r}, what {rb} holds")
        if arm == "grasp_handle":
            if o not in doors:
                errs.append(f"{tag}: grasp_handle needs arm_object = a door ({doors})")
            elif (site, ref) != ("handle_base", o):
                errs.append(f"{tag}: grasp_handle needs the drone hovering at handle_base of {o}")
            if mine:
                errs.append(f"{tag}: {rb} already holds {mine}")
            held[rb] = o
        if arm == "pick_button":
            if o not in buttons:
                errs.append(f"{tag}: pick_button needs arm_object = the button ({list(buttons)})")
            elif (site, ref) != ("button_base", o):
                errs.append(f"{tag}: pick_button needs the drone hovering at button_base of {o}")
            if mine:
                errs.append(f"{tag}: {rb} already holds {mine}")
            held[rb] = o
        if arm == "release":
            if mine not in doors:
                errs.append(f"{tag}: release lets go of a door's handle, but {rb} holds {mine or 'nothing'}")
            elif prev != ("door_open", mine):
                errs.append(f"{tag}: let go of {mine} only at its door_open site")
            held.pop(rb, None)
        if drone == "goto":
            at[rb] = (site, ref)
        seen.add(s["id"])
        last[rb] = s["id"]
    for d in doors:
        if d not in opened:
            errs.append(f"the plan never opens {d}")
    for name in buttons:
        if name not in held.values():
            errs.append(f"the plan never takes {name}")
    for rb, g in held.items():
        if g in doors:
            errs.append(f"the plan ends with {rb} still holding the handle of {g}")
    for rb in robots:
        if rb in at and at[rb][0] != "home":
            errs.append(f"the plan ends with {rb} at {at[rb][0]}, not back home")
    return errs


def reference_plan(scene: dict) -> dict:
    """Door by door, the retriever waiting in front of the cabinet. The planner's format."""
    hexas = [r["name"] for r in scene["robots"] if "grasp_handle" in r["arm_skills"]]
    small = next(r["name"] for r in scene["robots"] if "pick_button" in r["arm_skills"])
    doors = sorted((o for o in scene["objects"] if "door" in o), key=lambda o: o["door"])
    button = next(o["name"] for o in scene["objects"] if o.get("movable"))
    cab = next(o["name"] for o in scene["objects"] if o.get("fixture"))
    robots = {r["name"]: r for r in scene["robots"]}
    # each door to the hexacopter that starts nearest to where the door ends up
    left = list(hexas)
    pairs = []
    for d in doors:
        rb = min(left, key=lambda n: np.linalg.norm(np.array(robots[n]["position"][:2]) - np.array(d["open_handle_position"][:2])))
        left.remove(rb)
        pairs.append((rb, d["name"]))

    def st(i, rb, desc, drone, site, ref, speed, arm, o, done="arrived", after=()):
        return dict(id=i, robot=rb, description=desc, drone_skill=drone, site=site, reference=ref, speed=speed,
                    arm_skill=arm, arm_object=o, done_when=done, after=list(after))

    def open_door(k, rb, d, after):
        return [
            st(f"{k}_approach", rb, f"fly in front of the handle of {d}", "goto", "handle_standoff", d, "fast", "ready", "", after=after),
            st(f"{k}_close_in", rb, "move up to the handle", "goto", "handle_base", d, "slow", "ready", ""),
            st(f"{k}_grasp", rb, f"grasp the handle of {d}", "hover", "handle_base", d, "slow", "grasp_handle", d, "grasped"),
            st(f"{k}_swing", rb, f"swing {d} open", "goto", "door_open", d, "slow", "hold", d),
            st(f"{k}_release", rb, "let go of the handle", "hover", "door_open", d, "slow", "release", d, "released"),
            st(f"{k}_retreat", rb, "back away from the door", "goto", "handle_retreat", d, "slow", "ready", ""),
            st(f"{k}_home", rb, "return to the start zone", "goto", "home", rb, "fast", "ready", ""),
        ]

    tasks, prev = [], []
    for k, (rb, d) in zip("ab", pairs):
        tasks += open_door(k, rb, d, prev)
        prev = [f"{k}_swing"]
    tasks += [
        st("c_stage", small, "meanwhile: fly in front of the cabinet", "goto", "cabinet_front", cab, "fast", "ready", ""),
        st("c_enter", small, "fly in over the button", "goto", "button_above", button, "slow", "ready", "",
           after=[f"{k}_retreat" for k, _ in zip("ab", pairs)]),
        st("c_descend", small, "lower the gripper around the button", "goto", "button_base", button, "slow", "ready", ""),
        st("c_pick", small, "take the button", "hover", "button_base", button, "slow", "pick_button", button, "grasped"),
        st("c_lift", small, "lift the button off the shelf", "goto", "button_above", button, "slow", "hold", button),
        st("c_exit", small, "fly out of the cabinet", "goto", "cabinet_front", cab, "slow", "hold", button),
        st("c_home", small, "carry the button home", "goto", "home", small, "normal", "hold", button),
    ]
    return dict(
        reasoning="The two hexacopters open one door each, one after the other because only one fits in front of the "
                  "closed doors; the second moves in as soon as the first has swung its door aside. The small quadrotor "
                  "waits in front of the cabinet and flies in once both doors are open and both hexacopters have backed off.",
        allocation=[*(dict(robot=rb, role=f"open {d}", reason="has grasp_handle and starts on that door's side") for rb, d in pairs),
                    dict(robot=small, role=f"take {button} out", reason="the only robot that fits into the cabinet and has pick_button")],
        subtasks=tasks)


# -- geometry ---------------------------------------------------------------------------------------------
#: The gripper centre in the base's yaw frame with the arm in its ready posture (nominal; the executor measures).
GRIPPER = {"fahexa750_gripper": dict(ready=(0.75, 0.0, 0.25)), "hummingbird340_2dof_gripper": dict(ready=(0.0, 0.0, -0.401))}
REACH_M = 0.10            # grasp_handle: the gripper centre starts this far short of the handle, the arm reaches the rest
STANDOFF_BACK_M = 0.25    # handle_standoff: this much further back
RETREAT_BACK_M = 0.35
DOOR_OPEN_FRACTION = 0.95  # of the door's travel (about 88 deg): short of the hinge's stop
BUTTON_ABOVE_M = 0.10
FRONT_M = 2.4             # cabinet_front: this far out from the cabinet's front, behind where a door-opening robot works
PEAK_SPEED = {"slow": 0.3, "normal": 0.6, "fast": 1.0}  # m/s
DOOR_PEAK_SPEED = 0.12    # of the base, while it swings a door
MIN_MOVE_S, SETTLE_S, POSTURE_S = 1.0, 1.0, 2.0
SKILL_S = {"grasp_handle": 5.5, "pick_button": 3.5, "release": 1.5}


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
    grip                 its gripper centre in its base yaw frame, as the arm is now
    handle, handle_out   handle sites: the handle's centre (world) and the yaw of the way it faces
    open_handle, open_handle_out   door_open: the same with the door open (the end of the arc)
    cap                  button sites: the centre of the button's cap (world)
    front, front_yaw     cabinet_front, button sites: middle of the cabinet's front and the yaw of the way it faces
    home_pos, home_yaw   the robot's start pose
    """
    p, y = np.asarray(w["base_pos"], float), float(w["base_yaw"])
    if site == "home":
        return np.asarray(w["home_pos"], float), float(w["home_yaw"])
    if site == "handle_retreat":
        return p + rz(y, (-RETREAT_BACK_M, 0.0, 0.0)), y
    if site in ("handle_standoff", "handle_base", "door_open"):
        h, out = (w["open_handle"], w["open_handle_out"]) if site == "door_open" else (w["handle"], w["handle_out"])
        yaw = wrap(float(out) + math.pi)  # facing the handle
        back = REACH_M + (STANDOFF_BACK_M if site == "handle_standoff" else 0.0)
        if site == "door_open":
            back = 0.0
        return np.asarray(h, float) + rz(float(out), (back, 0.0, 0.0)) - rz(yaw, w["grip"]), yaw
    yaw = wrap(float(w["front_yaw"]) + math.pi)  # facing into the cabinet
    if site == "cabinet_front":
        f = np.asarray(w["front"], float)
        z = float(w["cap"][2]) + BUTTON_ABOVE_M - float(w["grip"][2])
        return np.array([*(f[:2] + FRONT_M * rz(float(w["front_yaw"]), (1.0, 0.0, 0.0))[:2]), z]), yaw
    if site in ("button_above", "button_base"):
        up = BUTTON_ABOVE_M if site == "button_above" else 0.0
        return np.asarray(w["cap"], float) + (0.0, 0.0, up) - rz(yaw, w["grip"]), yaw
    raise ValueError(f"unknown site {site!r}")


def compile_plan(plan: dict, scene: dict) -> dict:
    """Execution program: per subtask its dependencies, what the drone and the arm do, and a NOMINAL goal pose and
    schedule. The executor resolves each goal again from the measured state when the subtask starts."""
    robots = {r["name"]: r for r in scene["robots"]}
    obj = {o["name"]: o for o in scene["objects"]}
    cab = next(o for o in scene["objects"] if o.get("fixture"))
    button = next(o for o in scene["objects"] if o.get("movable"))
    pose = {n: (np.array(r["position"], float), math.radians(r["yaw_deg"])) for n, r in robots.items()}
    home = dict(pose)
    last: Dict[str, str] = {}
    prog: Dict[str, dict] = {}
    for s in plan["subtasks"]:
        rb = s["robot"]
        p0, y0 = pose[rb]
        arm, ref = s["arm_skill"], obj.get(s["reference"], {})
        if s["drone_skill"] == "hover":
            p1, y1 = p0, y0
            dur = SKILL_S.get(arm, SETTLE_S)
        else:
            w = dict(base_pos=p0, base_yaw=y0, grip=GRIPPER[robots[rb]["preset"]]["ready"], home_pos=home[rb][0], home_yaw=home[rb][1],
                     front=cab["position"], front_yaw=math.radians(cab["front_yaw_deg"]), cap=button["position"])
            if "door" in ref:
                w.update(handle=ref["handle_position"], handle_out=math.radians(ref["handle_out_yaw_deg"]),
                         open_handle=ref["open_handle_position"], open_handle_out=math.radians(ref["open_handle_out_yaw_deg"]))
            p1, y1 = site_goal(s["site"], w)
            y1 = y0 + wrap(y1 - y0)
            dur = move_seconds(p0, p1, y0, y1, s["speed"])
            if s["site"] == "door_open":
                dur = max(dur, float(np.linalg.norm(p1 - p0)) * 1.25 * 1.875 / DOOR_PEAK_SPEED)  # an arc, not the chord
        deps = sorted(set(s["after"]) | ({last[rb]} if rb in last else set()))
        prog[s["id"]] = dict(
            id=s["id"], robot=rb, description=s["description"], deps=deps,
            drone=dict(skill=s["drone_skill"], mode="station_keeping" if s["drone_skill"] == "hover" else "tracking",
                       site=s["site"], reference=s["reference"], speed=s["speed"],
                       start_pos=p0.tolist(), start_yaw=y0, goal_pos=np.asarray(p1).tolist(), goal_yaw=y1, duration_s=dur),
            arm=dict(skill=arm, object=s["arm_object"]), done_when=s["done_when"])
        pose[rb], last[rb] = (np.asarray(p1, float), y1), s["id"]
    for sid in [s["id"] for s in plan["subtasks"]]:
        e = prog[sid]
        e["t_start"] = max([prog[d]["t_end"] for d in e["deps"]], default=0.0)
        e["t_end"] = e["t_start"] + e["drone"]["duration_s"]
    return dict(task="AerialCabinetGrasp", robots=sorted(robots), subtasks=[prog[s["id"]] for s in plan["subtasks"]],
                duration_s=max((e["t_end"] for e in prog.values()), default=0.0),
                home={r: dict(pos=home[r][0].tolist(), yaw=home[r][1]) for r in robots})


def scene_from_env(env, instruction: str = "Open both doors of the cabinet and take the button out of it.") -> dict:
    """The scene description of a (reset) AerialCabinetGrasp env, positions relative to the env's origin."""
    from aetos_multiam.environments.collaborative.aerial_cabinet_grasp import NUM_DOOR_AGENTS

    cab = env.cabinet
    origin = env.envs_positions[0].cpu().numpy()
    types = {"fahexa750_gripper": ("hexacopter (0.75 m frame, 1.1 m across the propellers) with a 4-DoF arm on top that reaches 0.75 m "
                                   "forward, and a two-finger gripper", ["ready", "grasp_handle", "hold", "release"]),
             "hummingbird340_2dof_gripper": ("small quadrotor (0.34 m) with a short 2-DoF arm hanging under it and a three-finger gripper",
                                             ["ready", "pick_button", "hold"])}
    robots = []
    for i, am in enumerate(env.aerial_manipulators):
        st = am.drone.get_state()[0, 0, :7].cpu().numpy()
        yaw = math.degrees(math.atan2(2 * (st[3] * st[6] + st[4] * st[5]), 1 - 2 * (st[5] ** 2 + st[6] ** 2)))
        preset = str(env.cfg.task.aerial_manipulators[i].preset)
        robots.append(dict(name=f"am_{i}", type=types[preset][0], preset=preset, arm_skills=types[preset][1],
                           position=[round(float(v), 3) for v in st[:3]], yaw_deg=round(yaw, 1)))
    objects = []
    for d in range(NUM_DOOR_AGENTS):
        def out(f):
            n = cab.handle_normal(d, f)
            return round(math.degrees(math.atan2(n[1], n[0])), 1)

        objects.append(dict(name=("door_left", "door_right")[d], door=d, state="closed",
                            handle_position=[round(float(v), 3) for v in cab.handle_position(d, 0.0)], handle_out_yaw_deg=out(0.0),
                            open_handle_position=[round(float(v), 3) for v in cab.handle_position(d, DOOR_OPEN_FRACTION)],
                            open_handle_out_yaw_deg=out(DOOR_OPEN_FRACTION)))
    bp = env.button._view.get_world_poses()[0].reshape(-1, 3)[0].cpu().numpy() - origin
    objects.append(dict(name="button", movable=True, position=[round(float(bp[0]), 3), round(float(bp[1]), 3), round(float(bp[2]) + BUTTON_CAP_Z_M, 3)],
                        behind=["door_left", "door_right"]))
    fx, fy, fz = cab.shelf_position(env.button_compartment, 0.5, 0.0)
    fn = cab.front_normal
    objects.append(dict(name="cabinet", fixture=True, position=[round(float(fx), 3), round(float(fy), 3), round(float(fz), 3)],
                        front_yaw_deg=round(math.degrees(math.atan2(fn[1], fn[0])), 1)))
    return dict(task="AerialCabinetGrasp", instruction=instruction, robots=robots, objects=objects)


# The middle of the cap's straight side above the button's pose (the pose of its main body as the simulation reports
# it). The side is 6 mm high, 64..70 mm; the cap's top is at 72.5 mm. (In the USD, before the first step, the meshes
# stand 3.7 mm higher than that against the same pose.)
BUTTON_CAP_Z_M = 0.066  # held and lifted from 65 and 67 mm; from 68.5 mm it slipped on the way up
