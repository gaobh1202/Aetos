"""Skill library, plan format, validation and geometry for AerialHandover.

Two different robots: one whose arm hangs under the airframe and can pick an object off a table, one whose
arm sits on top and can only take an object held out in the air and drop it into a container. The planner is
told what each robot can do (``scene["robots"][i]["arm_skills"]``) and has to arrange the handover itself.

As in ``plan.py`` a plan holds no numbers. ``site_goal`` turns a named site into a base pose from where
things are *now*; the executor calls it when a subtask starts (the hammer hangs in a gripper wherever the
grasp left it), ``compile_plan`` calls it on a nominal world to schedule the plan.

Scene (input)::

    {"task": "AerialHandover", "instruction": str,
     "robots":  [{"name", "type", "preset", "arm_skills": [...], "position", "yaw_deg"}, ...],
     "objects": [{"name": "hammer", ...}, {"name": "pick_table", ...}, {"name": "handover_point", ...},
                 {"name": "tote", ...}]}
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
    "stow": "Arm in its ready posture, gripper open and empty. For flight without the object; every pick or "
            "take starts from it.",
    "pick": "Learned visuomotor policy: reach down, close the gripper on the object lying on a table and lift "
            "it a few centimetres. Needs the drone hovering at the object's 'pick_base' site.",
    "carry": "Arm in its carrying posture, gripper closed on the object. For flying with the object and for "
             "presenting it at the handover point.",
    "take": "Learned visuomotor policy: reach up from BELOW an object that ANOTHER robot is holding still at the "
            "handover point and close the gripper across it. Needs the drone hovering at the object's 'take_base' site.",
    "hold": "Keep arm and gripper exactly as they are, closed on the object. Use it between a take and the "
            "moment the other robot has let go.",
    "release": "Learned visuomotor policy: open the gripper and lift it off an object that another robot has "
               "taken. Only the robot that was holding the object first runs it.",
    "drop": "Learned visuomotor policy: bring the held object over the container and open the gripper. Needs "
            "the drone hovering at the container's 'drop_base' site.",
}
SITES = {
    "pick_standoff": "Above the object's pick_base. Approach an object on a table through this site (reference: the object).",
    "pick_base": "Hover pose from which the pick skill reaches the object on the table (reference: the object).",
    "exchange": "Hover pose that holds the carried object at the handover point, its free end towards the "
                "other robot (reference: the handover point).",
    "staging": "Waiting pose for an empty-handed robot that will take the object: on its own side of the handover "
               "point, low, 1.6 m short of it and clear of the tables and of the other robot's route. It may be flown to "
               "at any time, also while the other robot is still picking (reference: the handover point).",
    "take_standoff": "Below and behind the take_base of an object held by another robot, at a safe distance. "
                     "Approach through this site (reference: the object).",
    "take_base": "Hover pose under the held object from which the take skill reaches up to it (reference: the object).",
    "drop_base": "Hover pose that holds the carried object above the container (reference: the container).",
    "retreat": "Up and back from where the robot is, clear of the object and the other robot (reference: the object).",
    "home": "The robot's own start pose (reference: the robot's own name).",
}
DONE_WHEN = {
    "arrived": "the drone is at the site and steady",
    "grasped": "pick: the gripper holds the object and has lifted it",
    "taken": "take: the gripper holds the object the other robot presents",
    "released": "release: the gripper is open and clear of the object",
    "dropped": "drop: the object has been let go over the container",
}
SPEEDS = ("slow", "normal", "fast")
LEARNED = {"pick": "grasped", "take": "taken", "release": "released", "drop": "dropped"}  # arm skill -> its done_when
SKILL_SITE = {"pick": "pick_base", "take": "take_base", "drop": "drop_base"}        # where the drone hovers for it

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string", "description": "Brief: how the task was decomposed and why."},
        "allocation": {
            "type": "array",
            "description": "Which robot takes which role, and why.",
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
                    "arm_object": {"type": "string", "description": "Object the arm acts on or holds; empty string if none."},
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

The robots are NOT alike. Each robot's entry in the scene lists `arm_skills`, the only arm skills it has, and \
says how its arm is mounted. A robot without a skill cannot do that step, so an object may have to change \
hands in the air: one robot presents it at the handover point and hovers, the other takes it, the first lets \
go and leaves, the second carries on.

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

Speed is one of {", ".join(SPEEDS)}: fast for free flight far from anything, normal when carrying the object, \
slow for the last approach to a pick_base, exchange, take_base or drop_base.

Rules the executor enforces:
- A subtask belongs to one robot. A robot's subtasks run in the order listed; `after` adds waits on other \
robots' subtasks. List subtasks so that everything named in `after` appears earlier.
- A robot may only use the arm skills in its own `arm_skills`.
- pick, take and drop need the drone hovering (drone skill hover) at pick_base / take_base / drop_base, reached \
by an earlier goto; approach pick_base through pick_standoff and take_base through take_standoff. Their \
done_when is grasped / taken / dropped. Every other subtask except a release ends on arrived.
- An empty-handed robot's arm skill is stow. A robot holding the object uses carry (hold right after a take), \
and its arm_object is the object.
- Handover: the holder flies (goto, arm carry) to the exchange site of the handover point and stays there. \
take_standoff and take_base are defined by where the held object is, so the taking robot may fly to them only \
`after` the holder has arrived at exchange. After the take, the taker hovers with arm skill hold; the first \
holder runs release (hover, done_when released, `after` the take), then flies to the retreat site and goes \
home. The taker may fly on only `after` that flight to the retreat site is done: until then the two arms are \
within centimetres of each other.
- While two robots grip the object neither may fly: hover only.
- drop comes last for the object; afterwards that robot stows its arm and goes home.
- Plan the team's time, not one robot after the other. Subtasks of different robots run at the same time \
unless `after` orders them, so give `after` only the waits the task needs. A robot whose turn comes later \
should use the time the other robot spends on its own steps: the future taker flies to the staging site of the \
handover point at the start and waits there, instead of leaving home only when the object is already presented.
- Only free flight to staging or home may overlap with another robot's work. Never plan two robots near the \
same table at once, and nothing but the handover itself brings them closer than 1.5 m.
- In `reasoning`, give the team's timeline: for each phase, what every robot is doing.

Use the robot and object names exactly as given in the scene description.

Answer with one JSON object and nothing else. It must conform to this JSON Schema (every listed property is \
required; use "" or [] where a field does not apply):
{json.dumps(PLAN_SCHEMA)}"""


def validate_plan(plan: dict, scene: dict) -> List[str]:
    """Problems that make the plan unexecutable (empty list: executable), worded for the planner."""
    errs: List[str] = []
    robots = {r["name"]: r for r in scene["robots"]}
    objects = {o["name"]: o for o in scene["objects"]}
    movable = [o["name"] for o in scene["objects"] if o.get("movable")]
    containers = [o["name"] for o in scene["objects"] if o.get("container")]
    points = [o["name"] for o in scene["objects"] if o.get("handover_point")]
    subtasks = plan.get("subtasks", [])
    ids = [s["id"] for s in subtasks]
    if len(set(ids)) != len(ids):
        errs.append("subtask ids are not unique")
    seen: set = set()
    waited: Dict[str, set] = {}      # subtask id -> everything known to be done when it starts
    last: Dict[str, str] = {}        # robot -> its previous subtask
    at: Dict[str, tuple] = {}        # robot -> (site, reference) it last flew to
    holder: Dict[str, List[str]] = {o: [] for o in movable}  # object -> robots gripping it
    presented: Dict[str, str] = {}   # object -> id of the subtask that brought it to the exchange site
    taken: Dict[str, str] = {}       # object -> id of the take
    released: Dict[str, str] = {}    # object -> id of the release after that take
    cleared: Dict[str, str] = {}     # object -> id of the releasing robot's flight away
    leaving: Dict[str, str] = {}     # robot that has just released -> the object
    dropped: set = set()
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
        site, ref, arm, obj, drone = s["site"], s["reference"], s["arm_skill"], s["arm_object"], s["drone_skill"]
        mine = [o for o, h in holder.items() if rb in h]
        # -- where the drone goes
        if site == "home":
            if ref != rb:
                errs.append(f"{tag}: site 'home' needs reference = the robot's own name")
        elif site == "exchange":
            if ref not in points:
                errs.append(f"{tag}: site 'exchange' needs the handover point as reference ({points}), got {ref!r}")
            if drone == "goto" and not mine:
                errs.append(f"{tag}: only a robot holding the object goes to the exchange site")
        elif site == "staging":
            if ref not in points:
                errs.append(f"{tag}: site 'staging' needs the handover point as reference ({points}), got {ref!r}")
            if drone == "goto" and mine:
                errs.append(f"{tag}: staging is for an empty-handed robot waiting to take the object")
        elif site == "drop_base":
            if ref not in containers:
                errs.append(f"{tag}: site 'drop_base' needs the container as reference ({containers}), got {ref!r}")
            if drone == "goto" and not mine:
                errs.append(f"{tag}: only a robot holding the object goes to drop_base")
        elif ref not in movable:
            errs.append(f"{tag}: site {site!r} needs the object as reference ({movable}), got {ref!r}")
        elif site in ("take_standoff", "take_base") and drone == "goto":
            if ref not in presented:
                errs.append(f"{tag}: {site} exists only once another robot holds {ref} at the exchange site")
            elif presented[ref] not in w:
                errs.append(f"{tag}: {site} depends on where {ref} is held; add {presented[ref]!r} to 'after'")
        elif site in ("pick_standoff", "pick_base") and drone == "goto" and (holder[ref] or ref in dropped):
            errs.append(f"{tag}: {ref} is no longer on the table")
        if drone == "hover" and at.get(rb) != (site, ref):
            errs.append(f"{tag}: hover must name the site the robot already reached ({at.get(rb)}), not ({site}, {ref})")
        if drone == "goto":
            for o in mine:
                if len(holder[o]) > 1:
                    errs.append(f"{tag}: {rb} and another robot both grip {o}; {rb} may only hover until "
                                + ("it has released" if taken.get(o) and holder[o][0] == rb else "the other robot has released"))
                elif o in taken and holder[o] == [rb] and cleared.get(o) not in w:
                    errs.append(f"{tag}: the taker flies only after the other robot has released AND flown to its retreat site; "
                                + (f"add {cleared[o]!r} to 'after'" if o in cleared else "list that retreat earlier and name it in 'after'"))
            if rb in leaving:
                if site != "retreat":
                    errs.append(f"{tag}: after its release {rb} first flies to the retreat site of {leaving[rb]}")
                cleared[leaving.pop(rb)] = s["id"]
            if site == "pick_base" and at.get(rb) != ("pick_standoff", ref):
                errs.append(f"{tag}: approach pick_base through pick_standoff")
            if site == "take_base" and at.get(rb) != ("take_standoff", ref):
                errs.append(f"{tag}: approach take_base through take_standoff")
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
        if arm in ("pick", "take", "drop"):
            want_ref = obj if arm != "drop" else (containers[0] if containers else "")
            if obj not in movable:
                errs.append(f"{tag}: {arm} needs arm_object = the object ({movable})")
            elif (site, ref) != (SKILL_SITE[arm], want_ref):
                errs.append(f"{tag}: {arm} needs the drone hovering at {SKILL_SITE[arm]} of {want_ref}")
        if arm == "stow" and mine:
            errs.append(f"{tag}: stow while holding {mine[0]}; use carry or hold")
        if arm in ("carry", "hold", "release", "drop") and not mine:
            errs.append(f"{tag}: {arm}, but {rb} holds nothing")
        if arm in ("carry", "hold") and mine and obj != mine[0]:
            errs.append(f"{tag}: arm_object must be {mine[0]!r}, the object {rb} holds")
        if obj in movable:
            if arm == "pick":
                if holder[obj] or obj in dropped:
                    errs.append(f"{tag}: {obj} is not on the table any more")
                if mine:
                    errs.append(f"{tag}: {rb} already holds {mine[0]}")
                holder[obj] = [rb]
            elif arm == "take":
                if len(holder[obj]) != 1 or holder[obj][0] == rb:
                    errs.append(f"{tag}: take needs {obj} held by exactly one other robot")
                elif at.get(holder[obj][0], ("", ""))[0] != "exchange":
                    errs.append(f"{tag}: {holder[obj][0]} must hold {obj} at the exchange site before it can be taken")
                holder[obj] = [*holder[obj], rb]
                taken[obj] = s["id"]
            elif arm == "release" and rb in holder[obj]:
                if len(holder[obj]) != 2 or holder[obj][0] != rb:
                    errs.append(f"{tag}: release is for the first holder once the other robot has taken {obj}")
                elif taken[obj] not in w:
                    errs.append(f"{tag}: release only after the take; add {taken[obj]!r} to 'after'")
                holder[obj] = [h for h in holder[obj] if h != rb]
                released[obj] = s["id"]
                leaving[rb] = obj
            elif arm == "drop" and rb in holder[obj]:
                if len(holder[obj]) != 1:
                    errs.append(f"{tag}: drop while another robot still grips {obj}")
                elif obj in taken and released.get(obj) not in w:
                    errs.append(f"{tag}: drop only after the other robot's release")
                holder[obj] = []
                dropped.add(obj)
            elif arm == "carry" and (site, drone) == ("exchange", "goto"):
                presented[obj] = s["id"]
        if drone == "goto":
            at[rb] = (site, ref)
        seen.add(s["id"])
        last[rb] = s["id"]
    for o, h in holder.items():
        if h:
            errs.append(f"the plan ends with {o} still held by {h}")
        elif o not in dropped:
            errs.append(f"the plan never drops {o} into the container")
    return errs


def reference_plan(donor="am_0", receiver="am_1", obj="hammer", point="handover_point", tote="tote") -> dict:
    """What the scripted task demo does (scripts/collab_demo/missions.py: handover), in the planner's format."""
    def st(i, rb, desc, drone, site, ref, speed, arm, o, done="arrived", after=()):
        return dict(id=i, robot=rb, description=desc, drone_skill=drone, site=site, reference=ref, speed=speed,
                    arm_skill=arm, arm_object=o, done_when=done, after=list(after))

    return dict(
        reasoning="Only the under-slung arm can pick from a table and only the top-mounted arm can drop into the "
                  "tote, so the hammer changes hands at the handover point.",
        allocation=[dict(robot=donor, role="pick the hammer and present it", reason="its arm reaches down onto the table"),
                    dict(robot=receiver, role="take the hammer and drop it into the tote", reason="it has the take and drop skills")],
        subtasks=[
            st("d_above", donor, "fly above the hammer", "goto", "pick_standoff", obj, "fast", "stow", ""),
            st("d_descend", donor, "descend to the pick pose", "goto", "pick_base", obj, "slow", "stow", ""),
            st("d_pick", donor, "pick the hammer off the table", "hover", "pick_base", obj, "slow", "pick", obj, "grasped"),
            st("d_present", donor, "carry the hammer to the handover point", "goto", "exchange", point, "normal", "carry", obj),
            st("r_stage", receiver, "meanwhile: fly to the waiting pose near the handover point", "goto", "staging", point, "fast", "stow", ""),
            st("r_approach", receiver, "move under the free end of the hammer", "goto", "take_standoff", obj, "normal", "stow", "", after=["d_present"]),
            st("r_close_in", receiver, "move in to the take pose", "goto", "take_base", obj, "slow", "stow", ""),
            st("r_take", receiver, "take the hammer", "hover", "take_base", obj, "slow", "take", obj, "taken"),
            st("d_release", donor, "let go of the hammer", "hover", "exchange", point, "slow", "release", obj, "released", after=["r_take"]),
            st("d_retreat", donor, "back away", "goto", "retreat", obj, "slow", "stow", ""),
            st("d_home", donor, "return to the start zone", "goto", "home", donor, "fast", "stow", ""),
            st("r_to_tote", receiver, "carry the hammer over the tote", "goto", "drop_base", tote, "normal", "carry", obj, after=["d_retreat"]),
            st("r_drop", receiver, "drop the hammer into the tote", "hover", "drop_base", tote, "slow", "drop", obj, "dropped"),
            st("r_home", receiver, "return to the start zone", "goto", "home", receiver, "fast", "stow", ""),
        ])


# -- geometry ---------------------------------------------------------------------------------------------
#: Gripper centre in the base's yaw frame (x ahead, z up), m, with the arm stowed and carrying
#: (scripts/collect_handover_arm_demo.py prints them). Only the nominal schedule uses these; the executor measures.
#: drop: with the gripper tipped forward to let the object go.
GRIPPER = {"iris650_soarm100": dict(stow=(0.147, -0.011, -0.443), carry=(0.154, -0.011, -0.526)),
           "uaquad600_gripper": dict(stow=(0.219, 0.0, 0.358), carry=(0.219, 0.0, 0.358), drop=(0.419, 0.0, 0.229))}
# Grasp sites on the handle, hammer frame (handle along x, head at -x, free end at +0.106, centre of mass at
# +0.003): scripts/handover_skill_robots.py. The picker's jaw next to the head; the taker's fingers point up on
# either side of the handle, next to the centre of mass.
PICK_SITE, TAKE_SITE = (-0.070, 0.00025, 0.0), (0.008, 0.00025, 0.0)
HAMMER_CENTRE = (-0.027, 0.0, 0.0)  # centre of its bounding box, hammer frame (nominal)
#: The arm skills' start conditions, as their demonstrations were collected (scripts/handover_skill_robots.py):
PICK_ABOVE_M = 0.07    # pick: stowed gripper centre this far above the grasp site
TAKE_BELOW_M = 0.10    # take: stowed gripper centre (fingers up) this far below the handle's grasp site
# drop: the gripper centre, tipped forward, above the centre of the tote's rim, and beyond it along the heading
DROP_HEIGHT_M, DROP_LEAD_M = 0.42, 0.02
STANDOFF_UP_M = 0.35                                   # pick_standoff: above pick_base
TAKE_STANDOFF_BACK_M, TAKE_STANDOFF_DOWN_M = 0.45, 0.20  # take_standoff: behind and below take_base
RETREAT_BACK_M, RETREAT_UP_M = 0.50, 0.30
STAGING_BACK_M, STAGING_Z_M = 1.6, 0.80                # staging: this far from the handover point, at this height
PEAK_SPEED = {"slow": 0.3, "normal": 0.6, "fast": 1.0}  # m/s
MIN_MOVE_S, SETTLE_S, POSTURE_S = 1.0, 1.0, 2.0
SKILL_S = {"pick": 6.5, "take": 5.0, "release": 3.0, "drop": 4.5}  # one demonstration of each learned skill


def rz(yaw: float, v) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]])


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def quintic(u):
    u = np.clip(u, 0.0, 1.0)
    return 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5


def move_seconds(p0, p1, y0, y1, speed: str) -> float:
    path = max(float(np.linalg.norm(np.asarray(p1) - np.asarray(p0))), abs(y1 - y0) * 0.5)
    return max(MIN_MOVE_S, path * 1.875 / PEAK_SPEED[speed])


def site_goal(site: str, w: dict):
    """Base pose (position (3,), yaw) of `site` for one robot, from where things are now. `w`:

    base_pos, base_yaw   the robot's base
    grip                 its gripper centre in its base yaw frame (rz(-base_yaw, world offset))
    drop_grip            the same once the arm has tipped the gripper forward to drop (GRIPPER[preset]["drop"])
    hammer_pos, hammer_yaw, hammer_centre   the hammer's origin and heading (handle axis, free end at +x) and
                         its bounding-box centre in the hammer frame
    exchange             the handover point
    partner_pos          the other robot
    tote_top, tote_yaw   centre of the tote's rim
    home_pos, home_yaw   the robot's start pose
    """
    p, y, grip = np.asarray(w["base_pos"], float), float(w["base_yaw"]), np.asarray(w["grip"], float)
    hp, hy = np.asarray(w["hammer_pos"], float), float(w["hammer_yaw"])
    if site == "home":
        return np.asarray(w["home_pos"], float), float(w["home_yaw"])
    if site == "retreat":
        return p + rz(y, (-RETREAT_BACK_M, 0.0, 0.0)) + (0.0, 0.0, RETREAT_UP_M), y
    if site in ("pick_base", "pick_standoff"):
        # heading along the handle, whichever way needs the smaller turn (the jaw closes across it either way)
        yaw = hy if abs(wrap(hy - y)) <= math.pi / 2 else hy + math.pi
        target = hp + rz(hy, PICK_SITE) + (0.0, 0.0, PICK_ABOVE_M + (STANDOFF_UP_M if site == "pick_standoff" else 0.0))
        return target - rz(yaw, grip), yaw
    if site in ("take_base", "take_standoff"):
        yaw = hy + math.pi  # under the handle, heading along it towards the head: the fingers close across it
        away = (-TAKE_STANDOFF_BACK_M, 0.0, -TAKE_STANDOFF_DOWN_M) if site == "take_standoff" else (0.0, 0.0, 0.0)
        return hp + rz(hy, TAKE_SITE) - (0.0, 0.0, TAKE_BELOW_M) + rz(yaw, away) - rz(yaw, grip), yaw
    if site == "staging":
        e, h = np.asarray(w["exchange"], float), np.asarray(w["home_pos"], float)
        d = (h[:2] - e[:2]) / max(float(np.linalg.norm(h[:2] - e[:2])), 1e-6)  # towards the robot's own side
        return np.array([*(e[:2] + STAGING_BACK_M * d), STAGING_Z_M]), math.atan2(-d[1], -d[0])
    if site == "exchange":
        e, q = np.asarray(w["exchange"], float), np.asarray(w["partner_pos"], float)
        yaw = y + wrap(math.atan2(q[1] - e[1], q[0] - e[0]) - hy)  # the handle's free end towards the partner
        return e - rz(yaw, grip), yaw
    if site == "drop_base":
        yaw = float(w["tote_yaw"]) + math.pi  # where the gripper, once tipped forward, is over the tote
        return np.asarray(w["tote_top"], float) + (0.0, 0.0, DROP_HEIGHT_M) + rz(yaw, (DROP_LEAD_M, 0.0, 0.0)) - rz(yaw, w["drop_grip"]), yaw
    raise ValueError(f"unknown site {site!r}")


def compile_plan(plan: dict, scene: dict) -> dict:
    """Execution program: per subtask its dependencies, what the drone and the arm do, and a NOMINAL goal pose and
    schedule (every skill taking its nominal time, the hammer sitting in the gripper where the demonstrations
    put it). The executor resolves each goal again from the measured state when the subtask starts."""
    robots = {r["name"]: r for r in scene["robots"]}
    obj = {o["name"]: o for o in scene["objects"]}
    hammer = next(o for o in scene["objects"] if o.get("movable"))
    tote = next(o for o in scene["objects"] if o.get("container"))
    point = next(o for o in scene["objects"] if o.get("handover_point"))
    pose = {n: (np.array(r["position"], float), math.radians(r["yaw_deg"])) for n, r in robots.items()}
    home = dict(pose)
    hp, hy = np.array(hammer["position"], float), math.radians(hammer["yaw_deg"])
    held: Dict[str, tuple] = {}  # robot -> (grasp site in the hammer frame, hammer heading relative to the base)
    posture = {n: "stow" for n in robots}
    last: Dict[str, str] = {}
    prog: Dict[str, dict] = {}
    for s in plan["subtasks"]:
        rb = s["robot"]
        p0, y0 = pose[rb]
        arm = s["arm_skill"]
        extra = 0.0
        if arm in ("stow", "carry") and posture[rb] != arm:
            posture[rb], extra = arm, POSTURE_S
        grip = np.array(GRIPPER[robots[rb]["preset"]][posture[rb]])
        for h in held:  # the hammer is where its holder's gripper is
            ph, yh = pose[h]
            hy = yh + held[h][1]
            hp = ph + rz(yh, GRIPPER[robots[h]["preset"]][posture[h]]) - rz(hy, held[h][0])
        if s["drone_skill"] == "hover":
            p1, y1 = p0, y0
            dur = SKILL_S.get(arm, SETTLE_S)
        else:
            other = next(n for n in robots if n != rb)
            p1, y1 = site_goal(s["site"], dict(
                base_pos=p0, base_yaw=y0, grip=grip, drop_grip=GRIPPER[robots[rb]["preset"]].get("drop", grip), hammer_pos=hp, hammer_yaw=hy, hammer_centre=HAMMER_CENTRE,
                exchange=point["position"], partner_pos=pose[other][0], tote_top=tote["rim_centre"],
                tote_yaw=math.radians(tote.get("yaw_deg", 0.0)), home_pos=home[rb][0], home_yaw=home[rb][1]))
            y1 = y0 + wrap(y1 - y0)
            dur = move_seconds(p0, p1, y0, y1, s["speed"])
        if arm == "pick":
            held[rb] = (np.array(PICK_SITE), wrap(hy - y0))
        elif arm == "take":
            held[rb] = (np.array(TAKE_SITE), wrap(hy - y0))
        elif arm in ("release", "drop"):
            held.pop(rb, None)
            if arm == "drop":
                hp = np.array(tote["position"], float)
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
    return dict(task="AerialHandover", robots=sorted(robots), subtasks=[prog[s["id"]] for s in plan["subtasks"]],
                duration_s=max((e["t_end"] for e in prog.values()), default=0.0),
                home={r: dict(pos=home[r][0].tolist(), yaw=home[r][1]) for r in robots})
