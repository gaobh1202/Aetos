"""The arm skills of AerialAssembly in the arm-skill scripts (collect_assembly_arm_demo.py): what the two
iris650_soarm100 robots do with their gears. Importable before Isaac Sim starts.

    pick_gear     take a gear off the table by the post on its top and lift it
    insert_gear   bring the gear over its shaft, lower it onto the shaft, let go and back off upwards

The gripper, its drives, its postures and its cameras are the AerialHandover donor's
(scripts/handover_skill_robots.py): the same robot, fingers down, the jaw closing across a level bar 30 mm
thick -- there the hammer's handle, here an arch on the gear's top: that bar on a leg at each end (FactoryGear.grab_handle = "arch").
The gear as first built carried an upright post instead. That cannot be held by this gripper: its finger tips
are 8..14 mm wide (collect_assembly_arm_demo.py --describe-gripper), so an upright round post between them is
held at two points and is pushed out when the jaw closes, from above (0/16 scripted picks, whatever the aim)
and from the side (0/9) alike, the 50 g gear sliding or tipping away.

What the insertion has to achieve (debug/probe_gear_drop.py, gears at scale 4, 0.9 mm between bore and shaft):
a gear let go upright 5 mm above its shaft goes down it when its axis is within 2..3 mm of the shaft's, and
jams tilted from 5 mm. The second gear also has to mesh with the first: let go at a random angle it comes to
rest on the first gear's teeth 38 mm short (14 of 16), so it is pressed down while the wrist turns it to and fro.
"""
import math

from handover_skill_robots import DRONE_STATE_NAMES, DT, RECORD_EVERY, ROBOT as _HANDOVER, camera_quat  # noqa: F401

SKILLS = ("pick_gear", "insert_gear", "mesh_gear")
PHASES = {  # per skill: (phase, seconds). `reach` is ONE motion through the pregrasp point: no stop on the way
    "pick_gear": (("reach", 3.0), ("close", 1.0), ("lift", 1.5), ("hold", 0.5)),
    # The gear is brought over the shaft, lowered until the shaft is ENGAGE_BELOW inside its bore, and let go: it goes
    # down the rest by itself. Pressed down the whole way it jams on the shaft and turns between the pads (4 of 5).
    "insert_gear": (("align", 3.0), ("lower", 2.5), ("open", 0.8), ("retreat", 1.5), ("hold", 1.0)),
    # The second gear has to mesh with the first. Let go as above it comes to rest on the first gear's teeth, 38 mm
    # short, unless it is within 1 deg of the one angle in every 15 at which the teeth pass (debug/probe_gear_drop.py
    # --mesh: 2 of 16 angles) -- nothing a camera can aim for. So it is let go there (`drop`: the shaft is now 42 mm
    # inside its bore and holds it upright), the gripper follows it down, takes the post again in a lighter grip
    # (`regrip`) and turns it to and fro about its axis while pressing it down a little (`seat`), until the teeth
    # pass and it goes down. Turned while the shaft is only 15 mm inside the bore it is levered over and jams (6 of 8).
    "mesh_gear": (("align", 3.0), ("lower", 2.5), ("drop", 1.2), ("follow", 1.5), ("regrip", 0.8), ("seat", 9.0), ("open", 0.8),
                  ("retreat", 1.5), ("hold", 1.0)),
}
TASKS = {
    "pick_gear": "Grasp the gear on the table by the post on its top and lift it.",
    "insert_gear": "Put the gear onto its shaft, let it go and move the gripper away.",
    "mesh_gear": "Put the gear onto its shaft, turn it until it meshes with the gear beside it, let it go and move the gripper away.",
}
ROBOT = dict(_HANDOVER["donor"])
ROBOT.update(park=((0.0, -3.0, 1.9), math.pi / 2), start_back=0.07, retreat=0.05, spread=(0.03, 0.03, 0.02))
# The same skills with amov950_airbot_bottom (6-DoF AIRBOT Play arm under the airframe, parallel gripper), its drives,
# pad friction and cameras as in AerialTransport (scripts/arm_skill_robots.py). Two flat pads close on the gear's
# upright post from either side: the post as first built, no other handle. The arm cannot point its fingers
# straight down under the airframe (the Cartesian controller gets within 40..50 deg), and does not have to: in its
# default posture the fingers point forward and about 30 deg down, and with the gripper rolled a quarter turn
# (roll_deg) the two pads are upright planes either side of the heading -- an upright post lies in them slantwise.
# The gripper comes at the post along its fingers (approach="fingers"). grip_close: the finger
# command that presses the pads on the 30 mm post (they stall at 15 mm; 6 mm past that is 30 N per finger, the
# squeeze AerialTransport holds its handle with). home: the arm's default posture there (None: read from its file).
from arm_skill_robots import ROBOTS as _TRANSPORT  # noqa: E402

_A = _TRANSPORT["amov950_airbot_bottom"]
AIRBOT = dict(preset="amov950_airbot_bottom", link=_A["link"], point=_A["point"], arm=_A["arm"], gripper=_A["gripper"],
              open=_A["open"], grip_close=0.009, grip_tol=0.004, drives="amov950_airbot_bottom", bases=_A["bases"],
              # light_grip: 1.5 mm past the stall, 7.5 N per finger: enough to turn the gear against the teeth it
              # rests on, and the pads slip down the post at about 18 N instead of forcing it
              light_grip=0.0135, handle="post", aim=(0.0, 0.0, 0.0), roll_deg=90.0, approach="fingers", depth_max=_A["depth_max"],
              park=((0.0, -3.0, 2.2), math.pi / 2), start_back=0.08, retreat=0.06, spread=(0.03, 0.03, 0.02))
ROBOTS = {"iris650_soarm100": ROBOT, "amov950_airbot_bottom": AIRBOT}
POST_GRIP_BELOW_TOP = 0.040            # m: the gripper centre on the upright post, below its top (the post is 80 mm long)
GEARS = ("medium", "small")            # environments/collaborative/aerial_assembly.AGENT_GEARS: robot 0's, robot 1's
SCALE = 4.0                            # cfg/task/AerialAssembly.yaml gear_scale
HANDLE = "arch"                        # FactoryGear.grab_handle; the grasp site is the middle of its bar
# Where the bar's axis is aimed in the gripper-centre frame (x: towards the jaw, z: up the fingers; the tips are 9 mm
# below the centre). 12 mm up puts the tips 6 mm below the bar's underside, so the closing jaw's tip goes under it.
# The hammer's handle is aimed 4 mm up: there the table it lies on brings the tips under; this bar is in the air.
HANDLE_AIM = (0.006, 0.0, 0.012)
LIFT = 0.05                            # m: how far a picked gear is lifted, and the gripper backs off after letting go
ALIGN_ABOVE = 0.010                    # m: the gear's underside above the shaft's top when it has been aligned
ENGAGE_BELOW = 0.015                   # m: ... and below it once it has been lowered onto the shaft
SEAT_ABOVE = 0.004                     # m: how far above its seat the gear is pressed down to
TWIST = (math.radians(30.0), 0.12)     # the wrist's to-and-fro while seating: amplitude, Hz. The post slips in the light grip, so the gear turns about 60% of it, and the small gear's teeth are about 30 deg apart: at 12 deg the gear never got through a whole pitch (13/30 scripted), at 30 deg it does (9/12)
# --seat peck: the gear is lifted `lift` clear of the teeth it rests on, turned by `step`, and set down again, once per
# `period`; it has gone in when it is `in` below where it rested. `press`: how far beyond the gear the gripper is aimed.
PECK = dict(period=0.5, lift=0.003, step=math.radians(3.5), press=0.004)
PECK["in"] = 0.010      # (4 mm is reached by a gear that merely tips on the teeth)
PECK["max_turn"] = math.radians(48.0)  # the wrist goes no further than this, then steps back the other way
SEAT_PUSH = 0.012                      # m: how far down the post the gripper may slip while it presses the gear down
SKILL_OF = {"medium": "insert_gear", "small": "mesh_gear"}  # the skill that puts each gear on its shaft
ALIGN_TOL = 0.0025                     # m: the gear goes down only while its axis is this close to the shaft's (it jams tilted from 4 mm)
GRIP_REACH = 0.05                      # m: the gear is in a gripper that is not open and this close to its grasp site
