"""The two robots of AerialHandover in the arm-skill scripts (collect_handover_arm_demo.py, run_handover_program.py):
the four arm skills, each robot's gripper, postures and cameras, and the grasp sites on the hammer.
Importable before Isaac Sim starts.
"""
import math

import numpy as np

from arm_skill_robots import ROBOTS as TRANSPORT_ROBOTS, look_at  # scripts/arm_skill_robots.py

SKILLS = ("soarm100_grasp_hammer", "arm2_grasp_hammer", "soarm100_release", "gripper_release")
PHASES = {  # per skill: (phase, seconds)
    "soarm100_grasp_hammer": (("reach", 2.0), ("approach", 1.5), ("close", 1.0), ("lift", 1.5), ("hold", 0.5)),
    "arm2_grasp_hammer": (("reach", 2.0), ("approach", 1.5), ("close", 1.0), ("hold", 0.5)),
    "soarm100_release": (("open", 1.0), ("retreat", 1.5), ("hold", 0.5)),
    "gripper_release": (("align", 2.5), ("open", 1.0), ("hold", 1.0)),
}
TASKS = {
    "soarm100_grasp_hammer": "Grasp the hammer on the table by its handle and lift it.",
    "arm2_grasp_hammer": "Grasp the handle of the hammer held by the other robot.",
    "soarm100_release": "Release the hammer and move the gripper away.",
    "gripper_release": "Move the hammer over the tote and drop it in.",
}
# What differs between the two robots. `open` / `closed`: the one gripper number (SO101: jaw angle, rad; UAQuad:
# each finger's travel, m), within grip_tol; the gripper is commanded `squeeze` past `closed`. link / point: the gripper centre (as scripts/collab_demo/runtime.py for this task).
ROBOT = {
    "donor": dict(
        preset="iris650_soarm100", link="gripper", point=(0.0108, -0.0004, -0.095),
        arm=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], gripper={"gripper": 1.0},
        open=1.5, closed=0.11, grip_tol=0.10, squeeze=0.0,
        # The SO-ARM100's servos give 3.5 N m (assets/mjcf/iris_650_so_arm100_final/robot.xml); the USD authors 10.
        max_effort=3.5,
        # Holding by friction (grasp=friction, see FRICTION GRASP below): the jaw is driven towards its stop
        # (-0.1745) on a stiffer drive and stalls on the handle at about -0.13, about 1 N m of squeeze. Driven
        # harder (-0.27) it forces the handle up into the throat and closes to the stop under it: a loose cradle
        # the hammer slides out of when the receiver touches it.
        grip_close=-0.20, grip_gains={"gripper": (30.0, 1.5)}, grip_aim=(0.006, 0.0, 0.004),
        # The closed jaw and the fixed finger's tip cradle the handle from below (the jaw closes to its stop under
        # it). grip_aim: where the grasp site is aimed in the gripper-centre frame: 4 mm above the centre, so the
        # tips reach the table and close under the handle (aimed at the centre they close on its flanks and
        # squeeze it out: 3/8 scripted picks against 8/8), and 6 mm towards the jaw, clear of the fixed finger.
        # grip_unhook: the release's first move, gripper-centre frame, that takes the fixed finger's tip out from
        # under the handle before the gripper rises.
        grip_unhook=(-0.03, 0.0, 0.0),
        # Fingers down, the jaw closing sideways. With the fingers kept down the gripper centre reaches 0.06..0.19 m
        # ahead of the base and 0.43..0.55 m below it: `home` is near the top of that (the grasp is below it),
        # `carry` near the bottom (the release backs off upwards).
        home={"shoulder_lift": -0.6, "elbow_flex": 0.6, "wrist_flex": -math.pi / 2, "wrist_roll": math.pi / 2},
        carry={"shoulder_lift": -0.3, "elbow_flex": -0.3, "wrist_flex": -0.97, "wrist_roll": math.pi / 2},
        start_back=0.07, retreat=0.05, spread=(0.04, 0.04, 0.02),
        gains=TRANSPORT_ROBOTS["iris650_soarm100"]["gains"], depth_max={"wrist": 0.5, "base": 1.0},
        cameras={"wrist": ("link", *TRANSPORT_ROBOTS["iris650_soarm100"]["cameras"]["wrist"]),
                 "base": ("base", *TRANSPORT_ROBOTS["iris650_soarm100"]["cameras"]["base"])},
        camera_roll={"base": -135.0}, camera_tilt={"base": 15.0},  # the transport view turned so the arm's root is at the bottom centre
        park=((-3.0, 0.0, 1.9), 0.0)),
    "receiver": dict(
        # ee_link: fingers along -z, +y up when they point forward. The gripper centre is on the finger pads, 35 mm
        # from the palm side of the fingers (their slide rails) and 76 mm from the tips: where the handle is held
        # best (put there, gravity on, the base shaken +-6 cm at 1 Hz: it turns 5 deg; nearer the tips, 15..30 deg).
        preset="uaquad600_gripper", link="ee_link", point=(0.0111, -0.0321, -0.1096),
        arm=["arm_link1_yaw_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint", "arm_link4_pitch_joint"],
        gripper={"arm_lfinger_joint": 1.0, "arm_rfinger_joint": 1.0},
        # The fingers are together at 0 and apart at the top of their travel (0.05 m); the pads meet the handle
        # (30 mm across where it is taken) at about 0.003.
        open=0.045, closed=0.003, grip_tol=0.006, squeeze=0.0, gains={},
        # The fingers are driven shut, 6 mm past where they stall on the handle, each on a spring that presses with
        # 16 N there: inside the gripper's 20 N (AM-Bench's limit for it, assets/mjcf/ambench_quad_600_top_arm_final;
        # its own kp 100 N/m would press with 0.6 N). They must NOT reach the limit: the two fingers are separate
        # joints here (a real gripper's are coupled), and two fingers each pushing with a constant 20 N have no
        # stiffness sideways: the hammer drifts to one end of their travel and comes free. grip_held: above this
        # the fingers have stalled on something. grip_decompose: the authored collider is one hull per finger,
        # over the pad AND its slide rail: a wedge, not a pad. The colliders follow the meshes instead.
        grip_close=-0.002, grip_held=0.0015, grip_gains={"arm_lfinger_joint": (2500.0, 50.0), "arm_rfinger_joint": (2500.0, 50.0)},
        grip_effort=20.0, grip_decompose=True,
        # The hammer is taken from BELOW, the fingers pointing up on either side of the handle and closing across
        # it (the fingers perpendicular to the handle), next to its centre of mass: it lies level in them. Fingers
        # up is q2 - q3 + q4 = pi/2; kept so, the gripper centre reaches 0.05..0.42 m ahead of the base and
        # 0.22..0.49 m above it. `home`: fingers up, low, where a take starts. `carry`: the same, the hammer above the airframe
        # (folded further the fingers meet the arm's own links, which push them open). `drop`: the gripper tipped forward until the fingers are 15 deg
        # above level: the hammer hangs head down ahead of the airframe, where it is let go.
        # `home` is 0.2 m ahead of the base: there the fingers stay upright over the 8 cm the take rises (further out
        # the arm has to lean back to gain height, and the pads close on the handle tilted).
        home={"arm_link2_pitch_joint": 0.3, "arm_link3_pitch_joint": 0.2, "arm_link4_pitch_joint": 1.4},
        carry={"arm_link2_pitch_joint": 0.3, "arm_link3_pitch_joint": 0.2, "arm_link4_pitch_joint": 1.4},
        # (reaching out: 5 cm ahead of the front rotors' tips, which the hammer otherwise lands on)
        drop={"arm_link2_pitch_joint": -0.3, "arm_link3_pitch_joint": -0.3, "arm_link4_pitch_joint": 0.26},
        start_back=0.10, retreat=0.08, spread=(0.02, 0.02, 0.01), depth_max={"wrist": 0.5, "base": 1.0},
        # Wrist: on the palm side of the fingers, looking along them (up at the handle in a take, forward and down
        # at the tote in a drop). Base: on the airframe behind and beside the arm's root, looking forward and
        # slightly up at where the gripper works above and ahead of the airframe.
        cameras={"wrist": ("link", (0.011, 0.07, 0.06), (0.011, -0.032, -0.15), (0.0, 1.0, 0.0)),
                 "base": ("base", (-0.20, 0.25, 0.40), (0.30, 0.0, 0.33), (0.0, 0.0, 1.0))},
        park=((3.0, 0.0, 1.2), math.pi)),
}
SKILL_ROBOT = {"soarm100_grasp_hammer": "donor", "arm2_grasp_hammer": "receiver", "soarm100_release": "donor", "gripper_release": "receiver"}
TABLE_Y, TABLE_Z, TABLE_SIZE, TABLE_LEG = 1.10, 0.45, (1.20, 0.60, 0.04), 0.06  # environments/collaborative/aerial_handover.py
# Grasp sites on the handle, hammer frame (handle along x, head from -0.105 at -x, free end at +0.106, centre of mass at +0.003).
# The donor's jaw (48 mm wide) next to the head, where the handle is 3 mm clear of the table and the finger tips get
# under it; at -0.045 they do not (4/30 scripted picks).
DONOR_SITE = (-0.070, 0.00025, 0.0)
# FRICTION GRASP. Measured with the hammer put in each gripper, gravity on, the base shaken +-6 cm at 1 Hz
# (2026-11): the donor's jaw at -0.070 holds it (4 mm, 4 deg of slip); the receiver holds it when the handle's
# free end lies between its 11 cm fingers over their whole length, the gripper centre 5 mm beyond the end
# (3 mm, 2 deg). With the centre on the handle (0.055, as the attached grasp had it) the end is inside the palm.
# In the task the fingers' slide rails (just behind the gripper centre) then close on the knob at the handle's end
# whenever the gripper is a few mm short, and push the hammer out of the donor's jaw: the centre 19 mm beyond the end.
# (That was the gripper parallel to the handle, taking its end. It held only the knob there and the hammer hung
# from it like a pendulum.) Now the fingers cross the handle from below, 5 mm from the centre of mass, 25 mm
# clear of the donor's jaw.
RECEIVER_SITE = (0.008, 0.00025, 0.0)
GRIP_REACH = 0.05  # m: the hammer is in a gripper that is not open and whose centre is this close to its site
EXCHANGE = (0.0, 0.0, 1.35)  # where the donor holds the hammer out
# Where the receiver lets the hammer go: its gripper centre (tipped forward into the `drop` posture, the hammer
# hanging head down from it) this far above the centre of the tote's rim and this far beyond it, along its heading.
# The height is what keeps the airframe (0.72 m across, 5 cm deep below the base, the gripper 0.24 m above it)
# 10 cm above the rim it overlaps. The hammer lands on its head and falls over back towards the receiver.
DROP_HEIGHT, DROP_LEAD = 0.42, 0.02
GRASP_TOL = 0.015  # m, gripper centre to grasp site when the gripper has closed
LIFT = 0.05  # m: how far the donor lifts the hammer, and backs off after releasing it
# Per robot (ROBOT): start_back, home-posture gripper centre to the grasp site when a grasp starts, give or take
# `spread` (x y z); retreat, the pregrasp distance.
DT, RECORD_EVERY = 0.01, 4
DRONE_STATE_NAMES = ("drone_dx", "drone_dy", "drone_dz", "drone_dyaw", "drone_vx", "drone_vy", "drone_vz", "drone_wz")


def camera_quat(cfg: dict, name: str) -> np.ndarray:
    """Orientation (wxyz) of robot `cfg`'s camera `name` in its parent's frame."""
    c = cfg["cameras"][name][1:]
    quat = look_at(*c) if len(c) == 3 else np.asarray(c[1], float)
    roll = math.radians(cfg.get("camera_roll", {}).get(name, 0.0))  # about the optical axis
    w, x, y, z = quat  # quat * Rz(roll): a positive roll turns the picture clockwise
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    quat = np.array([w * cr - z * sr, x * cr + y * sr, y * cr - x * sr, z * cr + w * sr])
    tilt = math.radians(cfg.get("camera_tilt", {}).get(name, 0.0))  # then about the picture's horizontal axis
    w, x, y, z = quat  # quat * Rx(tilt): positive looks further up the picture
    ct, st = math.cos(tilt / 2), math.sin(tilt / 2)
    return np.array([w * ct - x * st, x * ct + w * st, y * ct + z * st, z * ct - y * st])
