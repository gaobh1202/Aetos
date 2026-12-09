"""The robots of AerialCabinetGrasp in the arm-skill scripts (run_cabinet_program.py): where each gripper's centre is,
which joints its arm policy drives, how it closes, its drives, its cameras and its flight policy. Importable before
Isaac Sim starts.

Per robot:
  link / point     the gripper centre: a point on a link
  arm              the arm's joints
  gripper          the finger joints; ONE number drives them all and one number reports them (their mean)
  open, close      that number with the gripper open, and the command that squeezes what the skill grasps
  held             (lo, hi): the fingers have stalled on the thing when their mean is in this range
  ready            the arm's working posture (arm joints)
  gains            what replaces the USD's drive gains (see each); effort limits are the USD's own
  depth_max        per camera: the range mapped to 0..255 in its depth image, m
"""
import math

import numpy as np

SKILLS = ("grasp_handle", "pick_button")
TASKS = {
    "grasp_handle": "Reach forward, put the fingers around the door handle and close them on it.",
    "pick_button": "Centre the gripper over the button and close the fingers on its cap.",
}
DT, RECORD_EVERY = 0.004 * 4, None  # control step; the arm policies run every 40 ms of simulated time
DRONE_STATE_NAMES = ("drone_dx", "drone_dy", "drone_dz", "drone_dyaw", "drone_vx", "drone_vy", "drone_vz", "drone_wz")

# -- fahexa750 arm: planar 3R + wrist roll, in base_link's x-z plane (data/arm_kinematics/fahexa750_gripper.npz) ----
HEXA_SHOULDER = np.array([0.088, 0.0647])         # arm_link1_pitch_link, in base_link (x, z)
HEXA_UPPER = np.array([-0.3795, 0.059])           # link1 -> link2
HEXA_FOREARM = 0.4475                             # link2 -> link3, along link2's x
HEXA_WRIST = 0.071                                # link3 -> ee_link, along link3's x
HEXA_GRASP_X = 0.158                              # the grasp point on ee_link's x: between the fingers (0.074..0.194 m)
HEXA_Q1_RANGE = (-0.4, 3.0)
BAR_HALF_M = 0.023                                # the handle bar is 46 mm across (cabinet at scale 2)


def hexa_arm_posture(forward: float, up: float) -> np.ndarray:
    """Joint angles (pitch1, pitch2, pitch3, roll) that put the grasp point `forward` ahead of base_link and `up`
    above it with the gripper level (link3's pitch q1 - q2 + q3 = 0); elbow up."""
    wrist = np.array([forward - HEXA_WRIST - HEXA_GRASP_X, up]) - HEXA_SHOULDER

    def elbow(q1):
        c, s = math.cos(q1), math.sin(q1)
        return np.array([HEXA_UPPER[0] * c + HEXA_UPPER[1] * s, -HEXA_UPPER[0] * s + HEXA_UPPER[1] * c])

    def gap(q1):
        return np.linalg.norm(wrist - elbow(q1)) - HEXA_FOREARM

    grid = np.linspace(HEXA_Q1_RANGE[0], HEXA_Q1_RANGE[1], 600)
    values = np.array([gap(q) for q in grid])
    best = None
    for k in np.nonzero(np.sign(values[:-1]) != np.sign(values[1:]))[0]:
        lo, hi = grid[k], grid[k + 1]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.sign(gap(mid)) == np.sign(gap(lo)) else (lo, mid)
        q1 = 0.5 * (lo + hi)
        d = wrist - elbow(q1)
        pitch2 = math.atan2(-d[1], d[0])
        if best is None or elbow(q1)[1] > best[0]:
            best = (elbow(q1)[1], np.array([q1, q1 - pitch2, -pitch2, 0.0]))
    if best is None:
        raise ValueError(f"fahexa750 arm cannot reach {forward:.3f} m forward, {up:.3f} m up")
    return best[1]


# -- hummingbird340 arm: planar 2R hanging down, in base_link's x-z plane -------------------------------------
# (data/arm_kinematics/hummingbird340_2dof_gripper.npz): R1 swings a 0.09 m link about the shoulder, R2 the tool on
# its end; the tool points down when R1 + R2 = 0, so (R1, -R1) moves the upright tool 0.09 sin(R1) along x.
TOOL_LINK1_M = 0.09

ROBOTS = {
    "fahexa750_gripper": dict(
        link="ee_link", point=(HEXA_GRASP_X, 0.0, 0.0),
        arm=["arm_link1_pitch_joint", "arm_link2_pitch_joint", "arm_link3_pitch_joint", "arm_link4_roll_joint"],
        gripper=["arm_lfinger_joint", "arm_rfinger_joint"],
        # Each finger's travel from the centre line, m. Open: all the way, 90 mm between the pads -- the fingertips carry
        # wedges that point inwards, and at 70 mm those met the front of the 46 mm bar. Close: 6 mm past the bar's face.
        open=0.045, close=BAR_HALF_M - 0.006, held=(BAR_HALF_M - 0.004, BAR_HALF_M + 0.003),
        ready=hexa_arm_posture(0.75, 0.25),
        # The USD drives every joint of this arm, fingers included, with the same placeholder (kp 100, kd 1): for a
        # finger that is 100 N/m, 0.6 N on the bar at this squeeze. ASSUMED instead: 2000 N/m, which reaches the
        # USD's own 10 N force limit at 5 mm and stays there. The arm joints keep the USD's gains and limits.
        gains={"arm_lfinger_joint": (2000.0, 40.0), "arm_rfinger_joint": (2000.0, 40.0)},
        depth_max={"wrist": 1.0, "base": 2.0},
        drone_policy="outputs/fahexa750_gripper_AerialWaypointTrack/wm_noarm/actor.pt"),
    "hummingbird340_2dof_gripper": dict(
        # On the tool axis, where the fingertips are when the blades stand on the cap: each blade is a straight edge
        # 63.6 mm long from its pivot (15.8 mm off the axis, z = 0.0475), splayed 30 deg at angle 0, so on the cap's
        # 21 mm radius it is 4.7 deg off vertical and its tip is at z = 0.111. The button is a mushroom: a cap 42 mm
        # across whose straight side is 6 mm high, on a thinner neck. With the centre 21 mm short of this, as first
        # tried, the tips closed on the neck and the blades' sides on the cap's edge; 5 mm short, the blades stood on
        # the cap's lower rim, 5 mm of tip below it. Both times the button was squeezed out sideways.
        link="Housing", point=(0.0, 0.0, 0.111),
        arm=["R1", "R2"], gripper=["finger_1", "finger_2", "finger_3"],
        # Finger angle, rad: the tips stand on the cap's 21 mm radius at 0.44. Close: 0.03 past that.
        open=0.0, close=0.47, held=(0.38, 0.47),
        # The USD drives the fingers with kp 687.5 N m/rad (kd 20.6) under a 1.2 N m limit: any command past contact
        # is the full 1.2 N m, 19 N per fingertip, 57 N on a 34 g button -- and at every grasp height tried (60..72 mm
        # up the button) the button was thrown out of the closing fingers within 0.1 s of contact. ASSUMED instead: a
        # compliant drive, 8 N m/rad, so that the 0.03 rad past contact is 0.24 N m, about 4 N per fingertip (the
        # button needs 0.4 N each to hang by friction 0.3). The USD's torque limit stays.
        ready=np.zeros(2), gains={"finger_1": (8.0, 0.4), "finger_2": (8.0, 0.4), "finger_3": (8.0, 0.4)},
        depth_max={"wrist": 0.5, "base": 1.0},
        drone_policy="outputs/hummingbird340_2dof_gripper_AerialWaypointTrack/wm_noarm/actor.pt"),
}
