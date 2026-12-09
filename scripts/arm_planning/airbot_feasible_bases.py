"""Feasible drone-base poses for amov950_airbot_bottom grasping the carry-box handle.

The AIRBOT Play counterpart of choose_so101_default_pose.py + feasible_base_set.py, without cuRobo:
the arm has an analytic inverse (arm_kinematics.ArmKinematics) and collisions are checked in MuJoCo
on the robot's own model plus the landing gear, the box, its handle and the table.

Handle frame: origin at the bar centre, box axes (x towards the box centre, bar along y, z up).
Gripper-centre frame: the point between the finger pads on ``link6``, z along the fingers,
y the closing direction, x along the bar.

Step 1 (``--nominal``): scan base positions in the vertical plane through the handle, pick the one
furthest from any ungraspable position, and take as default posture the grasp held back along the
fingers. Step 2: sample base poses about the nominal one and keep those that pass, in order:

1. drone influence -- rotor discs and landing gear stay ``--clearance`` from the box, the bar and the
   table, and the drone sits diagonally above the handle (elevation within ``--elevation``);
2. reach -- a grasp posture exists (the bar is a cylinder: the approach angle about it is free, and
   the grasp may slide ``--bar-slide`` along it), with a pregrasp on the same arm branch, and the
   arm moves default -> pregrasp -> grasp without touching anything;
3. comfort -- at the grasp every joint is at least ``--limit-margin`` from its limits.

    python scripts/arm_planning/airbot_feasible_bases.py --nominal      # writes airbot_default_pose.npz
    python scripts/arm_planning/airbot_feasible_bases.py --num 5000     # writes airbot_feasible_bases.npz

Needs mujoco, numpy, scipy (the Isaac venv has them). Same file layout as so101_feasible_bases.npz.
"""
import argparse
import os.path as osp
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from arm_kinematics import ARMS, MJCF_DIR, ArmKinematics

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
DATA = osp.join(ROOT, "aetos_multiam", "data", "aerial_transport")
PRESET = "amov950_airbot_bottom"
GRASP_POINT = (0.0, 0.0, 0.005)  # centre of the finger pads, on link6 (= collect_arm_grasp_demo.py, arm_mocap_control.py)
RETREAT = 0.10  # m: pregrasp distance back along the fingers
FINGER_OPEN = 0.04  # m, each finger

# The scene in the handle frame (CarryBox, collect_arm_grasp_demo.py's table).
BOX_HALF, BOX_IN_HANDLE = (0.45, 0.20, 0.11), (0.42, 0.0, -0.23)
BAR_RADIUS, BAR_HALF = 0.015, 0.13
POST_RADIUS, POST_HALF, POST_Y = 0.012, 0.06, 0.11
TABLE_HALF, TABLE_IN_HANDLE = (0.70, 0.45, 0.02), (0.42, 0.0, -0.36)
# Landing gear, measured from the drone mesh in the base_link frame: two skids along x at y = +-0.28,
# 0.40-0.48 m below the base, each on two legs from the body.
SKID_HALF, SKID_Y, SKID_Z = (0.26, 0.02, 0.04), 0.28, -0.44
LEGS = [((sx * 0.13, sy * 0.16, -0.12), (sx * 0.20, sy * 0.28, -0.42)) for sx in (1, -1) for sy in (1, -1)]


def T(pos=(0, 0, 0), rot=None):
    m = np.eye(4)
    m[:3, 3] = pos
    if rot is not None:
        m[:3, :3] = rot
    return m


def inv(m):
    out = np.eye(4)
    out[:3, :3] = m[:3, :3].T
    out[:3, 3] = -m[:3, :3].T @ m[:3, 3]
    return out


def grasp_in_handle(alpha_deg, slide=0.0, flip=False):
    """Gripper-centre pose on the bar: fingers pointing in towards the box and down by ``alpha``."""
    a = np.radians(alpha_deg)
    z = np.array([np.cos(a), 0.0, -np.sin(a)])
    x = np.array([0.0, -1.0 if flip else 1.0, 0.0])
    return T((0.0, slide, 0.0), np.stack([x, np.cross(z, x), z], 1))


class Planner:
    """The robot's MuJoCo model with the landing gear and the scene added, for IK and contact checks."""

    def __init__(self, margin=0.01):
        cfg = ARMS[PRESET]
        spec = mujoco.MjSpec.from_file(osp.join(MJCF_DIR, cfg["mjcf"]))
        drone = spec.body(cfg["base"])
        for sy in (1, -1):
            drone.add_geom(name=f"skid{sy}", type=mujoco.mjtGeom.mjGEOM_BOX, size=SKID_HALF, pos=(0.0, sy * SKID_Y, SKID_Z))
        for i, (a, b) in enumerate(LEGS):
            drone.add_geom(name=f"leg{i}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(0.02, 0, 0), fromto=(*a, *b))
        scene = spec.worldbody.add_body(name="scene", mocap=True)
        scene.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=BOX_HALF, pos=BOX_IN_HANDLE)
        scene.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=TABLE_HALF, pos=TABLE_IN_HANDLE)
        scene.add_geom(name="bar", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(BAR_RADIUS, BAR_HALF, 0),
                       quat=(0.7071068, -0.7071068, 0.0, 0.0))
        for sy in (1, -1):
            scene.add_geom(name=f"post{sy}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(POST_RADIUS, POST_HALF, 0),
                           pos=(0.0, sy * POST_Y, -POST_HALF))
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.kin = ArmKinematics(PRESET)  # IK on the unmodified model (same joints)
        self.adr = np.array([m.joint(j).qposadr[0] for j in cfg["joints"]])
        self.fingers = [(m.joint(j).qposadr[0], m.joint(j).range) for j in ("endleft", "endright")]
        self.base = m.body(cfg["base"]).id
        self.scene_mocap = m.body("scene").mocapid[0]
        name = lambda g: m.geom(g).name or f"{m.body(m.geom_bodyid[g]).name}#{g}"
        self.geom_name = [name(g) for g in range(m.ngeom)]
        self.scene_geoms = {m.geom(n).id for n in ("box", "table", "bar", "post1", "post-1")}
        self.gear_geoms = {m.geom(n).id for n in ("skid1", "skid-1", "leg0", "leg1", "leg2", "leg3")}
        self.rotor_geoms = {g for g in range(m.ngeom) if self.geom_name[g].startswith("thruster")}
        self.arm_bodies = {m.body(b).id for b in ("link1", "link2", "link3", "link4", "link5", "link6", "left", "right")}
        self.finger_bodies = {m.body("left").id, m.body("right").id}
        self.bar = m.geom("bar").id
        for g in self.scene_geoms | self.gear_geoms:  # everything that can touch something it should not
            m.geom_contype[g] = m.geom_conaffinity[g] = 1
        m.geom_margin[:] = margin / 2  # contacts are reported once two geoms are within ``margin``
        mujoco.mj_forward(m, self.d)
        self.T_world_base0 = self._pose(self.base)

    def _pose(self, body):
        return T(self.d.xpos[body], self.d.xmat[body].reshape(3, 3))

    def place(self, drone_in_handle):
        """Put the scene where it is as seen from the drone (the drone stays at the model's origin)."""
        h = self.T_world_base0 @ inv(drone_in_handle)
        self.d.mocap_pos[self.scene_mocap] = h[:3, 3]
        self.d.mocap_quat[self.scene_mocap] = np.roll(R.from_matrix(h[:3, :3]).as_quat(), 1)

    def contacts(self, q, at_grasp=False, arm_only=True):
        """Names of the geom pairs touching at arm posture ``q`` (gripper open), beyond the allowed ones:
        the two fingers against each other, and at the grasp the fingers around the bar."""
        m, d = self.m, self.d
        d.qpos[:] = m.qpos0
        d.qpos[self.adr] = q
        for (adr, rng), sign in zip(self.fingers, (1, -1)):
            d.qpos[adr] = rng[0] if abs(rng[0]) > abs(rng[1]) else rng[1]
        mujoco.mj_forward(m, d)
        out = []
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if {b1, b2} == self.finger_bodies:
                continue
            arm = b1 in self.arm_bodies or b2 in self.arm_bodies
            if arm_only and not arm:
                continue
            if b1 in self.arm_bodies and b2 in self.arm_bodies:
                continue  # the arm's own boxes overlap at the joints
            if at_grasp and self.bar in (c.geom1, c.geom2) and (b1 in self.finger_bodies or b2 in self.finger_bodies):
                continue
            out.append((self.geom_name[c.geom1], self.geom_name[c.geom2]))
        return out

    def drone_clearance(self, drone_in_handle, clearance):
        """True if the rotor discs and the landing gear are ``clearance`` away from the scene."""
        m, d = self.m, self.d
        self.place(drone_in_handle)
        d.qpos[:] = m.qpos0
        mujoco.mj_kinematics(m, d)
        fromto = np.zeros(6)
        for g in self.rotor_geoms | self.gear_geoms:
            for s in self.scene_geoms:
                if mujoco.mj_geomDistance(m, d, g, s, clearance, fromto) < clearance:
                    return False
        return True

    def link6_target(self, drone_in_handle, grasp):
        """link6 pose in the drone base frame that puts the gripper centre at ``grasp`` (handle frame)."""
        return inv(drone_in_handle) @ grasp @ T([-v for v in GRASP_POINT])

    def margin_deg(self, q):
        lim = self.kin.limits
        return float(np.degrees(np.minimum(q - lim[:, 0], lim[:, 1] - q).min()))

    def path_free(self, qa, qb, n, end_at_grasp=False):
        for i, u in enumerate(np.linspace(0, 1, n + 1)[1:]):
            if self.contacts(qa + u * (qb - qa), at_grasp=end_at_grasp and u > 0.5):
                return False
        return True

    def plan(self, drone_in_handle, q_default=None, alphas=(30, 40, 50, 60, 70, 80, 90), slide=0.0, limit_margin=6.0):
        """Best grasp from this base: dict(q_grasp, q_pre, grasp, margin, alpha) or a reason string.

        Candidates: every approach angle about the bar, both ways round of the gripper, every arm
        branch. Kept: joints clear of their limits, pregrasp on the same branch, no contact at the
        pregrasp, on the way in, or (with ``q_default``) on the way from the default posture.
        Chosen: the least joint travel from the default posture, or else the largest limit margin.
        """
        self.place(drone_in_handle)
        best, seen = None, "reach"
        for alpha in alphas:
            for flip in (False, True):
                g = grasp_in_handle(alpha, slide, flip)
                for q in self.kin.ik(self.link6_target(drone_in_handle, g), q0=q_default, restarts=0):
                    mg = self.margin_deg(q)
                    if mg < limit_margin:
                        seen = "limit" if seen == "reach" else seen
                        continue
                    pre = self.kin.ik(self.link6_target(drone_in_handle, g @ T((0, 0, -RETREAT))), q0=q, restarts=0)
                    if not pre or np.abs(pre[0] - q).max() > 0.8 or self.margin_deg(pre[0]) < 0:
                        continue
                    seen = "collision"
                    if self.contacts(pre[0]) or self.contacts(q, at_grasp=True) or not self.path_free(pre[0], q, 6, True):
                        continue
                    if q_default is not None and not self.path_free(q_default, pre[0], 16):
                        continue
                    cost = np.abs(pre[0] - q_default).max() if q_default is not None else -mg
                    if best is None or cost < best["cost"]:
                        best = dict(q_grasp=q, q_pre=pre[0], grasp=g, margin=mg, alpha=alpha, cost=cost)
        return best if best is not None else seen


def choose_nominal(args):
    pl = Planner()
    xs, zs = np.arange(0.30, 1.001, 0.05), np.arange(0.20, 1.001, 0.05)  # base behind / above the bar, m
    ok = np.zeros((len(xs), len(zs)), bool)
    res = {}
    for i, x in enumerate(xs):
        for j, z in enumerate(zs):
            base = T((-x, 0.0, z))
            e = np.degrees(np.arctan2(z, x))
            if not args.elevation[0] <= e <= args.elevation[1] or not pl.drone_clearance(base, args.clearance):
                continue
            r = pl.plan(base, limit_margin=args.nominal_margin)
            if isinstance(r, dict):
                ok[i, j], res[i, j] = True, r
    print("graspable base positions (rows: metres behind the bar; columns: metres above it, "
          f"{zs[0]:.2f}..{zs[-1]:.2f})")
    for i in range(len(xs)):
        print(f"  {xs[i]:.2f}  " + "".join("#" if o else "." for o in ok[i]))
    assert ok.any(), "nothing graspable"
    bad = np.argwhere(~np.pad(ok, 1))
    dist = np.zeros(ok.shape)
    for i, j in np.argwhere(ok):
        dist[i, j] = np.min(np.hypot(*(bad - [i + 1, j + 1]).T)) * 0.05
    i, j = np.unravel_index(np.argmax(dist), dist.shape)
    base, r = T((-xs[i], 0.0, zs[j])), res[i, j]
    # Default posture: the same grasp held back along the fingers, on the same arm branch, as far as
    # the joints stay clear of their limits (held back further, the arm folds up against them).
    pl.place(base)
    q_default = None
    for back in np.arange(args.retreat, 0.049, -0.02):
        sol = pl.kin.ik(pl.link6_target(base, r["grasp"] @ T((0, 0, -back))), q0=r["q_grasp"], restarts=0)
        if (sol and np.abs(sol[0] - r["q_grasp"]).max() < 1.5 and pl.margin_deg(sol[0]) >= args.nominal_margin
                and not pl.contacts(sol[0]) and pl.path_free(sol[0], r["q_pre"], 16)):
            q_default = sol[0]
            break
    assert q_default is not None, "no default posture; lower --retreat"
    print(f"nominal base: {xs[i]:.2f} m behind the bar, {zs[j]:.2f} m above it ({dist[i, j] * 100:.0f} cm from the nearest "
          f"ungraspable position); approach {r['alpha']} deg below horizontal, limit margin {r['margin']:.0f} deg")
    print("grasp posture   (deg):", np.round(np.degrees(r["q_grasp"]), 1))
    print(f"default posture (deg): {np.round(np.degrees(q_default), 1)}  (gripper held back {back * 100:.0f} cm)")
    out = osp.join(DATA, "airbot_default_pose.npz")
    np.savez(out, drone_in_handle=base, q_default=q_default, q_grasp=r["q_grasp"], grasp_in_handle=r["grasp"],
             alpha_deg=r["alpha"], retreat_m=back, grid_x=xs, grid_z=zs, graspable=ok)
    print("saved", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nominal", action="store_true", help="choose the nominal base and the default posture, then stop")
    p.add_argument("--nominal-margin", type=float, default=15.0, help="deg to the joint limits asked of a nominal grasp")
    p.add_argument("--retreat", type=float, default=0.25, help="m the default posture holds the gripper back from the bar")
    p.add_argument("--num", type=int, default=5000)
    p.add_argument("--pos-range", type=float, nargs=3, default=[0.25, 0.25, 0.25], help="+-m about the nominal base, x y z")
    p.add_argument("--yaw-range", type=float, default=45.0, help="+-deg")
    p.add_argument("--tilt-range", type=float, default=3.0, help="+-deg of roll and pitch (a hovering drone is near level)")
    p.add_argument("--clearance", type=float, default=0.10, help="m between rotor discs / landing gear and the scene")
    p.add_argument("--elevation", type=float, nargs=2, default=[20.0, 80.0], help="deg of the drone above the handle")
    p.add_argument("--bar-slide", type=float, default=0.06, help="m the grasp may sit from the bar centre")
    p.add_argument("--limit-margin", type=float, default=6.0, help="deg to the nearest joint limit at the grasp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=osp.join(DATA, "airbot_feasible_bases.npz"))
    args = p.parse_args()
    if args.nominal:
        return choose_nominal(args)

    nominal = np.load(osp.join(DATA, "airbot_default_pose.npz"))
    drone0, q_default = nominal["drone_in_handle"], nominal["q_default"]
    pl = Planner()
    rng = np.random.default_rng(args.seed)
    bases, why, q_grasp, q_pre, margin, elev, grasps = [], [], [], [], [], [], []
    t0 = time.time()
    for _ in range(args.num):
        xyz = rng.uniform(-1, 1, 3) * args.pos_range
        rpy = np.radians(rng.uniform(-1, 1, 3) * [args.tilt_range, args.tilt_range, args.yaw_range])
        base = drone0.copy()  # offsets along the handle frame's axes, rotation about the drone's own
        base[:3, 3] += xyz
        base[:3, :3] = base[:3, :3] @ R.from_euler("xyz", rpy).as_matrix()
        e = np.degrees(np.arctan2(base[2, 3], np.hypot(base[0, 3], base[1, 3])))
        q, qp, m, g = np.full(6, np.nan), np.full(6, np.nan), np.nan, np.full((4, 4), np.nan)
        if not pl.drone_clearance(base, args.clearance):
            reason = "drone"
        elif not args.elevation[0] <= e <= args.elevation[1]:
            reason = "elevation"
        else:
            # The arm reaches the bar where its own vertical plane crosses it, as far as the posts allow.
            r = pl.plan(base, q_default, slide=float(np.clip(base[1, 3], -args.bar_slide, args.bar_slide)),
                        limit_margin=args.limit_margin)
            if isinstance(r, dict):
                reason, q, qp, m, g = "ok", r["q_grasp"], r["q_pre"], r["margin"], r["grasp"]
            else:
                reason = r
        bases.append(base), why.append(reason), q_grasp.append(q), q_pre.append(qp), margin.append(m), elev.append(e), grasps.append(g)

    bases, why = np.array(bases), np.array(why)
    ok = why == "ok"
    print(f"\n{args.num} bases sampled +-{args.pos_range} m, yaw +-{args.yaw_range} deg about the nominal; {time.time() - t0:.0f} s")
    for w, label in (("drone", f"rotor disc or landing gear within {args.clearance * 100:.0f} cm of the box / bar / table"),
                     ("elevation", f"drone not {args.elevation[0]:.0f}-{args.elevation[1]:.0f} deg above the handle"),
                     ("reach", "arm cannot reach the grasp"),
                     ("limit", f"a joint within {args.limit_margin:.0f} deg of its limit"),
                     ("collision", "arm touches the box, the table or the drone on the way"), ("ok", "feasible")):
        print(f"  {(why == w).sum():5d}  {label}")
    off = bases[:, :3, 3] - drone0[:3, 3]
    yaw = np.degrees([R.from_matrix(drone0[:3, :3].T @ b[:3, :3]).as_euler("xyz")[2] for b in bases])
    print("feasible fraction by offset from the nominal base (handle frame: x towards the box, z up):")
    for name, v, scale, unit in (("x", off[:, 0], 100, "cm"), ("y", off[:, 1], 100, "cm"), ("z", off[:, 2], 100, "cm"), ("yaw", yaw, 1, "deg")):
        edges = np.linspace(v.min(), v.max() + 1e-9, 6)
        print(f"  {name:3s} ({unit})  " + "   ".join(f"{lo * scale:+.0f}..{hi * scale:+.0f}: {ok[(v >= lo) & (v < hi)].mean() * 100:3.0f}%"
                                                      for lo, hi in zip(edges[:-1], edges[1:])))
    np.savez_compressed(
        args.out, drone_in_handle=bases, reason=why, feasible=ok, q_grasp=np.array(q_grasp), q_pre=np.array(q_pre),
        limit_margin_deg=np.array(margin), elevation_deg=np.array(elev), q_default=q_default,
        drone_in_handle_nominal=drone0, grasp_in_handle=nominal["grasp_in_handle"], grasp_in_handle_each=np.array(grasps),
        args=np.str_(str(vars(args))))
    print("saved", args.out)


if __name__ == "__main__":
    main()
