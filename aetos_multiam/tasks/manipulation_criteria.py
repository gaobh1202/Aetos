"""Object-based task predicates and ordered approximate-grasp bookkeeping.

All poses use metres and wxyz quaternions. These pure NumPy functions do not
establish physical friction grasps: the collector records that approximation.
"""
from dataclasses import dataclass, field

import numpy as np


def gear_mesh_phase_delta(medium_yaw,small_yaw):
    """Shortest small-gear turn for the measured Factory 40/20-tooth assets.

    Both authored tip spectra have phase pi. The small gear must therefore
    have a half-tooth (9 degree) offset at zero medium yaw. Angles are radians
    relative to the base frame; this is specific to these measured meshes.
    """
    delta=np.pi/20-2*medium_yaw-small_yaw
    return (delta+np.pi/20)%(2*np.pi/20)-np.pi/20


def quat_apply(quat, points):
    q, v = np.asarray(quat, dtype=float), np.asarray(points, dtype=float)
    with np.errstate(invalid='ignore', divide='ignore'):
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    t = 2. * np.cross(q[..., 1:], v)
    return v + q[..., :1] * t + np.cross(q[..., 1:], t)


def quat_inverse(quat):
    return np.asarray(quat, dtype=float) * np.array([1., -1., -1., -1.])


def insertion_clearance(position, quaternion, mesh_offset, base_position,
                        base_quaternion, scale, radius, velocity, dt):
    """Conservative held-gear clearance over the fixture, through next step.

    Return None outside the fixture's expanded footprint. Bound translation
    and angular sweep rather than assuming a pose write is collision-safe.
    The caller must reject nonpositive clearance BEFORE writing a pose.
    """
    bottom=np.asarray(position)+quat_apply(quaternion,mesh_offset)
    local=quat_apply(quat_inverse(base_quaternion),bottom-np.asarray(base_position))
    up=quat_apply(quat_inverse(base_quaternion),quat_apply(quaternion,[0,0,1]))
    velocity=np.asarray(velocity)
    height=.025*scale+.08  # gear thickness plus its fixed-size grab post
    sweep=float(np.linalg.norm(velocity[:3])*dt +
                np.linalg.norm(velocity[3:])*dt*(np.linalg.norm(mesh_offset)+radius+height))
    if not np.isfinite(np.r_[local,up,sweep]).all(): raise ValueError('nonfinite insertion pose')
    half=np.array([.075,.0375])*scale
    if np.any(np.abs(local[:2])>half+radius+height*np.abs(up[:2])+sweep): return None
    low=local[2]+min(0.,height*up[2])-radius*np.linalg.norm(up[:2])-sweep
    return float(low-.025*scale)


def gear_pair_clearance(position, quaternion, mesh_offset, scale, radius, velocity, dt,
                        other_position, other_quaternion, other_offset, other_radius, other_velocity):
    """Conservative separation above another gear's teeth and grab post.

    Held geometry may not enter the neighboring teeth even when it remains
    above the bare shaft. Only free PhysX bodies may engage those surfaces.
    """
    bottom=np.asarray(position)+quat_apply(quaternion,mesh_offset)
    other_bottom=np.asarray(other_position)+quat_apply(other_quaternion,other_offset)
    inverse=quat_inverse(other_quaternion)
    local=quat_apply(inverse,bottom-other_bottom)
    up=quat_apply(inverse,quat_apply(quaternion,[0,0,1]))
    height=.025*scale+.08
    v=np.asarray(velocity)
    sweep=float(np.linalg.norm(v[:3])*dt+np.linalg.norm(v[3:])*dt*(np.linalg.norm(mesh_offset)+radius+height))
    ov=np.asarray(other_velocity)
    sweep+=float(np.linalg.norm(ov[:3])*dt+
                 np.linalg.norm(ov[3:])*dt*(np.linalg.norm(other_offset)+other_radius+height))
    if not np.isfinite(np.r_[local,up,sweep]).all(): raise ValueError('nonfinite neighbor pose')
    footprint=radius+height*np.linalg.norm(up[:2])+sweep
    low=local[2]+min(0.,height*up[2])-radius*np.linalg.norm(up[:2])-sweep
    distance=np.linalg.norm(local[:2])
    gaps=[float(low-top) for r,top in [(other_radius,.025*scale),(.015,.025*scale+.08)]
          if distance<=footprint+r]
    return min(gaps) if gaps else None


def gear_metrics(position, quaternion, base_position, base_quaternion,
                 mesh_offset, scale, velocity, attached=False):
    """Evaluate the actual gear's bottom centre, including its baked offset.

    At scale 4 the original asset check allows 16 mm radial and -4..16 mm
    vertical error. Tilt uses the up axis; rotation about the shaft is valid.
    A settled endpoint additionally requires <5 cm/s and <0.5 rad/s.
    """
    p, q = np.asarray(position), np.asarray(quaternion)
    centre = p + quat_apply(q, mesh_offset)
    expected = np.asarray(base_position) + quat_apply(base_quaternion, mesh_offset)
    error = quat_apply(quat_inverse(base_quaternion), centre - expected)
    up = quat_apply(quat_inverse(base_quaternion), quat_apply(q, [0., 0., 1.]))
    tilt = float(np.degrees(np.arccos(np.clip(up[2], -1., 1.))))
    vel = np.asarray(velocity, dtype=float)
    result = dict(dxy_m=float(np.linalg.norm(error[:2])), dz_m=float(error[2]),
                  tilt_deg=tilt, linear_speed=float(np.linalg.norm(vel[:3])),
                  angular_speed=float(np.linalg.norm(vel[3:])))
    finite = all(np.isfinite(v) for v in result.values()) and scale > 0
    result['success'] = bool(finite and not attached and
                             result['dxy_m'] < .004 * scale and
                             -.001 * scale <= result['dz_m'] <= .004 * scale and
                             tilt < 10. and result['linear_speed'] < .05 and
                             result['angular_speed'] < .5)
    return result


def containment_metrics(world_corners, tote_position, tote_quaternion,
                        inner_half_xy, bottom_z, top_z, velocity, attached=False, whole=True):
    """Require the complete object's measured bounding box inside the tote, or with
    ``whole=False`` only the box's centre (the object lies in the tote, wherever in it
    and however it leans on a wall).

    Interior dimensions and vertical limits are in the measured tote body
    frame, with an explicit wall margin supplied by the scene. Endpoint
    speed limits are 8 cm/s and 0.5 rad/s. A held object is never finished.
    """
    corners = np.asarray(world_corners, dtype=float)
    if corners.shape != (8, 3):
        raise ValueError('expected all eight object bounding-box corners')
    local = quat_apply(quat_inverse(tote_quaternion), corners - tote_position)
    vel = np.asarray(velocity, dtype=float)
    lo, hi = np.min(local, axis=0), np.max(local, axis=0)
    half = np.asarray(inner_half_xy, dtype=float)
    if whole:
        inside = (np.all(lo[:2] >= -half) and np.all(hi[:2] <= half)
                  and lo[2] >= bottom_z - .005 and hi[2] <= top_z)
    else:
        mid = np.mean(local, axis=0)
        inside = np.all(np.abs(mid[:2]) <= half) and bottom_z - .005 <= mid[2] <= top_z
    result = dict(min_xyz=lo.tolist(), max_xyz=hi.tolist(),
                  linear_speed=float(np.linalg.norm(vel[:3])),
                  angular_speed=float(np.linalg.norm(vel[3:])), inside=bool(inside))
    result['success'] = bool(np.isfinite(local).all() and np.isfinite(vel).all()
                             and inside and not attached and
                             result['linear_speed'] < .08 and result['angular_speed'] < .5)
    return result


@dataclass
class GraspProtocol:
    """Guard ownership changes; completion cannot be inferred from final pose alone."""

    task: str
    grasp_tolerance: float = .025
    lift_height: float = .12
    events: list = field(default_factory=list, init=False)

    def __post_init__(self):
        if self.task not in ('assembly', 'handover'):
            raise ValueError(f'unknown task: {self.task}')
        self.reset()

    def reset(self):
        n = 2 if self.task == 'assembly' else 1
        self.owner = np.full(n, -1, dtype=np.int32)
        self.picked = np.zeros(n, dtype=bool)
        self.lifted = np.zeros(n, dtype=bool)
        self.released = np.zeros(n, dtype=bool)
        self.transferred = False
        self.events = []

    def _object(self, obj):
        if not isinstance(obj, (int, np.integer)) or not 0 <= obj < len(self.owner):
            raise ValueError('invalid object index')

    def _aligned(self, distance, closed):
        if not np.isfinite(distance) or distance < 0 or distance > self.grasp_tolerance or not closed:
            raise ValueError('grasp requires measured alignment and closed gripper')

    def attach(self, obj, agent, distance, closed):
        self._object(obj)
        self._aligned(distance, closed)
        expected = obj if self.task == 'assembly' else 0
        if agent != expected or self.owner[obj] != -1 or self.picked[obj]:
            raise ValueError('invalid initial owner or duplicate pickup')
        self.owner[obj] = agent
        self.picked[obj] = True
        self.events.append(dict(event='attach', object=obj, agent=agent, distance_m=float(distance)))

    def mark_lift(self, obj, height):
        self._object(obj)
        if self.owner[obj] < 0 or not np.isfinite(height) or height < self.lift_height:
            raise ValueError('lift requires attached payload above its pickup height')
        if not self.lifted[obj]:
            self.lifted[obj] = True
            self.events.append(dict(event='lift', object=obj, height_m=float(height)))

    def transfer(self, obj, agent, distance, closed):
        self._object(obj)
        self._aligned(distance, closed)
        if (self.task != 'handover' or self.owner[obj] != 0 or agent != 1
                or not self.lifted[obj] or self.transferred):
            raise ValueError('transfer requires donor pickup/lift and receiver acquisition')
        self.owner[obj] = 1
        self.transferred = True
        self.events.append(dict(event='transfer', object=obj, agent=agent, distance_m=float(distance)))

    def release(self, obj):
        self._object(obj)
        if self.owner[obj] < 0 or not self.lifted[obj]:
            raise ValueError('release requires prior pickup and lift')
        if self.task == 'handover' and (self.owner[obj] != 1 or not self.transferred):
            raise ValueError('handover must be released by the receiver')
        self.events.append(dict(event='release', object=obj, agent=int(self.owner[obj])))
        self.owner[obj] = -1
        self.released[obj] = True

    @property
    def complete(self):
        return bool(self.picked.all() and self.lifted.all() and self.released.all()
                    and np.all(self.owner == -1)
                    and (self.task == 'assembly' or self.transferred))
