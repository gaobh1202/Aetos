"""Bounded virtual grasp wrench; all positions/velocities use world coordinates.

This is a unilateral approximate grasp controller, not a friction grasp or a
closed-chain constraint. The caller must apply the force at the returned COM.
"""
import numpy as np
from .manipulation_criteria import quat_apply

FORCE_LIMIT=2.0
TORQUE_LIMIT=.08


def _limit(value, maximum):
    return value*min(1.,maximum/max(np.linalg.norm(value),1e-12))


def compliant_wrench(position, quaternion, velocity, com_local,
                     target_position, target_quaternion, target_com_velocity, mass):
    values=[]
    for value,width in [(position,3),(quaternion,4),(velocity,6),(com_local,3),
                        (target_position,3),(target_quaternion,4),(target_com_velocity,3)]:
        value=np.asarray(value,dtype=float)
        if value.shape!=(width,) or not np.isfinite(value).all():
            raise ValueError('invalid compliant grasp state')
        values.append(value)
    p,q,v,com,tp,tq,tv=values
    if not np.isfinite(mass) or mass<=0 or min(np.linalg.norm(q),np.linalg.norm(tq))<1e-8:
        raise ValueError('invalid compliant grasp mass or quaternion')
    q=q/np.linalg.norm(q);tq=tq/np.linalg.norm(tq)
    c=p+quat_apply(q,com)
    tc=tp+quat_apply(tq,com)
    # tq * inverse(q), shortest rotation. Linear velocity is COM velocity.
    scalar=tq@q
    vector=-tq[0]*q[1:]+q[0]*tq[1:]-np.cross(tq[1:],q[1:])
    if scalar<0: vector=-vector
    force=_limit(60.*(tc-c)+3.5*(_limit(tv,.3)-v[:3])+[0,0,mass*9.81],FORCE_LIMIT)
    torque=_limit(vector-.015*v[3:],TORQUE_LIMIT)
    return force,torque,c
