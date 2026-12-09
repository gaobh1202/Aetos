"""Simulator-side flight/arm control and pose-continuous approximate carry.

Import only after SimulationApp has started. Carry is kinematic; insertion can
switch to a bounded virtual grasp wrench. Aircraft and free payloads are dynamic.
"""
import json
import math
import time
import faulthandler
from pathlib import Path

import numpy as np
import torch
from omni_drones.utils.torch import euler_to_quaternion, quaternion_to_euler
from aetos_multiam.controllers import make_position_controller, ctbr_from_lee, normalize_ctbr
from aetos_multiam.controllers.arm import EndEffector, pose_error
from aetos_multiam.environments import make
from aetos_multiam.tasks.manipulation_criteria import GraspProtocol, quat_apply, quat_inverse, insertion_clearance, gear_pair_clearance
from aetos_multiam.tasks.compliant_grasp import compliant_wrench
from aetos_multiam.utils import freeze_arm_dynamics


def qmul(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.r_[a[0]*b[0] - a[1:]@b[1:], a[0]*b[1:] + b[0]*a[1:] + np.cross(a[1:], b[1:])]


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10 + u * (-15 + 6*u))


class Agent:
    def __init__(self, rt, index):
        self.rt, self.index = rt, index
        self.am = rt.env.aerial_manipulators[index]
        self.drone, self.view = self.am.drone, self.am.drone._view
        freeze_arm_dynamics(self.am, residual=self.am.cfg.arm_dynamics_residual)
        self.ctrl = make_position_controller(self.drone, 9.81).to(rt.device)
        self.mass0 = float(self.ctrl.mass.data)
        self.payload_mass = 0.
        self.load_fraction = 0.
        self.indices = self.am.teleop_joint_indices
        self.names = self.am.teleop_joint_names
        self.home = np.zeros(len(self.names), dtype=np.float32)
        self.is_iris = 'shoulder_pan' in self.names
        if self.is_iris:
            # Close sideways around vertical posts or a handle on a table;
            # a vertically closing lower finger cannot clear the tabletop.
            self.home[self.names.index('wrist_roll')] = math.pi/2
            if rt.task=='handover' or rt.arch:
                # Mounted wrist_flex axis is -world-Y. A negative quarter
                # turn points the fingers down and leaves the palm above
                # the tabletop, unlike the sideways transport grasp.
                self.home[self.names.index('wrist_flex')] = -math.pi/2
        self.fingers = [j for j, n in enumerate(self.names) if n in
                        ('gripper', 'arm_lfinger_joint', 'arm_rfinger_joint')]
        if not self.fingers:
            raise RuntimeError(f'unsupported gripper: {self.names}')
        self.open_value, self.closed_value = (1.5, .11) if self.is_iris else (0., .042)
        self.grip = self.open_value
        self.home[self.fingers] = self.grip
        self.q_cmd = torch.tensor(self.home[None], device=rt.device)
        limits = self.view.get_dof_limits().reshape(-1, self.view.num_dof, 2)[0][self.indices]
        self.q_cmd = self.q_cmd.clamp(limits[:, 0], limits[:, 1])
        self.limits = limits
        self.home = self.q_cmd[0].cpu().numpy().copy()
        self.view.set_joint_positions(self.q_cmd.reshape(1, 1, -1), joint_indices=self.indices)
        self.view.set_joint_velocities(torch.zeros(1, 1, self.view.num_dof, device=rt.device))
        self.arm_slots = [j for j, n in enumerate(self.names) if j not in self.fingers
                          and n not in self.am.cfg.arm_locked_joints]
        self.arm_indices = self.indices[self.arm_slots]
        link, point = ('gripper', (.0108, -.0004, -.0682)) if self.is_iris else (
            'ee_link', (.0111, -.0321, -.0746))
        # Measured SO101 finger tip is at local z=-0.104425 m. A 95 mm
        # grasp depth leaves 9.4 mm below the TCP, clearing the tabletop
        # when gripping the 28 mm-thick handle at its centre.
        if self.is_iris and (rt.task=='handover' or rt.arch): point=(.0108,-.0004,-.095)
        self.ee = EndEffector(self.view, link, self.arm_indices, point)
        self.lo, self.hi = limits[self.arm_slots, 0], limits[self.arm_slots, 1]
        if self.is_iris:
            idx = self.indices[self.fingers]
            self.view.set_gains(kps=torch.full((1, len(idx)), 10., device=rt.device),
                                kds=torch.full((1, len(idx)), .5, device=rt.device), joint_indices=idx)
        self.sp = self.position.copy()
        self.yaw = float(quaternion_to_euler(self.drone.get_state()[..., 3:7].reshape(1, 4))[0, 2])
        self.sp_velocity = np.zeros(3)
        self.tool_target = None
        self.orientation_target = None
        # --vary-arm: the arm's posture between the precise phases, as an offset from `home` per joint. The three
        # pitch joints' offsets add up to zero in each, so the fingers keep pointing where they point at home.
        self.posture = np.zeros(len(self.names), dtype=np.float32)
        self.posture_name = 'work'
        self.move_offset = None
        self.home_offset = None
        self.home_quat = None
        self.feedback_offset = None
        self.carry_orientation = None
        self.command = np.zeros(4, dtype=np.float32)
        self.motors = np.zeros(self.drone.num_rotors, dtype=np.float32)
        self.rate_sp = torch.zeros(1, 3, device=rt.device)
        self.thrust = torch.zeros(1, 1, device=rt.device)
        original = self.drone.base_link.apply_forces_and_torques_at_pos

        def with_load(forces=None, torques=None, positions=None, is_global=True):
            if forces is not None and self.payload_mass:
                load = torch.tensor([[0., 0., -9.81*self.payload_mass*self.load_fraction]],
                                    device=rt.device, dtype=forces.dtype)
                forces = forces + load
            return original(forces, torques, positions, is_global=is_global)
        self.drone.base_link.apply_forces_and_torques_at_pos = with_load

    @property
    def position(self):
        return self.drone.get_state()[0, 0, :3].cpu().numpy().copy()

    def tool_pose(self):
        p, q = self.ee.pose()
        return p[0].cpu().numpy().copy(), q[0].cpu().numpy().copy()

    def calibrate(self):
        p, q = self.tool_pose()
        self.home_offset, self.home_quat = p-self.position, q
        self.feedback_offset = self.home_offset.copy()
        return dict(agent=self.index, joints=self.names, home=self.home.tolist(),
                    tool_position=p.tolist(), tool_quaternion=q.tolist(),
                    tool_point_local=self.ee.point_local.cpu().tolist(),
                    tool_offset=self.home_offset.tolist(), open=self.open_value, closed=self.closed_value,
                    joint_limits=self.view.get_dof_limits().reshape(-1, self.view.num_dof, 2)[0][self.indices].cpu().tolist())

    def set_posture(self, name):
        offsets = self.rt.POSTURES[name]
        self.posture[:] = 0.
        for joint, value in offsets.items():
            self.posture[self.names.index(joint)] = value
        self.posture_name = name

    def closed(self):
        measured = self.view.get_joint_positions().reshape(-1, self.view.num_dof)[0][self.indices].cpu().numpy()
        tol = .10 if self.is_iris else .004
        return bool(np.all(np.abs(measured[self.fingers] - self.closed_value) < tol))

    def opened(self):
        measured=self.view.get_joint_positions().reshape(-1,self.view.num_dof)[0][self.indices].cpu().numpy()
        return bool(np.all(np.abs(measured[self.fingers]-self.open_value)<(.1 if self.is_iris else .004)))

    def set_tool_target(self, target, precise=False):
        target = np.asarray(target, dtype=float)
        old = self.sp.copy()
        self.sp = target - (self.feedback_offset if precise else self.home_offset if self.move_offset is None else self.move_offset)
        self.sp_velocity = np.clip((self.sp-old)/self.rt.dt, -.7, .7)
        self.tool_target = target if precise else None
        self.orientation_target = (self.carry_orientation if self.carry_orientation is not None
                                   else self.home_quat) if precise else None

    def prepare(self):
        self.load_fraction += np.clip((1. if self.payload_mass else 0.)-self.load_fraction, -.04, .04)
        self.ctrl.mass.data.fill_(self.mass0+self.payload_mass*self.load_fraction)
        state = self.drone.get_state()[..., :13].reshape(1, 13)
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.rt.device)
        if self.tool_target is not None:
            p,q=self.ee.pose()
            measured_offset=p[0].cpu().numpy()-self.position
            # The aircraft supplies translation, as in the transport expert.
            # Do not trade wrist orientation for sub-mm position on a 4-DOF
            # arm: that tilted the carried gear during the first validation.
            self.feedback_offset += .05*(measured_offset-self.feedback_offset)
            self.sp=self.tool_target-self.feedback_offset
        self.rate_sp, self.thrust = ctbr_from_lee(self.ctrl, state, tensor(self.sp[None]),
                                                tensor(self.sp_velocity[None]), tensor([[self.yaw]]),
                                                self.rt.env.rate_controllers[self.index].max_total_thrust)
        self.command = normalize_ctbr(self.rate_sp, self.thrust).reshape(-1).cpu().numpy()
        if self.tool_target is not None:
            p, q = self.ee.pose()
            _,er=pose_error(p,tensor(self.orientation_target[None]),p,q)
            jr=self.ee.jacobian()[:,3:]
            eye=torch.eye(3,device=self.rt.device)[None]
            qd=(jr.transpose(1,2)@torch.linalg.solve(jr@jr.transpose(1,2)+.0025*eye,
                                                   (2.*er).unsqueeze(-1))).squeeze(-1)
            now=self.view.get_joint_positions().reshape(-1,self.view.num_dof)[:,self.arm_indices]
            target=self.q_cmd[:,self.arm_slots]+qd.clamp(-.4,.4)*self.rt.dt
            self.q_cmd[:,self.arm_slots]=target.clamp(now-.1,now+.1).clamp(self.lo,self.hi)
        else:
            target = tensor((self.home+self.posture)[None]).clamp(self.limits[:, 0], self.limits[:, 1])
            self.q_cmd += (target-self.q_cmd).clamp(-.01, .01)
        self.q_cmd[:, self.fingers] = self.grip

    def physics_step(self):
        self.am.hold_joints(self.q_cmd)
        state = self.drone.get_state()[..., :13].reshape(1, 13)
        motors = self.rt.env.rate_controllers[self.index](state, self.rate_sp, self.thrust)
        self.motors = motors.reshape(-1).cpu().numpy()
        self.drone.apply_action(motors.reshape(1, 1, -1))


class DemoRuntime:
    def __init__(self, cfg, app, task, args):
        self.app, self.task, self.args = app, task, args
        self.env = make(cfg.task.name, cfg, headless=not args.gui)
        self.env.reset()
        print(f'[demo] gpu_dynamics={self.env.sim.get_physics_context().is_gpu_dynamics_enabled()}',flush=True)
        self.device = self.env.device
        self.physics_dt = self.env.sim.get_physics_dt()
        self.substeps = int(cfg.sim.substeps)
        self.dt = self.physics_dt*self.substeps
        self.protocol = GraspProtocol(task)
        from aetos_multiam.objects.factory_gear import FactoryGear
        self.arch = task == 'assembly' and FactoryGear.grab_handle == 'arch'
        self.vary_arm = bool(getattr(args, 'vary_arm', False))
        self.alpha_frames = None
        self.frame_count = 0
        self.objects = list(self.env.gears) if task == 'assembly' else [self.env.hammer]
        self.attachments = {}
        self.compliant_objects = set()
        self.payload_wrench = np.zeros((len(self.objects),6))
        self.payload_force_point = np.zeros((len(self.objects),3))
        self.payload_target_pose = np.zeros((len(self.objects),7))
        self.minimum_insertion_clearance = [None,None]
        self.agents = [Agent(self, i) for i in range(2)]
        self.step = 0
        self.phase_names = []
        self.rows = []
        self.frame = 0
        self.vp = None
        self.recording = False
        self.stills = None
        for i, a in enumerate(self.agents):
            # Initialization only, before the first recorded action.
            pos = np.array(self.env._default_spawn_translation(i), dtype=np.float32)
            a.yaw = 0. if i == 0 else math.pi
            a.drone.set_world_poses(torch.tensor(pos[None], device=self.device),
                                   euler_to_quaternion(torch.tensor([[0., 0., a.yaw]], device=self.device)))
            a.drone.set_velocities(torch.zeros(1, 6, device=self.device))
            a.drone.throttle.zero_()
            a.sp = pos.astype(float)
        self.initial_object_positions = [self.object_pose(i)[0] for i in range(len(self.objects))]

    def object_pose(self, i):
        p, q = self.objects[i]._view.get_world_poses()
        return p.reshape(-1, 3)[0].cpu().numpy().copy(), q.reshape(-1, 4)[0].cpu().numpy().copy()

    def set_attachment(self, obj, agent):
        """Compute a new relative transform from current poses; never snap object."""
        p, q = self.object_pose(obj)
        gp, gq = self.agents[agent].tool_pose()
        relative = (quat_apply(quat_inverse(gq), p-gp), qmul(quat_inverse(gq), q))
        self.attachments[obj] = dict(agent=agent, mode=1, relative=relative, previous=p.copy(), previous_quat=q.copy())
        self.agents[agent].carry_orientation = gq.copy()
        self.objects[obj]._view.disable_gravities()
        for a in self.agents:
            a.payload_mass = sum((.05 if self.task == 'assembly' else .6268)
                                 for x in self.attachments.values() if x['agent'] == a.index)

    def start_compliant_insertion(self, obj):
        """Switch above contact to bounded forces, preserving pose and velocity."""
        attachment=self.attachments[obj]
        if self.task!='assembly' or attachment['mode']!=1:
            raise RuntimeError('invalid compliant insertion transition')
        view=self.objects[obj]._view
        attachment['com_local']=view.get_coms()[0].reshape(-1,3)[0].cpu().numpy().copy()
        attachment['mass']=float(view.get_masses().reshape(-1)[0])
        attachment['mode']=2
        view.enable_gravities()
        self.compliant_objects.add(obj)

    def release(self, obj):
        self.protocol.release(obj)
        old=self.attachments.pop(obj)
        self.agents[old['agent']].carry_orientation=None
        self.objects[obj]._view.enable_gravities()
        # Baseline kinematic carry releases from rest. Dynamic insertion
        # preserves measured velocity: no stopping impulse at detachment.
        if old['mode']==1:
            self.objects[obj]._view.set_velocities(torch.zeros(1, 6, device=self.device))
        for a in self.agents:
            a.payload_mass = sum((.05 if self.task == 'assembly' else .6268)
                                 for x in self.attachments.values() if x['agent'] == a.index)

    def update_payloads(self):
        self.payload_wrench.fill(0.)
        self.payload_force_point.fill(0.)
        self.payload_target_pose.fill(0.)
        for i, attachment in self.attachments.items():
            gp, gq = self.agents[attachment['agent']].tool_pose()
            rp, rq = attachment['relative']
            p, q = gp+quat_apply(gq, rp), qmul(gq, rq)
            self.payload_target_pose[i]=np.r_[p,q]
            if attachment['mode']==2:
                view=self.objects[i]._view
                actual_p,actual_q=self.object_pose(i)
                target_com=p+quat_apply(q,attachment['com_local'])
                target_velocity=(target_com-attachment.get('target_com',target_com))/self.physics_dt
                force,torque,com=compliant_wrench(actual_p,actual_q,
                    view.get_velocities().reshape(-1,6)[0].cpu().numpy(),
                    attachment['com_local'],p,q,target_velocity,attachment['mass'])
                tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=self.device)
                view.apply_forces_and_torques_at_pos(tensor(force[None]),tensor(torque[None]),
                                                     positions=tensor(com[None]),is_global=True)
                attachment['target_com']=target_com.copy()
                self.payload_wrench[i]=np.r_[force,torque]
                self.payload_force_point[i]=com
                continue
            dq = qmul(q,quat_inverse(attachment['previous_quat']))
            dq = dq/np.linalg.norm(dq)
            if dq[0] < 0: dq = -dq
            sine = np.linalg.norm(dq[1:])
            angular = dq[1:]*(2*np.arctan2(sine,dq[0])/max(sine,1e-12))/self.physics_dt
            velocity = np.r_[(p-attachment['previous'])/self.physics_dt, angular]
            if self.task == 'assembly':
                bp,bq=self.env.gear_base.get_world_pose()
                gear=self.objects[i]
                radius=(.042 if gear.size=='medium' else .022)*self.env.gear_scale/2
                gap=insertion_clearance(p,q,gear.mesh_offset,
                        bp.reshape(-1,3)[0].cpu().numpy(),bq.reshape(-1,4)[0].cpu().numpy(),
                        self.env.gear_scale,radius,velocity,self.physics_dt)
                gaps=[] if gap is None else [gap]
                for j,other in enumerate(self.objects):
                    if j==i: continue
                    op,oq=self.object_pose(j)
                    other_radius=(.042 if other.size=='medium' else .022)*self.env.gear_scale/2
                    other_velocity=other._view.get_velocities().reshape(-1,6)[0].cpu().numpy()
                    neighbor=gear_pair_clearance(p,q,gear.mesh_offset,self.env.gear_scale,radius,
                            velocity,self.physics_dt,op,oq,other.mesh_offset,other_radius,other_velocity)
                    if neighbor is not None: gaps.append(neighbor)
                gap=min(gaps) if gaps else None
                if gap is not None:
                    old=self.minimum_insertion_clearance[i]
                    self.minimum_insertion_clearance[i]=gap if old is None else min(old,gap)
                    if gap < .001:
                        raise RuntimeError(f'gear{i}: rejected held pose crossing fixture/neighbor clearance ({gap:.6f} m)')
            view = self.objects[i]._view
            view.set_world_poses(torch.tensor(p[None], dtype=torch.float32, device=self.device),
                                 torch.tensor(q[None], dtype=torch.float32, device=self.device))
            view.set_velocities(torch.tensor(velocity[None], dtype=torch.float32, device=self.device))
            attachment['previous'] = p.copy()
            attachment['previous_quat'] = q.copy()

    def tick(self, phase):
        # A normal control interval is well below a second. If a native
        # simulator call stalls, retain the Python call site in the log.
        faulthandler.dump_traceback_later(90,repeat=True)
        if phase not in self.phase_names:
            self.phase_names.append(phase)
            print(f'[demo] phase={phase} t={self.step*self.dt:.3f}', flush=True)
            if self.stills is not None: self.stills.phase_started(phase)
        if self.stills is not None: self.stills.poll()
        for a in self.agents:
            a.prepare()
        row = dict(t=self.step*self.dt, phase=self.phase_names.index(phase), owner=self.protocol.owner.copy(),
                   object_pose=np.array([np.concatenate(self.object_pose(i)) for i in range(len(self.objects))]),
                   object_velocity=np.array([o._view.get_velocities().reshape(-1, 6)[0].cpu().numpy() for o in self.objects]))
        row['payload_mode']=np.array([self.attachments[i]['mode'] if i in self.attachments else 0
                                      for i in range(len(self.objects))],dtype=np.int8)
        fixture=self.env.gear_base if self.task=='assembly' else self.env.tote
        fp,fq=fixture.get_world_pose()
        row['fixture_pose']=np.concatenate([fp.reshape(-1,3)[0].cpu().numpy(),fq.reshape(-1,4)[0].cpu().numpy()])
        for i, a in enumerate(self.agents):
            state = a.drone.get_state()[0, 0].cpu().numpy().copy()
            for name, value in dict(drone_state=state, action=a.command.copy(), arm_target=a.q_cmd[0].cpu().numpy().copy(),
                                    arm_q=a.view.get_joint_positions().reshape(-1, a.view.num_dof)[0][a.indices].cpu().numpy().copy(),
                                    arm_dq=a.view.get_joint_velocities().reshape(-1, a.view.num_dof)[0][a.indices].cpu().numpy().copy(),
                                    tool_pose=np.concatenate(a.tool_pose()), setpoint=a.sp.copy(),
                                    payload_mass=a.payload_mass*a.load_fraction).items():
                row[f'a{i}_{name}'] = value
        row['payload_wrench']=np.zeros((self.substeps,len(self.objects),6))
        row['payload_force_point']=np.zeros((self.substeps,len(self.objects),3))
        row['payload_target_pose']=np.zeros((self.substeps,len(self.objects),7))
        row['completed_substeps']=0
        if self.recording:
            self.rows.append(row)
        for substep in range(self.substeps):
            self.update_payloads()
            row['payload_wrench'][substep]=self.payload_wrench
            row['payload_force_point'][substep]=self.payload_force_point
            row['payload_target_pose'][substep]=self.payload_target_pose
            for a in self.agents:
                a.physics_step()
            self.env.sim.step(render=False)
            row['completed_substeps']=substep+1
        self.step += 1
        if self.recording and self.step % 250 == 0:
            print(f'[demo] progress t={self.step*self.dt:.2f} phase={phase} '
                  f'positions={[a.position.round(3).tolist() for a in self.agents]}',flush=True)
        for a in self.agents:
            st = a.drone.get_state()[0, 0].cpu().numpy()
            if not np.isfinite(st).all() or st[2] < .18 or quat_apply(st[3:7], [0, 0, 1])[2] < .5:
                raise RuntimeError(f'agent{a.index}_crashed')
        if np.linalg.norm(self.agents[0].position-self.agents[1].position) < .50:
            raise RuntimeError('unsafe_drone_separation')
        if self.alpha_frames is not None:
            if self.step % max(1, round(self.args.frames_every/self.dt)) == 0: self.capture_frame()
        elif self.vp is not None and self.step % self.args.video_every == 0:
            from omni.kit.viewport.utility import capture_viewport_to_file
            for _ in range(4): self.env.sim.render()
            capture_viewport_to_file(self.vp, str(self.frames_dir/f'{self.frame:05d}.png'))
            self.env.sim.render()
            self.frame += 1

    # Arm postures of the SO-ARM (offsets from the working posture, fingers down): folded back for flying alone,
    # raised under the airframe while something is carried. scripts/handover_skill_robots.py: the donor's home, carry.
    POSTURES = dict(work={}, stow=dict(shoulder_lift=-.6, elbow_flex=.6), carry=dict(shoulder_lift=-.3, elbow_flex=-.3, wrist_flex=.6))

    def posture(self, phase, agents, name, seconds=1.6):
        """The arms of `agents` go to posture `name` while every drone holds its place."""
        if not self.vary_arm: return
        for i in agents:
            a = self.agents[i]
            a.set_posture(name)
            a.tool_target = None
        self.hold(phase, seconds)

    def capture_frame(self):
        from omni.kit.viewport.utility import capture_viewport_to_file
        t = self.step*self.dt
        if t < self.args.frames_normal_until:
            for _ in range(4): self.env.sim.render()
            capture_viewport_to_file(self.vp, str(self.frames_dir/f't{t:07.2f}.png'))
            for _ in range(3): self.env.sim.render()
        else:
            self.alpha_frames.capture(f't{t:07.2f}')
        self.frame_count += 1

    def hold(self, phase, seconds):
        for a in self.agents: a.sp_velocity[:] = 0.
        for _ in range(max(1, round(seconds/self.dt))): self.tick(phase)

    def move_tool(self, phase, agent, target, seconds, precise=False):
        a = self.agents[agent]
        start = a.tool_pose()[0]
        # in another posture than the calibrated one the tool is elsewhere under the drone: where it is now
        a.move_offset = None if a.posture_name == 'work' else start-a.position
        n = max(1, round(seconds/self.dt))
        for k in range(n):
            goal = np.asarray(target() if callable(target) else target, dtype=float)
            a.set_tool_target(start+smooth((k+1)/n)*(goal-start), precise=precise)
            self.tick(phase)
        a.sp_velocity[:] = 0.

    def initialize(self):
        started=time.monotonic()
        self.hold('warmup', 2.)
        print(f'[demo] warmup_wall_seconds={time.monotonic()-started:.3f}',flush=True)
        self.calibration = [a.calibrate() for a in self.agents]
        print('[demo] CALIBRATION '+json.dumps(self.calibration), flush=True)
        self.initial_object_positions = [self.object_pose(i)[0] for i in range(len(self.objects))]
        self.phase_names, self.rows, self.step = [], [], 0
        self.recording = True
        if self.args.stills:
            from scripts.collab_demo.stills import Stills
            self.stills = Stills(self, self.args.stills)
        if getattr(self.args, 'frames', None):
            # stills of the whole run from one fixed camera every --frames-every s of simulated time: the scene as it
            # is until --frames-normal-until, after that the robots, the gears and their base alone (RGBA)
            import omni.usd
            from omni.kit.viewport.utility import get_active_viewport
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
            from pxr import Gf
            from aetos_multiam.utils.transparent_frames import TransparentFrames
            self.vp = get_active_viewport()
            self.vp.resolution = tuple(self.args.frames_size)
            cs = ViewportCameraState('/OmniverseKit_Persp', self.vp)
            cs.set_position_world(Gf.Vec3d(*self.args.frames_eye), True)
            cs.set_target_world(Gf.Vec3d(*self.args.frames_target), True)
            self.frames_dir = Path(self.args.frames)
            self.frames_dir.mkdir(parents=True, exist_ok=True)
            self.alpha_frames = TransparentFrames(omni.usd.get_context().get_stage(), self.env.sim, self.vp, self.frames_dir,
                                                  [a.view for a in self.agents]+[o._view for o in self.objects], ['gear_base'])
            for _ in range(10): self.env.sim.render()
        elif self.args.video_dir:
            from omni.kit.viewport.utility import get_active_viewport
            from omni.kit.viewport.utility.camera_state import ViewportCameraState
            from pxr import Gf
            self.vp = get_active_viewport()
            self.vp.resolution = (960, 540)
            cs = ViewportCameraState('/OmniverseKit_Persp', self.vp)
            cs.set_position_world(Gf.Vec3d(5., -6., 4.), True)
            cs.set_target_world(Gf.Vec3d(0., 0., 1.), True)
            from datetime import datetime, timezone
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
            self.frames_dir = Path(self.args.video_dir)/f'{self.task}_{stamp}_frames'
            self.frames_dir.mkdir(parents=True, exist_ok=False)
