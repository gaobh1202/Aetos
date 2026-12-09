"""Measured-pose stage schedules. No destination object teleports."""
import json
import numpy as np
from aetos_multiam.tasks.manipulation_criteria import quat_apply, quat_inverse, gear_metrics, containment_metrics, gear_mesh_phase_delta


def point(rt, obj, local):
    p,q = rt.object_pose(obj)
    return p+quat_apply(q, local)


def align(rt, phase, agent, target, tolerance=.008, seconds=8.):
    a = rt.agents[agent]
    stable = 0
    for _ in range(round(seconds/rt.dt)):
        goal = np.asarray(target() if callable(target) else target)
        a.set_tool_target(goal, precise=True)
        a.sp_velocity[:] = 0.
        rt.tick(phase)
        error = np.linalg.norm(a.tool_pose()[0]-goal)
        stable = stable+1 if error < tolerance else 0
        if stable >= round(.4/rt.dt):
            print(f'[demo] aligned {phase} error={error:.6f}', flush=True)
            return
    raise RuntimeError(f'{phase}: did not stay within {tolerance} m for 0.4 s; last error={error:.6f} m')


def grasp(rt, obj, agent, local, transfer=False):
    a = rt.agents[agent]
    target = lambda: point(rt,obj,local)
    align(rt, f'a{agent}_pregrasp',agent,target)
    a.grip = a.closed_value
    rt.hold(f'a{agent}_close',1.2)
    distance = float(np.linalg.norm(a.tool_pose()[0]-target()))
    if transfer:
        rt.protocol.transfer(obj,agent,distance,a.closed())
    else:
        rt.protocol.attach(obj,agent,distance,a.closed())
    rt.protocol.events[-1]['t'] = rt.step*rt.dt
    rt.set_attachment(obj,agent)
    print('[demo] EVENT '+json.dumps(rt.protocol.events[-1]),flush=True)


def lift(rt,obj,agent):
    start = rt.agents[agent].tool_pose()[0]
    rt.move_tool(f'a{agent}_lift',agent,start+[0,0,.32],4.)
    rt.hold(f'a{agent}_lift_settle',1.)
    rt.protocol.mark_lift(obj,rt.object_pose(obj)[0][2]-rt.initial_object_positions[obj][2])
    rt.protocol.events[-1]['t'] = rt.step*rt.dt


def open_and_release(rt,obj,agent):
    a=rt.agents[agent]
    a.grip=a.open_value
    rt.hold(f'a{agent}_open_for_release',.8)
    if not a.opened(): raise RuntimeError(f'agent{agent}: gripper did not open before release')
    rt.release(obj)
    rt.protocol.events[-1]['t']=rt.step*rt.dt


def align_jaw(rt, i, gear_index):
    """Arch handle: turn the wrist until the jaw closes across the handle's bar (which lies along the gear's x)."""
    from scripts.collab_demo.runtime import qmul
    a = rt.agents[i]
    roll = a.names.index('wrist_roll')

    def off():  # the jaw's closing direction (the tool's x) from the bar's normal, about the vertical, in (-90, 90] deg
        jaw = quat_apply(a.tool_pose()[1], [1., 0, 0])
        bar = quat_apply(rt.object_pose(gear_index)[1], [1., 0, 0])
        d = np.arctan2(bar[1], bar[0])+np.pi/2-np.arctan2(jaw[1], jaw[0])
        return (d+np.pi/2) % np.pi-np.pi/2
    before = off()
    sign = 1.
    for attempt in range(2):
        a.home[roll] = float(np.clip(a.home[roll]+sign*off(), a.limits[roll, 0].item(), a.limits[roll, 1].item()))
        rt.hold(f'a{i}_align_jaw', 1.2)
        if abs(off()) < np.radians(4.): break
        sign = -1.  # the roll axis points the other way round
    a.home_offset, a.home_quat = a.tool_pose()[0]-a.position, a.tool_pose()[1]
    a.feedback_offset = a.home_offset.copy()
    print(f'[demo] a{i} jaw across the bar: {np.degrees(before):+.1f} -> {np.degrees(off()):+.1f} deg off, wrist_roll {a.home[roll]:.3f}', flush=True)
    if abs(off()) > np.radians(8.): raise RuntimeError(f'agent{i}: the jaw is {np.degrees(off()):.1f} deg off the bar')


def assembly(rt):
    env = rt.env
    rt.posture('stow', range(len(rt.agents)), 'stow')  # both arms fold back; the one that waits stays so
    for i,gear in enumerate(env.gears):
        local = np.array(gear.mesh_offset)+[0,0,.025*env.gear_scale+(.060 if rt.arch else .04)]  # the bar's middle / the post, 40 mm up
        pickup = lambda: point(rt,i,local)
        # First translate above the table, then descend to the post.
        rt.move_tool(f'a{i}_approach_high',i,pickup()+[0,0,.35],9.)
        rt.posture(f'a{i}_unfold',[i],'work')
        if rt.arch: align_jaw(rt,i,i)
        rt.move_tool(f'a{i}_approach',i,pickup,4.,precise=True)
        grasp(rt,i,i,local)
        lift(rt,i,i)
        bp,bq = env.gear_base.get_world_pose()
        bp = bp.reshape(-1,3)[0].cpu().numpy()
        bq = bq.reshape(-1,4)[0].cpu().numpy()
        shaft = bp+quat_apply(bq,gear.mesh_offset)
        # Align with 40 mm clearance before free insertion. This also keeps
        # transient tracking error outside the fixture's contact envelope.
        release_bottom = shaft+quat_apply(bq,[0,0,.020*env.gear_scale+.040])
        desired_post = release_bottom+quat_apply(bq,local-np.array(gear.mesh_offset))
        rt.posture(f'a{i}_raise',[i],'carry')  # the arm is raised with the gear in it, and comes down again over the shaft
        rt.move_tool(f'a{i}_carry',i,desired_post+[0,0,.20],7.)
        rt.posture(f'a{i}_extend',[i],'work')
        if i==1:
            from scripts.collab_demo.runtime import qmul
            a=rt.agents[i]
            a.ctrl.vel_gain.data.mul_(1.5)
            def yaw(q):
                w,x,y,z=q
                return np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            # The measured medium/small meshes have 40/20 teeth. Their
            # authored phases require a half-small-tooth offset as well as
            # opposing twice the accumulated medium yaw.
            medium=qmul(quat_inverse(bq),rt.object_pose(0)[1])
            small=qmul(quat_inverse(bq),rt.object_pose(i)[1])
            delta=gear_mesh_phase_delta(yaw(medium),yaw(small))
            turn=qmul(qmul(bq,[np.cos(delta/2),0,0,np.sin(delta/2)]),quat_inverse(bq))
            a.yaw+=delta
            a.carry_orientation=qmul(turn,a.carry_orientation)
        rt.move_tool(f'a{i}_lower_above_shaft',i,desired_post,4.,precise=True)
        # Correct the actual carried bottom-centre error through the gripper
        # controller, preserving the measured object-to-gripper transform.
        def correction():
            bottom = point(rt,i,gear.mesh_offset)
            return rt.agents[i].tool_pose()[0]+release_bottom-bottom
        align(rt,f'a{i}_insertion_alignment',i,correction,tolerance=.0015,seconds=12.)  # Isaac Sim 6: hover keeps a ~1 mm orbit, the 0.6 mm bound is never held
        bottom = point(rt,i,gear.mesh_offset)
        up = quat_apply(rt.object_pose(i)[1],[0,0,1])
        if bottom[2] < bp[2]+.025*env.gear_scale+.002 or up[2] < .999:
            raise RuntimeError(f'gear{i}: unsafe pre-engagement release pose {bottom}, up={up}')
        if i==1:
            rt.start_compliant_insertion(i)
            # Freeze the target before descent. Chasing the measured payload
            # here would move the aircraft away when contact resists insertion.
            destination=rt.agents[i].tool_pose()[0]+shaft-quat_apply(bq,[0,0,.002])-bottom
            rt.move_tool(f'a{i}_compliant_insertion',i,destination,6.,precise=True)
            stable=0
            for _ in range(round(8./rt.dt)):
                rt.hold(f'a{i}_compliant_settle',rt.dt)
                measured=gear_metrics(*rt.object_pose(i),bp,bq,gear.mesh_offset,env.gear_scale,
                    gear._view.get_velocities().reshape(-1,6)[0].cpu().numpy(),False)
                stable=stable+1 if measured['success'] else 0
                if stable>=round(.5/rt.dt):break
            else:raise RuntimeError(f'gear{i}: compliant insertion did not settle: {measured}')
        open_and_release(rt,i,i)
        rt.hold(f'a{i}_physical_insertion',3.)
        # Withdraw outwards before the other aircraft enters the fixture.
        retreat = rt.agents[i].tool_pose()[0]+[(-1 if i==0 else 1)*1.3,0,.35]
        if rt.vary_arm: rt.agents[i].set_posture('stow')  # folding back on the way out
        rt.move_tool(f'a{i}_retreat',i,retreat,5.)
    rt.hold('final_settle',3.)


def handover(rt):
    corners = rt.env.hammer_local_corners
    lo,hi = corners.min(0),corners.max(0)
    # Hammer handle spans the long x axis. Distinct sites leave room for
    # both grippers during the ownership exchange; geometry is logged.
    # Measured USD head: x=-.161..-.117 m; these sites are on the handle.
    donor = np.array([-.070,.00025,0.])
    receiver = np.array([.055,.00025,0.])
    rt.grasp_sites = dict(donor=donor.tolist(),receiver=receiver.tolist())
    rt.move_tool('donor_approach_high',0,point(rt,0,donor)+[0,0,.35],10.)
    rt.move_tool('donor_approach',0,lambda:point(rt,0,donor),4.,precise=True)
    grasp(rt,0,0,donor)
    lift(rt,0,0)
    rt.move_tool('donor_to_exchange',0,[0,0,1.35],8.)
    rt.hold('donor_exchange_settle',2.)
    rt.move_tool('receiver_approach',1,lambda:point(rt,0,receiver),10.,precise=True)
    grasp(rt,0,1,receiver,transfer=True)
    rt.agents[0].grip=rt.agents[0].open_value
    rt.move_tool('donor_retreat',0,rt.agents[0].tool_pose()[0]+[-1.5,0,.3],6.)
    tp,tq = rt.env.tote.get_world_pose()
    tp,tq=tp.reshape(-1,3)[0].cpu().numpy(),tq.reshape(-1,4)[0].cpu().numpy()
    blo,bhi=rt.env.tote_local_bounds
    centre=(blo+bhi)/2
    # UAQuad carries above its airframe; leave rotor clearance above the rim.
    # The hammer pivots about the receiver grip as the jaws open and lands
    # 0.13-0.15 m towards its head (-x). Release that far to the other side
    # so the landing is centred instead of ending in the 2 cm wall margin.
    desired = tp+quat_apply(tq,[centre[0]+.13,centre[1],bhi[2]+.50])
    centre_h=(lo+hi)/2
    # Account for hammer origin and measured receiver attachment offset.
    def drop_target():
        return rt.agents[1].tool_pose()[0]+desired-point(rt,0,centre_h)
    rt.move_tool('receiver_to_tote',1,drop_target,8.,precise=True)
    align(rt,'receiver_drop_align',1,drop_target)
    open_and_release(rt,0,1)
    rt.hold('physical_drop',3.)
    rt.move_tool('receiver_retreat',1,rt.agents[1].tool_pose()[0]+[1.2,0,.4],5.)
    rt.hold('final_settle',3.)


def endpoint(rt):
    if rt.task == 'assembly':
        bp,bq=rt.env.gear_base.get_world_pose()
        bp,bq=bp.reshape(-1,3)[0].cpu().numpy(),bq.reshape(-1,4)[0].cpu().numpy()
        return [gear_metrics(*rt.object_pose(i),bp,bq,g.mesh_offset,rt.env.gear_scale,
                g._view.get_velocities().reshape(-1,6)[0].cpu().numpy(),i in rt.attachments)
                for i,g in enumerate(rt.objects)]
    tp,tq=rt.env.tote.get_world_pose()
    tp,tq=tp.reshape(-1,3)[0].cpu().numpy(),tq.reshape(-1,4)[0].cpu().numpy()
    lo,hi=rt.env.tote_local_bounds
    centre=(lo+hi)/2
    hp,hq=rt.object_pose(0)
    return [containment_metrics(hp+quat_apply(hq,rt.env.hammer_local_corners),
            tp+quat_apply(tq,[centre[0],centre[1],0]),tq,(hi[:2]-lo[:2])/2-.02,
            lo[2]+.005,hi[2],rt.objects[0]._view.get_velocities().reshape(-1,6)[0].cpu().numpy(),
            0 in rt.attachments,whole=False)]


def run(rt):
    from scripts.collab_demo.recording import finish
    error=None
    try:
        (assembly if rt.task=='assembly' else handover)(rt)
    except Exception as exc:
        error=str(exc)
    metrics=endpoint(rt)
    if rt.alpha_frames is not None:
        print(f'[demo] frames: {rt.frames_dir} ({rt.frame_count} taken, {rt.alpha_frames.finish()} of them RGBA)',flush=True)
    success=error is None and rt.protocol.complete and all(x['success'] for x in metrics)
    success=finish(rt,success,metrics,error)
    if not success:
        raise RuntimeError(f'incomplete {rt.task}: {error}; endpoint={metrics}')
