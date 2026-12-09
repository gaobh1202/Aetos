"""Save evidence, including failed attempts, using exclusive episode names."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from aetos_multiam.tasks.demo_dataset import save_episode,validate_arrays


def finish(rt,success,metrics,error):
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out=Path(rt.args.out_dir)
    if not success: out=out/'failed'
    path=out/f'{rt.task}_{stamp}.npz'
    arrays={key:np.asarray([r[key] for r in rt.rows]) for key in rt.rows[0]} if rt.rows else {}
    metadata=dict(schema_version=2,task=rt.task,success=success,error=error,
                  protocol_complete=rt.protocol.complete,events=rt.protocol.events,
                  minimum_insertion_clearance_m=rt.minimum_insertion_clearance,
                  phase_names=rt.phase_names,endpoint=metrics,calibration=rt.calibration,
                  grasp_sites=getattr(rt,'grasp_sites',None),seed=rt.args.seed,physics_dt=rt.physics_dt,
                  control_dt=rt.dt,quaternion_order='wxyz',action='normalized_body_rates_and_collective_thrust',
                  substeps=rt.substeps,compliant_objects=sorted(rt.compliant_objects),
                  gpu_dynamics=rt.env.sim.get_physics_context().is_gpu_dynamics_enabled(),
                  payload_collision=('convexDecomposition: max_hulls=32, voxel_resolution=100000'
                                     if rt.task=='handover' and rt.env.cfg.task.get('demo_hammer_convex_decomposition',False)
                                     else 'asset SDF'),
                  attachment_model='gripper-gated pose-continuous kinematic carry; payload weight added to base-link wrench',
                  limitations=['no friction grasp or closed-chain payload inertia',
                               'preset residual arm dynamics; payload-arm contacts filtered',
                               'released objects use free PhysX contacts'])
    if rt.compliant_objects:
        metadata['attachment_model']+='; force-only virtual grasp during insertion'
        metadata['compliant_grasp']=dict(force_limit_N=2.,torque_limit_Nm=.08,
            translation_kp=60.,translation_kd=3.5,rotation_kp=.5,rotation_kd=.015,
            force_point='measured world COM',reaction_on_aircraft='baseline payload weight only')
        metadata['limitations'].append('insertion contact wrench is not reacted through the aircraft/arm')
    metadata['geometry']=(dict(scale=rt.env.gear_scale,mesh_offsets=[list(g.mesh_offset) for g in rt.objects])
                          if rt.task=='assembly' else dict(hammer_corners=rt.env.hammer_local_corners.tolist(),
                                tote_bounds=[x.tolist() for x in rt.env.tote_local_bounds]))
    if success:
        try:
            validate_arrays(arrays,metadata)
        except ValueError as exc:
            success=False
            error=f'dataset validation: {exc}'
            metadata.update(success=False,error=error)
            path=Path(rt.args.out_dir)/'failed'/path.name
    save_episode(path,arrays,metadata,failed=not success)
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('[demo] RESULT '+json.dumps(dict(path=str(path),success=success,error=error,endpoint=metrics)),flush=True)
    if rt.vp is not None and rt.frame:
        # File capture is asynchronous. Require every requested PNG to have
        # its end marker and valid checksums before freezing the input list.
        from scripts.collab_demo.media import completed_frames
        deadline=time.monotonic()+30.
        frames=completed_frames(rt.frames_dir,rt.frame)
        while frames is None and time.monotonic()<deadline:
            rt.env.sim.render()
            frames=completed_frames(rt.frames_dir,rt.frame)
        if frames is None:
            print(f'[demo] MEDIA_ERROR capture timeout; preserving {rt.frames_dir}',flush=True)
            return success
        # ffmpeg must not read SSH's controlling terminal.
        video=path.with_suffix('.mp4')
        fps=1/(rt.dt*rt.args.video_every)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-framerate',str(fps),
                        '-i',str(rt.frames_dir/'%05d.png'),'-frames:v',str(len(frames)),
                        '-c:v','libx264','-crf','26',
                        '-pix_fmt','yuv420p','-movflags','+faststart',str(video)],check=True,timeout=120)
        # Keep only three compact stills after the encoder succeeds.
        keep={0,len(frames)//2,len(frames)-1}
        for i,frame in enumerate(frames):
            if i in keep:
                frame.replace(path.with_name(path.stem+f'_frame_{i:05d}.png'))
            else:
                frame.unlink(missing_ok=True)
        rt.frames_dir.rmdir()
        print(f'[demo] MEDIA path={video} frames={len(frames)} requested={rt.frame}',flush=True)
    return success
