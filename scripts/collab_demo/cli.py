"""Shared, bounded one-episode entry point for the collaborative experts."""
import argparse
import json
import os
from pathlib import Path
import traceback
import faulthandler


def main(task):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=f'Collect one {task} episode.')
    parser.add_argument('--out-dir', default=str(root/'outputs'/task))
    parser.add_argument('--video-dir', default=None)
    parser.add_argument('--video-every', type=int, default=16)
    parser.add_argument('--stills', default=None, metavar='DIR',
                        help='write 1280x720 close-ups of the key steps into DIR (scripts/collab_demo/stills.py)')
    parser.add_argument('--replay', default=None, metavar='NPZ',
                        help='with --stills: take them from this recorded episode instead of flying a new one')
    parser.add_argument('--gear-handle', choices=['post', 'arch'], default='post',
                        help='assembly: what a gear is held by. post: the upright cylinder; arch: a level bar on two legs, '
                             'taken from above with the fingers pointing down (FactoryGear.grab_handle)')
    parser.add_argument('--vary-arm', action='store_true',
                        help='assembly: the arm folds back while its drone flies alone, comes down to work and is raised while '
                             'a gear is carried, instead of keeping one posture throughout')
    parser.add_argument('--frames', default=None, metavar='DIR',
                        help='stills of the whole run from one fixed camera, named by simulated time (t0012.00.png)')
    parser.add_argument('--frames-every', type=float, default=2.0, help='s of simulated time between two stills')
    parser.add_argument('--frames-normal-until', type=float, default=20.0,
                        help='s: until then the stills show the whole scene; after that only the robots, the gears and '
                             'their base, on a transparent background')
    parser.add_argument('--frames-size', type=int, nargs=2, default=[3840, 2160])
    parser.add_argument('--frames-eye', type=float, nargs=3, default=[2.6, -4.4, 3.0])
    parser.add_argument('--frames-target', type=float, nargs=3, default=[0.0, -0.4, 0.8])
    parser.add_argument('--gui', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--device', default='cuda:0')  # this machine's OmniDrones keeps physics and tensors on one device
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--physics-threads', type=int, default=4)
    args = parser.parse_args()
    faulthandler.enable()
    # Tiny single-environment matrices are much slower with 96 BLAS workers.
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('OMNI_DRONES_HYDRA_SEARCHPATH', str(root/'cfg'))
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from aetos_multiam import init_simulation_app
    with initialize_config_dir(version_base=None, config_dir=str(root/'cfg')):
        cfg = compose(config_name='train', overrides=[
            'task=Aerial'+task.title(), f'headless={str(not args.gui).lower()}',
            '++task.env.num_envs=1', '++task.env.max_episode_length=30000',
            '++task.sim.dt=0.004', '++task.sim.substeps=4',
            f'++task.sim.device={args.device}', f'++task.sim.use_gpu_pipeline={str(args.device!="cpu").lower()}',
            f'++task.sim.worker_thread_count={args.physics_threads}',
            '++task.sim.gpu_dynamics=true', '++task.drone_action=ctbr',
            '++task.scripted_kinematic_grasp=true',
            f'++task.demo_hammer_convex_decomposition={str(task=="handover").lower()}'])
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    app = init_simulation_app(cfg)
    import carb
    settings = carb.settings.get_settings()
    settings.set_bool('/rtx/newDenoiser/enabled', False)
    settings.set_bool('/physics/cooking/ujitsoCollisionCooking', False)
    try:
        import torch
        import numpy as np
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if task == 'assembly':
            from aetos_multiam.objects.factory_gear import FactoryGear
            FactoryGear.grab_handle = args.gear_handle
        from scripts.collab_demo.runtime import DemoRuntime
        rt = DemoRuntime(cfg, app, task, args)
        if args.replay:
            from scripts.collab_demo.stills import replay
            replay(rt, args.replay, args.stills)
        else:
            rt.initialize()
            if args.probe:
                print('[demo] OBJECTS '+json.dumps([dict(position=rt.object_pose(i)[0].tolist(),
                      quaternion=rt.object_pose(i)[1].tolist()) for i in range(len(rt.objects))]), flush=True)
                if task == 'handover':
                    print('[demo] GEOMETRY '+json.dumps(dict(hammer_corners=rt.env.hammer_local_corners.tolist(),
                          tote_bounds=[x.tolist() for x in rt.env.tote_local_bounds])),flush=True)
                    from aetos_multiam.tasks.scene_geometry import body_bounds_local,bounds_corners
                    from aetos_multiam.tasks.manipulation_criteria import quat_apply
                    a=rt.agents[0]
                    names=[n.split('/')[-1] for n in a.view.body_names]
                    links=a.view._physics_view.get_link_transforms().reshape(-1,len(names),7)[0].cpu().numpy()
                    gp=a.tool_pose()[0]
                    for name in ['wrist','gripper','jaw']:
                        lo,hi=body_bounds_local(f'{rt.env.template_env_ns}/am_0_0/manipulator/{name}')
                        pose=links[names.index(name)]
                        corners=pose[:3]+quat_apply(np.r_[pose[6],pose[3:6]],bounds_corners(lo,hi))-gp
                        print('[demo] TOOL_GEOMETRY '+json.dumps(dict(link=name,min_relative=corners.min(0).tolist(),
                              max_relative=corners.max(0).tolist())),flush=True)
                rt.hold('probe_hover', 2.)
                print('[demo] PROBE_OK', flush=True)
            else:
                from scripts.collab_demo.missions import run
                run(rt)
    except Exception:
        traceback.print_exc()
        # Isaac 4.1 fast shutdown exits natively inside close(), otherwise
        # swallowing Python's pending exception and returning status zero.
        app.app.post_quit(1)
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        app.close()
