"""Portable numeric episode container; never confuse a failed run with a demo."""
import json
from pathlib import Path
import numpy as np
from .manipulation_criteria import gear_metrics,containment_metrics,quat_apply
from .compliant_grasp import FORCE_LIMIT,TORQUE_LIMIT


def validate_payload_controls(arrays,metadata):
    """Schema 2 retains every physics-substep wrench used for insertion."""
    n,objects=arrays['owner'].shape
    substeps=int(metadata.get('substeps',0))
    if substeps<1:raise ValueError('invalid payload control substeps')
    for name,shape in [('payload_mode',(n,objects)),
                       ('completed_substeps',(n,)),
                       ('payload_wrench',(n,substeps,objects,6)),
                       ('payload_force_point',(n,substeps,objects,3)),
                       ('payload_target_pose',(n,substeps,objects,7))]:
        if name not in arrays or arrays[name].shape!=shape or not np.isfinite(arrays[name]).all():
            raise ValueError(f'invalid {name}')
    if np.any(arrays['completed_substeps']!=substeps):
        raise ValueError('incomplete physics interval')
    mode=arrays['payload_mode']
    if not np.isin(mode,[0,1,2]).all() or np.any((mode==0)!=(arrays['owner']==-1)):
        raise ValueError('payload mode/ownership mismatch')
    dynamic=np.broadcast_to(mode[:,None,:]==2,(n,substeps,objects))
    wrench=arrays['payload_wrench']
    if np.any(wrench[~dynamic]!=0) or np.any(arrays['payload_force_point'][~dynamic]!=0):
        raise ValueError('wrench outside compliant mode')
    if np.any(np.linalg.norm(wrench[...,:3],axis=-1)>FORCE_LIMIT+1e-5) or \
       np.any(np.linalg.norm(wrench[...,3:],axis=-1)>TORQUE_LIMIT+1e-5):
        raise ValueError('payload wrench exceeds limit')
    attached=np.broadcast_to(mode[:,None,:]!=0,(n,substeps,objects))
    if not np.allclose(np.linalg.norm(arrays['payload_target_pose'][...,3:][attached],axis=-1),1.,atol=1e-4):
        raise ValueError('invalid payload target orientation')
    expected=metadata.get('compliant_objects',[])
    if any(i not in range(objects) for i in expected):raise ValueError('invalid compliant object')
    for obj in range(objects):
        states=mode[:,obj]
        transitions=states[np.r_[True,states[1:]!=states[:-1]]].tolist()
        if obj in expected and transitions!=[0,1,2,0]:
            raise ValueError('missing continuous compliant insertion')
        if obj not in expected and np.any(states==2):
            raise ValueError('undocumented compliant insertion')


def validate_arrays(arrays, metadata):
    required=['t','phase','owner','object_pose','object_velocity','fixture_pose']
    required += [f'a{i}_{k}' for i in range(2) for k in
                 ('action','drone_state','arm_target','arm_q','arm_dq','tool_pose','setpoint','payload_mass')]
    if any(k not in arrays for k in required): raise ValueError('missing required data')
    n=len(arrays['t'])
    if n<2 or np.any(np.diff(arrays['t'])<=0): raise ValueError('invalid time axis')
    for name,data in arrays.items():
        if len(data)!=n or not np.isfinite(data).all(): raise ValueError(f'invalid {name}')
    phases=arrays['phase']
    if np.any(phases<0) or np.any(phases>=len(metadata['phase_names'])): raise ValueError('invalid phase')
    if not metadata.get('success') or not metadata.get('protocol_complete'): raise ValueError('not a complete demonstration')
    if np.any(arrays['owner'][-1]!=-1): raise ValueError('payload still attached')
    task=metadata['task']
    if task not in ('assembly','handover'): raise ValueError('unknown task')
    objects=1 if task=='handover' else 2
    if arrays['owner'].shape!=(n,objects): raise ValueError('invalid owner dimensions')
    if metadata.get('schema_version',1)>=2:validate_payload_controls(arrays,metadata)
    for key,shape in [('object_pose',(n,objects,7)),('object_velocity',(n,objects,6)),('fixture_pose',(n,7))]:
        if arrays[key].shape!=shape: raise ValueError(f'invalid {key} dimensions')
    dt=float(metadata.get('control_dt',0))
    if dt<=0 or not np.allclose(np.diff(arrays['t']),dt,atol=1e-6): raise ValueError('invalid control interval')
    expected=['attach','lift','transfer','release'] if task=='handover' else ['attach','lift','release']
    for obj in range(objects):
        owners=arrays['owner'][:,obj]
        transitions=owners[np.r_[True,owners[1:]!=owners[:-1]]].tolist()
        if transitions!=([-1,0,1,-1] if task=='handover' else [-1,obj,-1]):
            raise ValueError('recorded ownership does not match required protocol')
        events=[e for e in metadata.get('events',[]) if e['object']==obj]
        if [e['event'] for e in events]!=expected: raise ValueError('incomplete ordered protocol')
        if events[0]['agent']!=(0 if task=='handover' else obj): raise ValueError('wrong pickup owner')
        if events[-1]['agent']!=(1 if task=='handover' else obj): raise ValueError('wrong release owner')
        times=np.asarray([e.get('t',np.nan) for e in events])
        if not np.isfinite(times).all() or np.any(np.diff(times)<=0): raise ValueError('invalid event times')
        indices=np.rint((times-arrays['t'][0])/dt).astype(int)
        if np.any(indices<0) or np.any(indices>=n): raise ValueError('event outside recording')
        transition_indices=np.flatnonzero(np.r_[True,owners[1:]!=owners[:-1]])[1:]
        ownership_events=indices[[0,2,3]] if task=='handover' else indices[[0,2]]
        if not np.array_equal(transition_indices,ownership_events): raise ValueError('event/ownership timing mismatch')
        if arrays['object_pose'][indices[1],obj,2]-arrays['object_pose'][0,obj,2] < .12:
            raise ValueError('lift not observed')
        if arrays['t'][-1]-times[-1]<.5: raise ValueError('missing release settling interval')
    for i in range(2):
        if arrays[f'a{i}_action'].shape!=(n,4) or np.max(np.abs(arrays[f'a{i}_action']))>1.00001:
            raise ValueError('invalid CTBR action')
        for key,width in [('tool_pose',7),('setpoint',3)]:
            if arrays[f'a{i}_{key}'].shape!=(n,width): raise ValueError(f'invalid {key} dimensions')
        if arrays[f'a{i}_drone_state'].ndim!=2 or arrays[f'a{i}_drone_state'].shape[1]<13:
            raise ValueError('invalid drone state')
        joints=arrays[f'a{i}_arm_q'].shape
        if len(joints)!=2 or joints[1]<1 or any(arrays[f'a{i}_{k}'].shape!=joints for k in ('arm_target','arm_dq')):
            raise ValueError('invalid joint dimensions')
        if arrays[f'a{i}_payload_mass'].shape!=(n,): raise ValueError('invalid load dimensions')
    geometry=metadata.get('geometry')
    if not geometry: raise ValueError('missing measured fixture geometry')
    for k in np.flatnonzero(arrays['t']>=arrays['t'][-1]-.5):
        fp,fq=arrays['fixture_pose'][k,:3],arrays['fixture_pose'][k,3:]
        for obj in range(objects):
            p,q=arrays['object_pose'][k,obj,:3],arrays['object_pose'][k,obj,3:]
            v=arrays['object_velocity'][k,obj]
            if task=='assembly':
                metric=gear_metrics(p,q,fp,fq,geometry['mesh_offsets'][obj],geometry['scale'],v,
                                    arrays['owner'][k,obj]!=-1)
            else:
                lo,hi=np.asarray(geometry['tote_bounds'])
                centre=(lo+hi)/2
                metric=containment_metrics(p+quat_apply(q,geometry['hammer_corners']),
                    fp+quat_apply(fq,[centre[0],centre[1],0]),fq,(hi[:2]-lo[:2])/2-.02,
                    lo[2]+.005,hi[2],v,arrays['owner'][k,obj]!=-1,whole=False)
            if not metric['success']: raise ValueError('recorded endpoint is not settled inside target')


def save_episode(path, arrays, metadata, failed=False):
    path=Path(path)
    if not failed: validate_arrays(arrays,metadata)
    elif metadata.get('success'): raise ValueError('success cannot be saved as failed')
    path.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive creation also protects against two concurrent collectors.
    with path.open('xb') as f:
        np.savez_compressed(f,metadata=np.array(json.dumps(metadata)),**arrays)


def load_and_validate(path):
    with np.load(path,allow_pickle=False) as data:
        metadata=json.loads(str(data['metadata']))
        arrays={k:data[k] for k in data.files if k!='metadata'}
    validate_arrays(arrays,metadata)
    return metadata,arrays
