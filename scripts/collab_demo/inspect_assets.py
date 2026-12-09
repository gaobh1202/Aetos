"""Read-only USD geometry diagnostics; can run with standalone USD bindings."""
import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom

root=Path(__file__).resolve().parents[2]/'aetos_multiam/objects/assets'
path=root/'handTool_hammer_crossPeen_b01/simready_usd/sm_handTool_hammer_crossPeen_b01_01.usd'
stage=Usd.Stage.Open(str(path))
body=next(p for p in stage.Traverse() if p.GetName()=='hammer_01_obj_00')
matrix=UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
vertices=[]
for prim in Usd.PrimRange(body,Usd.TraverseInstanceProxies()):
    if prim.IsA(UsdGeom.Mesh):
        m=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())*matrix.GetInverse()
        vertices.extend(tuple(m.Transform(p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get())
v=np.array(vertices)
print(json.dumps(dict(path=str(body.GetPath()),body_matrix=list(map(list,matrix)),
                     lo=v.min(0).tolist(),hi=v.max(0).tolist(),count=len(v))))
for x in np.linspace(v[:,0].min(),v[:,0].max(),10):
    sl=v[np.abs(v[:,0]-x)<.015]
    if len(sl): print(json.dumps(dict(x=float(x),lo=sl.min(0).tolist(),hi=sl.max(0).tolist())))
