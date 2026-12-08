"""Check an independently reimported glTF at eight times against the captured native points."""
import argparse
from pathlib import Path
import json
import sys
import bpy
from mathutils import kdtree
import numpy as np


def world(obj):
    e=obj.evaluated_get(bpy.context.evaluated_depsgraph_get());m=e.data
    xyz=np.empty(len(m.vertices)*3,"f4");m.vertices.foreach_get("co",xyz)
    mat=np.asarray(e.matrix_world,"f4")
    return xyz.reshape(-1,3)@mat[:3,:3].T+mat[:3,3]


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("glb",type=Path);p.add_argument("capture",type=Path);p.add_argument("report",type=Path)
    a=p.parse_args(sys.argv[sys.argv.index("--")+1:]);manifest=json.loads((a.capture/"capture.json").read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene
    fps=manifest["fps"];s.render.fps=round(fps);s.render.fps_base=1.
    bpy.ops.import_scene.gltf(filepath=str(a.glb.resolve()),import_pack_images=True)
    s.frame_set(0)
    native={n:np.load(a.capture/(n+"-frames.npy"),mmap_mode="r") for n in manifest["sources"]}
    surface={n:np.load(a.capture/(n+".npz")) for n in manifest["sources"]}
    matches=[]
    for o in s.objects:
        if o.type!="MESH":continue
        name,material=o.name.split(" / ",1)
        slots=[int(i) for i,m in manifest["sources"][name]["materials"].items() if m["name"]==material]
        if len(slots)!=1:raise ValueError(o.name)
        f=surface[name];ids=np.unique(f["tri"][f["material"]==slots[0]])
        xyz=world(o);tree=kdtree.KDTree(len(ids))
        for n,pos in zip(ids,native[name][0,ids]):tree.insert(pos,int(n))
        tree.balance();vertices=np.linspace(0,len(xyz)-1,min(2400,len(xyz))).astype(int)
        mapped=np.asarray([tree.find(p)[1] for p in xyz[vertices]])
        matches.append((o,name,vertices,mapped))
    count = len(manifest["frames"])
    times = np.linspace(0, count-1, min(8, count), dtype=int).tolist()
    errors={}
    for offset in (0,1):
        distances=[]
        per={}
        for t in times:
            s.frame_set(t+offset)
            for o,name,vi,ni in matches:
                error=np.linalg.norm(world(o)[vi]-native[name][t,ni],axis=1)
                distances.extend(error);per.setdefault(o.name,[]).extend(error)
        d=np.asarray(distances)
        errors[str(offset)]=dict(rms_mm=float(np.sqrt(np.mean(d**2))*1000),p99_mm=float(np.quantile(d,.99)*1000),
            max_mm=float(d.max()*1000),per_mesh_rms_mm={n:round(float(np.sqrt(np.mean(np.asarray(e)**2))*1000),4) for n,e in per.items()})
    chosen=min(errors,key=lambda n:errors[n]["rms_mm"])
    report=dict(native_sha256=manifest["source_sha256"],test_frames=times,fps=fps,registered_meshes=len(matches),
                tested_vertices_per_frame=sum(len(q[2]) for q in matches),source_frame_one_at_gltf_frame=int(chosen),import_checks=errors)
    a.report.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print("On-disk GLB",chosen,"RMS/P99/max mm",*(round(errors[chosen][k],4) for k in ("rms_mm","p99_mm","max_mm")),flush=True)


if __name__=="__main__":main()
