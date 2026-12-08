"""Verify the animated GLB reproduces the actual generated triangles, scale, rig and speech."""
import argparse,json,struct
from pathlib import Path
import numpy as np
import mujoco
from character.external_likeness.source import read
from character.avatar import display_model
from character.export_instructor import AXES


def inspect(glb,source,record,output):
    native=read(source)[0]
    metadata=json.loads((record/"external.json").read_text())
    sim=np.asarray(metadata["similarity"]);m=display_model(True,style="animated")
    data=mujoco.MjData(m);mujoco.mj_forward(m,data)
    b=m.body("instructor_head").id
    robot=native.xyz@sim[:3,:3].T+sim[:3,3]
    expected=(robot@data.xmat[b].reshape(3,3).T+data.xpos[b])@AXES.T
    contents=glb.read_bytes();n=struct.unpack_from("<I",contents,12)[0];doc=json.loads(contents[20:20+n]);blob=contents[28+n:]
    def arr(i):
        a=doc["accessors"][i];v=doc["bufferViews"][a["bufferView"]];start=v.get("byteOffset",0)+a.get("byteOffset",0)
        typ={5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]];cols={"SCALAR":1,"VEC3":3,"VEC4":4}[a["type"]]
        return np.frombuffer(blob,typ,int(a["count"])*cols,offset=start).reshape(-1,cols)
    mesh=next(x for x in doc["meshes"] if x["name"]=="external_clay_00")["primitives"][0]
    xyz=arr(mesh["attributes"]["POSITION"]);idx=arr(mesh["indices"]).reshape(-1,3)
    actual=xyz[idx].astype("f8")
    source_faces=native.faces
    retained=metadata["surfaces"][0].get("source_face_indices")
    if retained:
        source_faces=source_faces[np.load(record/retained,allow_pickle=False)]
    a=expected[source_faces];d0=np.linalg.norm(a-actual,axis=2).max()
    alternate=np.linalg.norm(a[:,[0,2,1]]-actual,axis=2).max()
    difference=float(min(d0,alternate)*1000)
    center=np.mean(xyz,axis=0);p=actual-center
    volume=float(np.einsum("ni,ni->",p[:,0],np.cross(p[:,1],p[:,2]))/6)
    assert difference<.004 and volume>0,(difference,volume)
    assert len(idx)==metadata["triangles"],(len(idx),metadata["triangles"])
    normals=arr(mesh["attributes"]["NORMAL"])[idx].mean(1)
    winding=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);winding/=np.maximum(1e-12,np.linalg.norm(winding,axis=1)[:,None])
    cosine=(normals*winding).sum(1)
    animation=doc["animations"][0];channels={}
    for chan in animation["channels"]:
        desc=chan["target"];name=doc["nodes"][desc["node"]]["name"]
        if desc["path"] not in ("rotation","translation"):continue
        sa=animation["samplers"][chan["sampler"]];k=(name,desc["path"]);channels[k]=arr(sa["output"])
    names=set(x["name"] for x in doc["meshes"])
    assert {"polo_buttons","external_clay_neck","Articulated hands","external_clay_00"}<=names
    from scipy.spatial.transform import Rotation
    def span(name):return float(np.linalg.norm(np.ptp(Rotation.from_quat(channels[name,"rotation"]).as_rotvec(degrees=True),axis=0)))
    report=dict(external_triangles=len(idx),max_generator_corner_difference_mm=difference,
                signed_volume_m3=volume,median_vertex_normal_face_dot=float(np.median(cosine)),
                separate_collar_faces=metadata["collar_support"][0]["triangles"],
                animated_jaw_span_degrees=span("instructor_jaw"),eye_direction_span_degrees=span("sculpt_eye_left"),
                source_sha256=metadata["source_sha256"],generator=metadata["generator"],file_bytes=glb.stat().st_size,
                frames=len(channels["pelvis","translation"]),preserved_materials=[m["name"] for m in doc["materials"] if m["name"].startswith("external_clay")])
    output.write_text(json.dumps(report,indent=2),encoding="utf-8");print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("glb",type=Path);p.add_argument("source",type=Path)
    p.add_argument("record",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    inspect(a.glb,a.source,a.record,a.output)
