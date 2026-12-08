"""Inspect the exported animation itself, including the original UVs, pixels, lids, irises and audible line."""
import hashlib
from io import BytesIO
import json
import struct
import numpy as np
from PIL import Image,ImageChops
from scipy.spatial.transform import Rotation
from da3_head.talking import BASE,LOOK,OUTPUT,TAKE


def main():
    blob=(OUTPUT/"instructor.glb").read_bytes();length=struct.unpack_from("<I",blob,12)[0]
    doc=json.loads(blob[20:20+length]);binary=blob[28+length:]
    def view(index):
        v=doc["bufferViews"][index];start=v.get("byteOffset",0)
        return binary[start:start+v["byteLength"]]
    def read(index):
        acc=doc["accessors"][index];raw=view(acc["bufferView"])
        dims={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4,"MAT4":16}[acc["type"]]
        dtype={5121:"u1",5123:"<u2",5125:"<u4",5126:"<f4"}[acc["componentType"]]
        return np.frombuffer(raw,dtype=dtype,count=acc["count"]*dims,offset=acc.get("byteOffset",0)).reshape(-1,dims)
    mesh_id=next(i for i,m in enumerate(doc["meshes"]) if m["name"]=="external_clay_00")
    p=doc["meshes"][mesh_id]["primitives"][0];attrs=p["attributes"]
    triangles=read(p["indices"]).reshape(-1,3);uv=read(attrs["TEXCOORD_0"])
    with np.load(LOOK/"surface-registration.npz") as reg:
        expected_uv=reg["face_uv"].copy();anchor_tri=reg["landmark_face_indices"];anchor_bary=reg["landmark_face_barycentric"]
    expected_uv[...,1]=1-expected_uv[...,1]
    max_uv=float(np.max(np.abs(uv[triangles]-expected_uv)))
    assert max_uv<4e-7
    mat=doc["materials"][p["material"]];tex_id=mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    img=doc["images"][doc["textures"][tex_id]["source"]]
    actual=Image.open(BytesIO(view(img["bufferView"]))).convert("RGB")
    expected=Image.open(LOOK/"clay-source-color.png").convert("RGB")
    assert actual.size==expected.size and ImageChops.difference(actual,expected).getbbox() is None
    speech=doc["asset"]["extras"]["speech"];embedded=view(speech["bufferView"])
    assert embedded==(TAKE/"voice.wav").read_bytes()
    nodes=doc["nodes"];node_by_name={n["name"]:i for i,n in enumerate(nodes)}
    node=next(n for n in nodes if n.get("mesh")==mesh_id);skin=doc["skins"][node["skin"]]
    bind=read(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1).astype(float)
    joint_indices=np.array(skin["joints"])
    parent={child:i for i,n in enumerate(nodes) for child in n.get("children",[])}
    chain=[]
    def visit(i):
        if i in chain:return
        if i in parent:visit(parent[i])
        chain.append(i)
    for i in range(len(nodes)):visit(i)
    t0=np.array([n.get("translation",[0,0,0]) for n in nodes],float)
    q0=np.array([n.get("rotation",[0,0,0,1]) for n in nodes],float)
    animation=doc["animations"][0];motion={};times=None
    for ch in animation["channels"]:
        key=(ch["target"]["node"],ch["target"]["path"]);s=animation["samplers"][ch["sampler"]]
        motion[key]=read(s["output"]);a=read(s["input"]).ravel()
        if times is None:times=a
        else:assert np.array_equal(times,a)
    # Track the same measured lid points on actual imported mesh triangles.
    use_ids=np.array([386,374,159,145])
    chosen=triangles[anchor_tri[use_ids]];unique,local=np.unique(chosen.ravel(),return_inverse=True)
    vertices=np.column_stack((read(attrs["POSITION"])[unique],np.ones(len(unique))))
    binding_joints=np.column_stack([read(attrs[n])[unique] for n in ("JOINTS_0","JOINTS_1")])
    weights=np.column_stack([read(attrs[n])[unique] for n in ("WEIGHTS_0","WEIGHTS_1")])
    assert np.max(np.abs(weights.sum(axis=1)-1))<1e-5
    traces=[]
    for i in range(len(times)):
        t=t0.copy();q=q0.copy()
        for (k,kind),values in motion.items():
            if kind=="rotation":q[k]=values[i]
            elif kind=="translation":t[k]=values[i]
        trs=np.broadcast_to(np.eye(4),(len(nodes),4,4)).copy()
        trs[:,:3,:3]=Rotation.from_quat(q).as_matrix();trs[:,:3,3]=t
        for k in chain:
            if k in parent:trs[k]=trs[parent[k]]@trs[k]
        T=trs[joint_indices]@bind
        mixed=np.einsum("nw,nwij->nij",weights,T[binding_joints])
        world=np.einsum("nij,nj->ni",mixed,vertices)
        head=np.linalg.inv(trs[node_by_name["instructor_head"]])
        lp=world@head.T;anchors=np.einsum("nk,nkj->nj",anchor_bary[use_ids],lp[local.reshape(-1,3),:3])
        traces.append(anchors)
    traces=np.array(traces);gaps={}
    for name,i,j in (("left_lid",0,1),("right_lid",2,3)):
        val=np.linalg.norm(traces[:,i]-traces[:,j],axis=1)*1000
        gaps[name]={"min_mm":float(val.min()),"max_mm":float(val.max()),"time_min_s":float(times[val.argmin()]),"time_max_s":float(times[val.argmax()])}
    rotations={}
    for name in ("instructor_jaw","sculpt_eye_left","sculpt_eye_right","sculpt_upper_left","sculpt_upper_right","sculpt_lower_left","sculpt_lower_right"):
        tracks=motion[(node_by_name[name],"rotation")]
        deltas=(Rotation.from_quat(tracks[0]).inv()*Rotation.from_quat(tracks)).as_rotvec(degrees=True)
        rotations[name]=float(np.linalg.norm(np.ptp(deltas,axis=0)))
    report={"samples":len(times),"duration_seconds":float(times[-1]),"texture_pixels_identical":True,
       "texture_dimensions":list(actual.size),"max_uv_corner_error":max_uv,"original_audio_sha256":hashlib.sha256(embedded).hexdigest(),
       "waveform_bytes_identical":True,"animation_bone_spans_degrees":rotations,"actual_skinned_lid_landmark_distances":gaps,
       "mouth_aperture_measurement":"See face-deformation.json. It measures 33 duplicated lip-edge pairs across the utterance.",
       "face_material":mat["name"],"source_canonical":(BASE/"da3-aligned.glb").name}
    (OUTPUT/"portable-speech-validation.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":main()

