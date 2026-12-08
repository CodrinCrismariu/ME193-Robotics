"""Publish an articulated, local-frame neutral clay face with all material and rig correspondences."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from character.clay_portrait.face_fit import OUT, base_fit, smooth
from character.clay_portrait.face_parts import FaceSurface, close_lips, make_eyes, make_brows, make_mouth, pigment, surface


def skin_weights(v,mp,controls,lip_side):
    x,y,z=v.T;up=controls["lip_upper"];lo=controls["lip_lower"];mx=.5*(up[0,0]+up[-1,0])
    edge=np.mean([np.interp(x,q[:,0],q[:,1]) for q in (up,lo)],axis=0)
    width=.00018+.010*smooth(.018,.043,abs(x-mx))
    jaw=(1-smooth(-width,width,y-edge))*smooth(-.045,.031,z)*(1-smooth(.036,.072,abs(x-mx)))*smooth(-.139,-.089,y)
    depth=.5*(np.interp(x,up[:,0],up[:,2])+np.interp(x,lo[:,0],lo[:,2]))
    taper=smooth(-.001,.005,x-up[0,0])*smooth(-.001,.005,up[-1,0]-x)
    near=np.exp(-((y-edge)/.0028)**2)*np.exp(-((z-depth)/.0052)**4)*taper
    jaw=jaw*(1-near)+(lip_side<0)*near
    # The coarticulation driver can independently blend these geometric weights with learned speech.
    w={"jaw":jaw};remain=1-jaw
    for side in ("left","right"):
        for kind in ("upper","lower"):
            rim=controls["eye_"+kind+"_"+side]
            order=np.argsort(rim[:,0]);px=rim[order,0];py=rim[order,1];pz=rim[order,2]
            yn=np.interp(x,px,py);zn=np.interp(x,px,pz)
            lateral=smooth(px.min()-.002,px.min()+.003,x)*(1-smooth(px.max()-.003,px.max()+.002,x))
            dist=(y-yn)/(.0061 if kind=="upper" else .0053)
            sign=1 if kind=="upper" else -1
            val=(.92*np.exp(-dist**2)*lateral*smooth(-.0016,.0005,sign*(y-yn))*
                 smooth(-.006,-.0005,z-zn))*remain
            w[kind+"_"+side]=val;remain=remain-val
        k=291 if side=="left" else 61;c=mp[k];sign=1 if side=="left" else -1
        val=np.exp(-((x-c[0])/.0105)**2-((y-c[1])/.0077)**2)*smooth(.009,.036,z)*remain
        w["corner_"+side]=val;remain=remain-val
        center=np.array([sign*.034,.039,.032])
        val=np.exp(-((x-center[0])/.024)**4-((y-center[1])/.0104)**2)*smooth(.007,.031,z)*remain
        w["brow_"+side]=val;remain=remain-val
    torso=remain*(1-smooth(-.136,-.070,y));w["torso"]=torso;w["head"]=remain-torso
    names=list(w);weights=np.stack([w[n] for n in names],axis=1)
    assert np.all(weights>-.0001) and np.allclose(weights.sum(1),1)
    return names,weights


def produce():
    q=np.load(OUT/"fitted-surface.npz");prior,cams=base_fit()
    face=trimesh.Scene();parts=[]
    v,curves=close_lips(q["vertices"],q["landmarks"]);f=q["faces"];uv=q["uv"];fu=q["uv_faces"];mp=q["landmarks"]
    from character.clay_portrait.face_lips import seal
    v,curves,lips,lip_side,report=seal(v,f,curves)
    (OUT/"neutral-mouth.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    pairs,flat=np.unique(np.stack((f,fu),axis=-1).reshape(-1,2),axis=0,return_inverse=True)
    fsplit=flat.reshape(-1,3);vsplit=v[pairs[:,0]]
    geometric=np.array(trimesh.Trimesh(v,f,process=False).vertex_normals)
    if "normal_detail" in q.files:
        geometric+=q["normal_detail"]-q["normal_source"]
        geometric/=np.maximum(1e-8,np.linalg.norm(geometric,axis=1,keepdims=True))
    ns=geometric[pairs[:,0]]
    tex=pigment("Warm matte clay skin",Image.open(OUT/"skin-color.png"),.77)
    normal_path=OUT/"skin-normal.png"
    if normal_path.exists():
        tex.normalTexture=Image.open(normal_path)
    surface(face,parts,"Skin",vsplit,fsplit,tex,"skin",uv[pairs[:,1]],ns)
    pivots={"head":[0,0,0],"torso":[0,-.434,-.032],"jaw":[0,-.020,-.031],"corner_left":mp[291].tolist(),"corner_right":mp[61].tolist()}
    model=FaceSurface(v,f,cams[0]);make_eyes(face,parts,model,mp,prior,pivots,curves);make_brows(face,parts,model,pivots);make_mouth(face,parts,curves)
    names,weights=skin_weights(v,mp,curves,lip_side);new_weights=weights[pairs[:,0]]
    # Compact image material is a standard glTF, with all authored native axes retained.
    outfile=OUT/"face.glb";tmp=outfile.with_suffix(".partial")
    def optical_constants(doc):
        # Glazed pupil detail has one small modeled reflection; broad area-light glare stays subdued.
        doc.setdefault("extensionsUsed",[]).append("KHR_materials_specular")
        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                attributes=prim["attributes"]
                if "_TANGENT" in attributes:attributes["TANGENT"]=attributes.pop("_TANGENT")
                for accessor in attributes.values():
                    doc["bufferViews"][doc["accessors"][accessor]["bufferView"]]["target"]=34962
                doc["bufferViews"][doc["accessors"][prim["indices"]]["bufferView"]]["target"]=34963
        for m in doc["materials"]:
            name=m.get("name","")
            if name=="Warm matte clay skin" and "normalTexture" in m:
                m["normalTexture"]["scale"]=.80
            amount=.12 if name.startswith(("Painted hazel","Velvet pupil")) else (.36 if "ocular porcelain" in name else .65)
            m.setdefault("extensions",{})["KHR_materials_specular"]={"specularFactor":amount}
    tmp.write_bytes(trimesh.exchange.gltf.export_glb(face,include_normals=True,tree_postprocessor=optical_constants));tmp.replace(outfile)
    tree=cKDTree(vsplit)
    ids={name+"_indices":tree.query(arr)[1] for name,arr in curves.items()}
    for name,(_,triangles,bary) in lips.items():
        ids[name+"_indices"]=fsplit[triangles,np.argmax(bary,axis=1)]
        ids[name+"_face_ids"]=triangles
        ids[name+"_barycentric"]=bary
    np.savez_compressed(OUT/"face-registration.npz",skin_positions=vsplit,skin_faces=fsplit,skin_uv=uv[pairs[:,1]],
        weight_names=names,weights=new_weights.astype("f4"),original_subdiv_vertex=pairs[:,0],skin_vertices_welded=v,
        skin_faces_welded=f,aligned_mp_landmarks=mp,**curves,**ids)
    manifest={"axes":"native positive X to the character's left, +Y up, +Z front, metres","to_g1":"p[..., [2,0,1]]+[.025,0,.145]",
        "pivots":pivots,"parts":parts,"registration":"face-registration.npz","open_cavity":True,
        "upper_and_lower_inner_rim_samples":len(curves["lip_upper"]),"skin_has_vermilion":True,
        "material":"Warm matte clay skin uses a fixed chart of de-lit diffuse pigments from registered source artwork."}
    (OUT/"parts.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    check=trimesh.load(outfile,force="scene",process=False)
    if set(check.geometry)!=set(k["name"] for k in parts):raise ValueError("Mesh names did not survive the glTF export")
    print(outfile,len(parts),len(vsplit),len(fsplit),outfile.stat().st_size,flush=True)


if __name__=="__main__":
    with threadpool_limits(2):produce()

