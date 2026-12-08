"""Bind the authored clay head, modeled eyes and individual hair shapes to the speaking G1."""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from character.clay_portrait.bind_source import display_rgb, pigment_texture, read_glb
from character.external_likeness.skin import write as write_skin
from motion.sonic import ASSETS
from character.stylized.character import articulated, values
from character.stylized.sculpt import robot


ROOT = ASSETS / "likeness/private/clay-portrait"
RIG = ROOT / "rig"
HEAD_OFFSET = np.array([.007,0,.289])
SIDES = ("left","right")

def bone(key):
    if key in ("head","instructor_head"): return "instructor_head"
    if key in ("torso","torso_link","neck_base"): return "torso_link"
    if key in ("jaw","instructor_jaw"): return "instructor_jaw"
    if key.startswith("sculpt_"):return key
    if key in {a+"_"+s for a in ("eye","upper","lower","corner","brow") for s in SIDES}:
        return "sculpt_"+key
    raise ValueError(f"Unknown face binding {key!r}")


def side_rim(reg,kind,side):
    for key in (f"eye_{kind}_{side}",f"eye_{side}_{kind}",f"{side}_eye_{kind}",f"{kind}_{side}"):
        if key in reg:
            v=np.asarray(reg[key],float)
            if v.ndim==2 and v.shape[1]==3:return v
    return None


def pivots(face,reg,lower):
    given=face["pivots"]
    anchors={bone(k):robot(v).tolist() for k,v in given.items() if k not in ("torso","head")}
    ranges=[]
    for side in SIDES:
        eye=anchors[bone("eye_"+side)]
        for k in ("upper_","lower_"):
            anchors.setdefault(bone(k+side),eye)
        anchors.setdefault(bone("brow_"+side),(np.array(eye)+[0,0,.016]).tolist())
        if bone("corner_"+side) not in anchors:
            raise ValueError(f"The modeled {side} mouth corner needs an anatomical pivot.")
        curves=[side_rim(reg,k,side) for k in ("upper","lower")]
        if all(x is not None for x in curves):
            angles=[]
            for path in curves:
                v=np.asarray(path);ey=np.asarray(given["eye_"+side])
                v=v[np.argsort(abs(v[:,0]-ey[0]))[:max(1,len(v)//4)]]-ey
                angles.append(float(np.median(np.arctan2(v[:,1],v[:,2]))))
            aperture=float(np.clip(angles[0]-angles[1],.12,1.38))
        else:
            aperture=.88
        ranges.extend((aperture*.78,-aperture*.22))
    anchors["instructor_head"]=[0,0,0]
    anchors["torso_link"]=(-HEAD_OFFSET+[0,0,lower]).tolist()
    return anchors,ranges


def registered_weights(surface,reg,names):
    p=np.asarray(reg["skin_positions"]);weights=np.asarray(reg["weights"],dtype="f4")
    own=[bone(str(key)) for key in reg["weight_names"]]
    if weights.shape!=(len(p),len(own)) or np.min(weights)<-.00001:
        raise ValueError("Invalid neutral skin weight dimensions or negative influences")
    if p.shape==surface.vertices.shape and np.allclose(p,surface.vertices,rtol=0,atol=3.e-6):
        idx=np.arange(len(p))
    else:
        dist,idx=cKDTree(p).query(surface.vertices,k=2,workers=1)
        if dist[:,0].max()>7.e-6:
            raise ValueError(f"The exported skin and source weight positions differ by {dist[:,0].max():.6g} m.")
        dup=(dist[:,1]-dist[:,0]<2.e-7)&(np.max(abs(weights[idx[:,0]]-weights[idx[:,1]]),axis=1)>.15)
        if dup.any():
            raise ValueError("Duplicated moving lip/lid positions require a source-index correspondence.")
        idx=idx[:,0]
    w=np.zeros((len(surface.vertices),len(names)),"f4")
    for i,k in enumerate(own):w[:,names.index(k)]+=weights[idx,i]
    if np.any(w.sum(1)<.5):raise ValueError("Unbound face vertices")
    return w/np.maximum(1.e-8,w.sum(1)[:,None])


def bind_weight(surface,key,reg,names):
    if key=="skin":return registered_weights(surface,reg,names)
    w=np.zeros((len(surface.vertices),len(names)),"f4")
    w[:,names.index(bone(key))]=1
    return w


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(face_dir,hair_dir,out,lowering=.0345):
    face_dir=Path(face_dir);hair_dir=Path(hair_dir);out=Path(out)
    face_path=face_dir/"face.glb";hair_path=hair_dir/"hair.glb"
    face=json.loads((face_dir/"parts.json").read_text(encoding="utf8"))
    with np.load(face_dir/"face-registration.npz",allow_pickle=False) as src:
        reg={k:src[k] for k in src.files}
    a,lid=pivots(face,reg,lowering)
    from character.clay_portrait import bind_lips
    bind_lips.add_anchors(a,reg)
    names=list(a)
    bind=np.array([a[n]+[1,0,0,0] for n in names])
    parts={item["name"]:item.get("binding",item.get("bone")) for item in face["parts"]}
    surfaces=[(s,parts[s.name],"face") for s in read_glb(face_path)]
    if set(parts)!={s.name for s,_,_ in surfaces}:
        raise ValueError(f"Face manifest does not match its GLB nodes: {set(parts)-{s.name for s,_,_ in surfaces}}")
    surfaces.extend((s,"head","hair") for s in read_glb(hair_path))
    out.mkdir(parents=True,exist_ok=True);records=[]
    teeth=next(s for s,_,_ in surfaces if s.name=="Upper_teeth")
    bind_lips.lower_incisor_target(teeth,reg,out/"incisor-edge.npy")
    for number,(s,key,group) in enumerate(surfaces):
        slug=re.sub(r"[^0-9a-zA-Z_-]+","_",s.name).strip("_")
        stem=f"portrait_{number:02}_{slug}"
        w=bind_weight(s,key,reg,names);xyz=robot(s.vertices).astype("f4")
        if key=="skin":
            w=bind_lips.fit(reg,names,w,out/"lip-contact.npz")
        source={"vertices":xyz,"faces":s.faces,"weights":w}
        if s.normals is not None:source["normals"]=s.normals[:,[2,0,1]]
        if s.colors is not None:source["colors"]=s.colors
        if s.uv is not None:source["uv"]=s.uv
        np.savez_compressed(out/(stem+".npz"),**source)
        mat=s.material.copy()
        pbr=mat.get("pbrMetallicRoughness",{})
        rgba=np.asarray(pbr.get("baseColorFactor",[1,1,1,1]),float)
        if rgba.shape!=(4,):raise ValueError(f"Invalid material factor on {s.name}")
        display=np.r_[display_rgb(rgba[:3]),rgba[3]]
        native_texture=source_texture=None
        uv=s.uv;mf=s.faces;mp=xyz;mw=w;color_error=0.
        if s.texture is not None:
            source_texture="source-"+hashlib.sha256(s.texture).hexdigest()[:24]+(".jpg" if s.mime=="image/jpeg" else ".png")
            (out/source_texture).write_bytes(s.texture);native_texture=source_texture
            if s.colors is not None and np.max(abs(s.colors-1))>.005:
                from character.clay_portrait.bind_pigment import combined
                idx,mf,uv,pigment=combined(s)
                mp=mp[idx];mw=mw[idx];native_texture=stem+"-pigment.png"
                pigment.save(out/native_texture)
        elif s.colors is not None:
            uv,pigment,color_error=pigment_texture(s.colors)
            if color_error>2.:
                from character.external_likeness.source import Part,original_color_texture
                rgb=np.rint(np.c_[display_rgb(s.colors[:,:3]),s.colors[:,3]]*255).astype("u1")
                part=Part(s.name,xyz,mf,None,None,np.ones(4),rgb)
                flipped,pigment,idx=original_color_texture(part,mf)
                uv=flipped*np.array([1,-1])+[0,1]
                mp=mp[idx];mw=mw[idx];mf=np.arange(len(idx),dtype='i4').reshape(-1,3)
            native_texture=stem+"-pigment.png"
            pigment.save(out/native_texture)
        # MuJoCo skin bytes store image-row UV coordinates. The common writer
        # accepts OpenGL bottom-left UVs; the glTF input is top-left.
        input_uv=None if uv is None else uv*np.array([1,-1])+[0,1]
        write_skin(out/(stem+".skn"),mp,mf,input_uv,mw,names,bind)
        records.append(dict(name=stem,source_node=s.name,region=group,binding=key,
            source_vertices=len(xyz),triangles=len(s.faces),appearance=mat,source_texture=source_texture,
            texture_mime=s.mime,native_texture=native_texture,native_rgba=display.tolist(),
            native_color_fit_max_255=color_error))
    manifest=dict(format=1,component="Anatomically fitted clay portrait with individually sculpted locks",
                  geometry_sources={"face":sha(face_path),"hair":sha(hair_path)},bone_names=names,
                  anchors_robot=a,lowering_m=lowering,lid_travel=lid,parts=records)
    (out/"rig.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    rig_info.cache_clear()
    print(f"{out} | {len(records)} authored parts, {sum(r['triangles'] for r in records):,} triangles",flush=True)
    return manifest


@lru_cache(maxsize=1)
def rig_info():
    path=RIG/"rig.json"
    if not path.is_file():
        raise FileNotFoundError(f"Fit the clay portrait with python -m character.clay_portrait.bind first: {path}")
    return json.loads(path.read_text(encoding="utf8"))


def mount(root,head,bodies):
    rec=rig_info();a=rec["anchors_robot"]
    for geom in list(head.findall("geom")):head.remove(geom)
    asset=root.find("asset");deform=root.find("deformable")
    if deform is None:deform=ET.SubElement(root,"deformable")
    filler=deform.find("skin[@name='throat_and_collar']")
    if filler is not None:deform.remove(filler)
    ph=np.fromstring(head.get("pos"),sep=" ");ph[2]-=rec["lowering_m"];head.set("pos",values(ph))
    custom=root.find("custom")
    if custom is None:custom=ET.SubElement(root,"custom")
    ET.SubElement(custom,"numeric",name="multipart_clay_portrait",data="1")
    ET.SubElement(custom,"numeric",name="portrait_lid_travel",data=values(rec["lid_travel"]))
    size=root.find("size")
    if size is None:size=ET.SubElement(root,"size")
    size.set("nuserdata",str(max(0,int(size.get("nuserdata","0")))+57))
    ET.SubElement(head,"body",name="stylized_facial_rig")
    jaw=articulated(head,"instructor_jaw",a["instructor_jaw"],[("instructor_speech_jaw",[0,1,0],0,.32)])
    for k,side in enumerate(SIDES):
        eye=bone("eye_"+side)
        articulated(head,eye,a[eye],[("sculpt_gaze_yaw_"+side,[0,0,1],-.36,.36),
                                     ("sculpt_gaze_pitch_"+side,[0,1,0],-.28,.28)])
        for i,kind in enumerate(("upper","lower")):
            name=bone(kind+"_"+side);angle=rec["lid_travel"][k*2+i]
            articulated(head,name,a[name],[("sculpt_blink_"+kind+"_"+side,[0,1,0],min(0,angle),max(0,angle))])
        for feature,axes in (("brow",(("height",[0,0,1],-.006,.009),)),
                             ("corner",(("height",[0,0,1],-.006,.007),("span",[0,1,0],-.012,.012),
                                        ("forward",[1,0,0],-.003,.014)))):
            name=bone(feature+"_"+side);body=articulated(head,name,a[name])
            for label,axis,lo,hi in axes:
                ET.SubElement(body,"joint",name=name+"_"+label,type="slide",axis=values(axis),range=values([lo,hi]))
    from character.clay_portrait import bind_lips
    bind_lips.mount(head,{"instructor_jaw":jaw},a)
    for desc in rec["parts"]:
        name=desc["name"];mat=name+"_material";tex=desc["native_texture"]
        pbr=desc["appearance"].get("pbrMetallicRoughness",{})
        rough=float(pbr.get("roughnessFactor",1));metal=float(pbr.get("metallicFactor",1))
        att={"name":mat,"rgba":values(desc["native_rgba"]),"roughness":str(rough),"metallic":str(metal),
             "specular":str(.075+.20*(1-rough)),"shininess":str(.07+.34*(1-rough))}
        if tex:
            att["texture"]=name+"_texture"
            ET.SubElement(asset,"texture",name=att["texture"],type="2d",file=str(RIG/tex))
        ET.SubElement(asset,"material",**att)
        ET.SubElement(deform,"skin",name=name,group="1",material=mat,file=str(RIG/(name+".skn")))
    for lamp in root.findall("worldbody/light"):lamp.set("castshadow","false")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--face",type=Path,default=ROOT/"face");p.add_argument("--hair",type=Path,default=ROOT/"hair")
    p.add_argument("--out",type=Path,default=RIG)
    p.add_argument("--lowering",type=float,default=.0345,help="Head placement below the generic G1 neck in metres")
    args=p.parse_args();prepare(args.face,args.hair,args.out,args.lowering)
