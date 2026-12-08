"""Bind MakeHuman's continuous arm, palm and fingertip topology to the existing learned G1 finger joints."""
import hashlib
import json
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
import requests
from threadpoolctl import threadpool_limits

from character.avatar import display_model
from character.clay_portrait.polo import OUT, write_skin
from character.instructor_clothing import ASSETS, BODY_AXES, Bind, read_obj
from character.stylized.clay_surface import split


DIGITS=("thumb","index","middle","ring","little")
URL="https://download.tuxfamily.org/makehuman/assets/1.1/base/skins/textures/middleage_lightskinned_male_diffuse.png"
SHA="3f94f3f6a5cab92dedf5cce392a87332312fc435f1cb44c6e7b897daef9a5fbb"


def unit(q):
    return q/max(np.linalg.norm(q),1e-10)


def frame(axis,span):
    x=unit(axis)
    y=unit(span-x*(x@span))
    return np.column_stack((x,y,np.cross(x,y)))


def transform(origin,end,span,dest,tip,target_span,transverse=.084,thick=.084):
    source=frame(end-origin,span)
    target=frame(tip-dest,target_span)
    longitudinal=np.linalg.norm(tip-dest)/np.linalg.norm(end-origin)
    affine=target@np.diag([longitudinal,transverse,thick])@source.T
    return affine,dest-affine@origin


def source_texture():
    file=ASSETS/"hand-detail.png"
    if not file.is_file():
        r=requests.get(URL,timeout=(8,24));r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest()!=SHA:raise ValueError("Unexpected hand texture digest")
        file.write_bytes(r.content)
    if hashlib.sha256(file.read_bytes()).hexdigest()!=SHA:raise ValueError("Incorrect MakeHuman diffuse asset")
    return file


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    human,uv,tri=read_obj(ASSETS/"human.obj")
    points=human@BODY_AXES.T
    binder=Bind(human)
    rig=json.loads((ASSETS/"rig.json").read_text())
    artist=json.loads((ASSETS/"default_weights.mhw").read_text())["weights"]
    robot=display_model(True,"generic")
    rest=mujoco.MjData(robot);mujoco.mj_forward(robot,rest)
    skins=ET.Element("deformable")
    texture=Image.open(source_texture()).convert("RGB")
    sample_colors=[]
    report={}
    for side,suffix in (("left","L"),("right","R")):
        def source(name,end="head"):
            key=rig["bones"][name+"."+suffix][end]
            return points[rig["joints"][key]].mean(0)
        def body(name):
            return robot.body(name).id
        def dest(name):
            return rest.xpos[body(name)].copy()
        def source_weight(name):
            pairs=np.asarray(artist[name+"."+suffix])
            result=np.zeros(len(points))
            result[pairs[:,0].astype("i4")]=pairs[:,1]
            return result
        wrist=side+"_wrist_yaw_link";rot=rest.xmat[body(wrist)].reshape(3,3)
        roots=[source(f"finger{i}-1") for i in range(1,6)]
        goals=[dest(f"instructor_{side}_{digit}") for digit in DIGITS]
        span=roots[1]-roots[-1];target_span=goals[1]-goals[-1]
        src_wrist=source("wrist");dst=dest(wrist)+rot@[.017,0,0]
        width=np.linalg.norm(target_span)/np.linalg.norm(span)
        palm=transform(src_wrist,np.mean(roots[1:],axis=0),span,dst,
                       np.mean(goals[1:],axis=0),target_span,width,.093)
        records=[]
        for family,dest_name in (("upperarm",side+"_shoulder_yaw_link"),("lowerarm",side+"_elbow_link")):
            ids=[n.split(".")[0] for n in artist if n.startswith(family) and n.endswith("."+suffix)]
            records.append((dest_name,sum(source_weight(n) for n in ids),binder.transforms[binder.names.index(dest_name)]))
        records.append((wrist,source_weight("wrist"),palm))
        for finger,(digit,root,goal) in enumerate(zip(DIGITS,roots,goals),start=1):
            n=f"instructor_{side}_{digit}"
            middle=source(f"finger{finger}-2")
            end=source(f"finger{finger}-3","tail")
            distal=n+"_tip"
            hinge=dest(distal)
            # Reuse the exact motion rig's distal endpoint including the thumb's oblique axis.
            geoms=np.flatnonzero(robot.geom_bodyid==body(distal))
            last=int(geoms[0])
            half=robot.geom_size[last,1]
            tip=hinge+rest.xmat[body(distal)].reshape(3,3)@np.array([2*half,0,0])
            if finger>1:
                meta=source(f"metacarpal{finger-1}")
                m=palm[0]@meta+palm[1]
                records.append((wrist,source_weight(f"metacarpal{finger-1}"),
                                transform(meta,root,span,m,goal,target_span,width,.090)))
            records.append((n,source_weight(f"finger{finger}-1"),
                            transform(root,middle,span,goal,hinge,target_span,width,.087)))
            weight=source_weight(f"finger{finger}-2")+source_weight(f"finger{finger}-3")
            records.append((distal,weight,transform(middle,end,span,hinge,tip,target_span,width,.081)))
        total=sum(q[1] for q in records)
        shoulder,elbow,_=binder.parts[side];d=elbow-shoulder
        active=(total>.5)&(((points-shoulder)@d)/(d@d)>.22)
        faces=tri[active[tri[:,:,0]].all(axis=1)]
        ids,inv=np.unique(faces[:,:,0],return_inverse=True);f=inv.reshape(-1,3)
        tids,invuv=np.unique(faces[:,:,1],return_inverse=True);ft=invuv.reshape(-1,3)
        xyz=np.zeros((len(ids),3))
        names=list(dict.fromkeys(q[0] for q in records))
        weights=np.zeros((len(ids),len(names)))
        for n,w,(a,b) in records:
            portion=w[ids]/total[ids]
            xyz+=(points[ids]@a.T+b)*portion[:,None]
            weights[:,names.index(n)]+=portion
        f,M=split(f,len(xyz),True);ft,U=split(ft,len(tids),False)
        xyz=M@xyz;weights=M@weights;local_uv=U@uv[tids]
        unique,indices=np.unique(np.stack((f,ft),axis=-1).reshape(-1,2),axis=0,return_inverse=True)
        handle=SimpleNamespace(names=names,robot=robot,rest=rest)
        mt=local_uv[unique[:,1]].copy();mt[:,1]=1-mt[:,1]
        write_skin(skins,side+"_arm_and_articulated_hand",xyz[unique[:,0]],mt,indices.reshape(-1,3),
                   weights[unique[:,0]],handle,"clay_hand_pigment")
        im=np.asarray(texture)
        a=(mt[:,0]*(texture.width-1)).astype(int).clip(0,texture.width-1)
        b=(mt[:,1]*(texture.height-1)).astype(int).clip(0,texture.height-1)
        sample_colors.append(im[b,a])
        report[side]=dict(triangles=len(f),joints=names,measure="Single connected arm, palm and five fingers from the stock skin, per-digit weights transferred to the simulated hinges.")
    base=np.array(texture).astype("f4")
    median=np.median(np.vstack(sample_colors),axis=0)
    base=np.array([171,116,86])+(.80*(base-median))
    Image.fromarray(base.clip(0,255).astype("u1")).save(OUT/"clay-hand-pigment.png")
    ET.ElementTree(skins).write(OUT/"hands.xml",encoding="utf-8")
    report["pigment"]={"url":URL,"sha256":SHA,"license":"CC0","input_rgb_median":median.tolist()}
    (OUT/"hands.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)


def mount(root,bodies,folder):
    file=folder/"hands.xml"
    if not file.is_file():return
    asset=root.find("asset")
    ET.SubElement(asset,"texture",name="clay_hand_color",type="2d",file=str(folder/"clay-hand-pigment.png"))
    ET.SubElement(asset,"material",name="clay_hand_pigment",texture="clay_hand_color",roughness=".81",specular=".13")
    sections=root.find("deformable")
    forearm=sections.find("skin[@name='forearm_skin']")
    if forearm is not None:sections.remove(forearm)
    for side in ("left","right"):
        wrist=bodies[side+"_wrist_yaw_link"]
        for parent in wrist.iter("body"):
            if parent is not wrist and not parent.get("name","").startswith("instructor_"+side+"_"):continue
            for geom in list(parent.findall("geom")):
                if geom.get("group")=="1":parent.remove(geom)
    sections.extend(ET.parse(file).getroot())


if __name__=="__main__":
    with threadpool_limits(2):
        main()

