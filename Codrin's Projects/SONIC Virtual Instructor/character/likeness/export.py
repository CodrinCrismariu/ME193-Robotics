"""Bake the sampled mouth interior and export a portable textured head with a jaw morph."""
import json
import struct
import cv2
import numpy as np
from PIL import Image
import trimesh
from scipy.spatial.transform import Rotation
from scipy.interpolate import LinearNDInterpolator

UPPER=[78,191,80,81,82,13,312,311,310,415,308]
LOWER=[78,95,88,178,87,14,317,402,318,324,308]


def oral_surface(folder,source,geometry,center,face,scale,weights,pivot):
    # Resample the professor's visible inner lips, teeth and tongue from a speaking frame.
    pts=source.points[:,:2]*[1,-1]
    x=np.linspace(pts[78,0],pts[308,0],160)
    def height(ids):
        order=np.argsort(pts[ids,0])
        return np.interp(x,pts[ids,0][order],pts[ids,1][order])
    top,low=height(UPPER),height(LOWER)
    mix=np.linspace(.06,.94,48)[:,None]
    px=np.tile(x,(len(mix),1)).astype("f4")
    py=((1-mix)*top+mix*low).astype("f4")
    mouth_tex=cv2.remap(source.rgb,px,py,cv2.INTER_CUBIC)
    image=Image.fromarray(mouth_tex)
    image.save(folder/"mouth-color.png")
    seam=geometry[center]
    corners=face[[78,308],0]*scale
    lateral=np.linspace(corners.min(),corners.max(),32)
    n=(len(seam)-1)//2
    front=seam[n-21:n+22]
    edge=np.array([np.interp(lateral,front[:,1],front[:,k]) for k in range(3)]).T
    u,v=np.meshgrid(np.linspace(0,1,len(lateral)),np.linspace(0,1,5))
    inside=np.tile(edge,(len(v),1,1))
    inside[...,0]-=.004+.002*v
    inside[...,2]+=.0004-.0155*v*(.2+.8*np.sin(np.pi*u)**.65)
    # Recess the whole patch behind both neutral and open chin surfaces.
    cols=slice(n-26,n+27)
    neutral=geometry[:,cols].reshape(-1,3)
    blend=weights[:,cols].ravel()[:,None]
    opened=neutral+(Rotation.from_rotvec([0,.125,0]).apply(neutral-pivot)+pivot-neutral)*blend
    for surface in (neutral,opened):
        depth=LinearNDInterpolator(surface[:,1:],surface[:,0])(inside[...,1:])
        inside[...,0]=np.minimum(inside[...,0],np.nan_to_num(depth,nan=1)-.0035)

    faces=[]
    for r in range(len(v)-1):
        for c in range(len(lateral)-1):
            i=r*len(lateral)+c
            faces.extend(((i,i+len(lateral),i+1),(i+1,i+len(lateral),i+len(lateral)+1)))
    uv=np.stack([u,1-v],axis=-1).reshape(-1,2)
    vertices=inside.reshape(-1,3)
    faces=np.asarray(faces,"i4")
    # OBJ texture coordinates for the MuJoCo importer use the image row convention.
    with (folder/"mouth.obj").open("w",encoding="ascii") as f:
        for vert in vertices: f.write("v %.7f %.7f %.7f\n"%tuple(vert))
        for uu,vv in uv:f.write("vt %.7f %.7f\n"%(uu,1-vv))
        for tri in faces+1:f.write("f "+" ".join(f"{i}/{i}" for i in tri)+"\n")
    return vertices,faces,uv,image


def export_head(folder,vertex,triangles,uv,image,jaw,pivot,oral,baked=False):
    def mesh(v,f,u,texture):
        material=trimesh.visual.material.PBRMaterial(baseColorTexture=texture,metallicFactor=0,roughnessFactor=.92,doubleSided=True)
        return trimesh.Trimesh(v[:,[1,2,0]],f,visual=trimesh.visual.texture.TextureVisuals(uv=u,material=material),process=False)
    scene=trimesh.Scene()
    scene.add_geometry(mesh(vertex,triangles,uv,image),geom_name="Instructor",node_name="Instructor")
    scene.add_geometry(mesh(*oral),geom_name="OralCavity",node_name="OralCavity")
    raw=scene.export(file_type="glb")
    jl,_=struct.unpack_from("<I4s",raw,12)
    gltf=json.loads(raw[20:20+jl]);length,_=struct.unpack_from("<I4s",raw,20+jl)
    binary=bytearray(raw[28+jl:28+jl+length]);binary.extend(b"\x00"*((-len(binary))%4))
    angle=Rotation.from_rotvec([0,.125,0])
    delta=((angle.apply(vertex-pivot)+pivot-vertex)*jaw[:,None])[:,[1,2,0]].astype("<f4")
    gltf["bufferViews"].append(dict(buffer=0,byteOffset=len(binary),byteLength=delta.nbytes,target=34962))
    gltf["accessors"].append(dict(bufferView=len(gltf["bufferViews"])-1,componentType=5126,count=len(vertex),type="VEC3",min=delta.min(0).tolist(),max=delta.max(0).tolist()))
    head=next(m for m in gltf["meshes"] if m["name"]=="Instructor")
    head["primitives"][0]["targets"]=[{"POSITION":len(gltf["accessors"])-1}]
    head["weights"]=[0];head["extras"]={"targetNames":["JawOpen"]}
    if baked:
        gltf.setdefault("extensionsUsed",[]).append("KHR_materials_unlit")
        for material in gltf["materials"]:
            material.setdefault("extensions",{})["KHR_materials_unlit"]={}
    binary.extend(delta.tobytes());gltf["buffers"][0]["byteLength"]=len(binary)
    meta=json.dumps(gltf,separators=(",",":")).encode();meta+=b" "*((-len(meta))%4)
    buf=b"".join((struct.pack("<I4s",len(meta),b"JSON"),meta,struct.pack("<I4s",len(binary),b"BIN\x00"),binary))
    (folder/"instructor-head.glb").write_bytes(struct.pack("<4sII",b"glTF",2,len(buf)+12)+buf)
