"""Read the sculpt's authored GLB primitives, linear pigment and exact neutral coordinates."""
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

@dataclass
class Surface:
    name: str
    vertices: np.ndarray
    faces: np.ndarray
    normals: np.ndarray | None
    colors: np.ndarray | None
    uv: np.ndarray | None
    material: dict
    texture: bytes | None
    mime: str | None


def read_glb(path):
    raw = Path(path).read_bytes()
    if struct.unpack_from("<4sII",raw) != (b"glTF",2,len(raw)):
        raise ValueError(f"Expected a complete GLB at {path}")
    size, kind = struct.unpack_from("<I4s",raw,12)
    if kind != b"JSON": raise ValueError("Missing glTF manifest")
    doc = json.loads(raw[20:20+size])
    blob = raw[28+size:]

    def region(index):
        view=doc["bufferViews"][index]
        if view["buffer"]!=0:raise ValueError("The sculpt references a nonembedded buffer")
        start=view.get("byteOffset",0)
        return memoryview(blob)[start:start+view["byteLength"]]

    def array(index):
        a=doc["accessors"][index]
        dt=np.dtype({5120:"i1",5121:"u1",5122:"<i2",5123:"<u2",5125:"<u4",5126:"<f4"}[a["componentType"]])
        columns={"SCALAR":1,"VEC2":2,"VEC3":3,"VEC4":4}[a["type"]]
        view=doc["bufferViews"][a["bufferView"]]
        result=np.ndarray((a["count"],columns),dt,region(a["bufferView"]),a.get("byteOffset",0),
                          (view.get("byteStride",columns*dt.itemsize),dt.itemsize)).copy()
        if a.get("normalized"):
            result=result.astype(np.float32)/np.iinfo(dt).max
            if np.issubdtype(dt,np.signedinteger):result=np.maximum(result,-1)
        return result

    def visit(idx,parent):
        node=doc["nodes"][idx]
        if "matrix" in node:
            local=np.asarray(node["matrix"]).reshape(4,4).T
        else:
            local=np.eye(4)
            local[:3,:3]=Rotation.from_quat(node.get("rotation",[0,0,0,1])).as_matrix()@np.diag(node.get("scale",[1,1,1]))
            local[:3,3]=node.get("translation",[0,0,0])
        world=parent@local
        if "mesh" in node:
            mesh=doc["meshes"][node["mesh"]];label=node.get("name",mesh.get("name",f"mesh_{idx}"))
            for j,prim in enumerate(mesh["primitives"]):
                if prim.get("mode",4)!=4:raise ValueError(f"Non-triangle geometry in {label}")
                attr=prim["attributes"]
                xyz=array(attr["POSITION"])
                q=(xyz@world[:3,:3].T+world[:3,3]).astype("f4")
                tri=(array(prim["indices"]).reshape(-1,3) if "indices" in prim else np.arange(len(xyz)).reshape(-1,3)).astype("i4")
                if np.linalg.det(world[:3,:3])<0:tri=tri[:,[0,2,1]]
                normals=None
                if "NORMAL" in attr:
                    normals=array(attr["NORMAL"])@np.linalg.inv(world[:3,:3])
                    normals=(normals/np.maximum(1.e-12,np.linalg.norm(normals,axis=1,keepdims=True))).astype("f4")
                colors=array(attr["COLOR_0"]).astype("f4") if "COLOR_0" in attr else None
                if colors is not None:
                    if colors.shape[1]==3:colors=np.column_stack((colors,np.ones(len(colors),"f4")))
                    if not np.isfinite(colors).all() or colors.min()<-.0001 or colors.max()>1.0001:
                        raise ValueError(f"Invalid linear vertex pigment in {label}")
                material=doc.get("materials",[])[prim["material"]].copy() if "material" in prim else {}
                pbr=material.get("pbrMetallicRoughness",{});tex=None;mime=None;uv=None
                if "baseColorTexture" in pbr:
                    sampler=pbr["baseColorTexture"]
                    uv=array(attr["TEXCOORD_"+str(sampler.get("texCoord",0))]).astype("f4")
                    ref=doc["textures"][sampler["index"]]["source"]
                    im=doc["images"][ref];tex=bytes(region(im["bufferView"]));mime=im["mimeType"]
                    with Image.open(BytesIO(tex)) as pic:pic.verify()
                name=label if len(mesh["primitives"])==1 else f"{label}_{j+1}"
                yield Surface(name,q,tri,normals,colors,uv,material,tex,mime)
        for child in node.get("children",[]):yield from visit(child,world)

    return [part for i in doc["scenes"][doc.get("scene",0)]["nodes"] for part in visit(i,np.eye(4))]


def display_rgb(linear):
    x=np.clip(np.asarray(linear),0,1)
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)


def pigment_texture(colors):
    """Parameterize a clay pigment ramp without cutting smooth anatomical surface normals.

    A two-dimensional linear subspace reconstructs most painted clay materials exactly.
    Return the measured worst-channel error too, so a full triangle texture can be
    substituted for parts whose color requires all three dimensions.
    """
    display=display_rgb(colors[:,:3]).astype("f4")
    if np.ptp(display,axis=0).max()<1.e-5:
        return np.full((len(colors),2),.5,"f4"),Image.fromarray(np.rint(display[:1,None]*255).astype("u1")),0.
    center=display.mean(0)
    cov=(display-center).T@(display-center)
    values,vectors=np.linalg.eigh(cov);axes=vectors[:,np.argsort(values)[-2:]]
    x=(display-center)@axes
    lo=x.min(0);hi=x.max(0);span=np.maximum(hi-lo,1.e-6)
    u=np.clip((x-lo)/span,0,1)
    pixels=256
    uv=(u*(pixels-1)+.5)/pixels
    grid=np.stack(np.meshgrid(np.linspace(0,1,pixels),np.linspace(0,1,pixels)),axis=-1)
    rgb=np.rint(np.clip(((grid*span+lo)@axes.T+center),0,1)*255).astype("u1")
    error=float(np.max(np.abs((x@axes.T+center)-display))*255)
    return uv.astype("f4"),Image.fromarray(rgb),error
