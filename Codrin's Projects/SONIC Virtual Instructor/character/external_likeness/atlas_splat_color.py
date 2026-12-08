"""Refit a Viewfinder head splat's opacity and color to nine registered clay illustrations."""
import argparse
import gzip
import json
import os
from pathlib import Path
import struct

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR","1")
import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import trimesh

from character.external_likeness.atlas_material import load_cameras, paint

SH0 = .28209479177387814
SPZ_COLOR_SCALE = .15


def write_splat(source, out, mask, color, alpha):
    # Reuse the original v2 packed position, scale and orientation streams
    # without another quantization step. Atlas emitted only constant color (SH0).
    with gzip.open(source, "rb") as stream:
        data=stream.read()
    header=struct.Struct("<4sIIBBBB")
    magic,version,n,degree,bits,flags,reserved = header.unpack_from(data)
    if (magic,version,degree)!=(b"NGSP",2,0) or n!=len(mask) or flags&2 or len(data)!=header.size+19*n:
        raise ValueError("Expected an extension-free, degree-zero Atlas v2 SPZ.")
    offset=header.size
    with gzip.GzipFile(filename=str(out),mode="wb",compresslevel=5,mtime=0) as target:
        target.write(header.pack(magic,version,int(mask.sum()),degree,bits,flags,reserved))
        for attribute,columns in (("position",9),("opacity",1),("color",3),("scale",3),("rotation",3)):
            stored=np.frombuffer(data,"u1",count=n*columns,offset=offset).reshape(n,columns)
            if attribute=="opacity":
                value=np.rint(255*alpha).clip(1,254).astype("u1")
            elif attribute=="color":
                value=np.rint(((color-.5)/SH0*SPZ_COLOR_SCALE+.5)*255).clip(0,255).astype("u1")
            else:
                value=stored[mask]
            target.write(value.tobytes())
            offset+=n*columns


def calibrate(asset, mesh_dir, context, out, shell_width):
    info=json.loads((mesh_dir/"fusion.json").read_text(encoding="utf8"))["registration"]
    surface=trimesh.load_mesh(mesh_dir/"atlas-depth-display-colors.ply",process=False)
    source=PlyData.read(asset.with_suffix(".ply"))["vertex"].data
    world=np.column_stack([source[axis] for axis in "xyz"])*np.array([1,-1,-1],dtype="f4")
    local=((world-np.asarray(info["world_origin"])) @ np.asarray(info["first_camera_to_world_rotation"]))/info["viewfinder_units_per_display_unit"]
    vertices=np.asarray(surface.vertices,"f4")
    normals=np.asarray(surface.vertex_normals,"f4")
    cameras=load_cameras(context,vertices,np.asarray(surface.faces,"i4"))
    tree=cKDTree(vertices)
    mask=np.zeros(len(local),bool)
    colors=[]
    alphas=[]
    for start in range(0,len(local),32000):
        points=local[start:start+32000]
        distance,ids=tree.query(points,k=4,workers=2)
        w=1/np.maximum(distance,.0005)**2
        w/=w.sum(axis=1,keepdims=True)
        near=np.einsum("ni,nij->nj",w,vertices[ids])
        normal=np.einsum("ni,nij->nj",w,normals[ids])
        normal/=np.maximum(1e-9,np.linalg.norm(normal,axis=1,keepdims=True))
        offset=np.einsum("ni,ni->n",points-near,normal)
        projected=points-offset[:,None]*normal
        registered,observed=paint(projected,normal,cameras)
        fallback=surface.visual.vertex_colors[ids[:,0],:3]
        rgb=np.where(observed[:,None]>.00015,registered,fallback)/255.
        portion=source[start:start+len(points)]
        native=.5+SH0*np.column_stack([portion[f"f_dc_{i}"] for i in range(3)])
        # Retain subtle original pigment within the illustrated color envelope.
        color=rgb+.12*np.clip(native-rgb,-.09,.09)
        thickness=np.exp(-.5*(distance[:,0]/shell_width)**2)
        opacity=expit(portion["opacity"])
        alpha=-np.expm1(thickness*np.log1p(-np.minimum(opacity,.9995)))
        keep=(alpha>=.015)&(distance[:,0]<shell_width*2.6)
        mask[start:start+len(points)]=keep
        colors.append(color[keep].astype("f4"))
        alphas.append(alpha[keep].astype("f4"))
    color=np.concatenate(colors).clip(0,1)
    alpha=np.concatenate(alphas)
    out.mkdir(parents=True,exist_ok=True)
    write_splat(asset,out/"atlas-head-colored.spz",mask,color,alpha)
    # Decode the fitted appearance onto the exact quantization lattice as well in the PLY preview.
    result=source[mask].copy()
    dc=(np.rint(((color-.5)/SH0*SPZ_COLOR_SCALE+.5)*255).clip(0,255)/255-.5)/SPZ_COLOR_SCALE
    for i in range(3):
        result[f"f_dc_{i}"]=dc[:,i]
    result["opacity"]=logit(np.rint(255*alpha).clip(1,254)/255)
    PlyData([PlyElement.describe(result,"vertex")],text=False,byte_order="<").write(str(out/"atlas-head-colored.ply"))
    report=dict(input_gaussians=len(source),retained=int(mask.sum()),appearance="Nine registered illustrated views",
                changes="Only membership, constant color and opacity change. Positions, scales and rotations retain their original Atlas packed bytes.",
                shell_width_fraction_of_head_height=shell_width,source=asset.name)
    (out/"refit.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cropped_spz",type=Path,help="SPZ with a matching Niantic-decoded PLY alongside it")
    parser.add_argument("depth_mesh_dir",type=Path)
    parser.add_argument("posed_context",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--shell-width",type=float,default=.020)
    args=parser.parse_args()
    if args.shell_width<=0:
        parser.error("The shell width must be positive.")
    cv2.setNumThreads(1)
    with threadpool_limits(2):
        calibrate(args.cropped_spz,args.depth_mesh_dir,args.posed_context,args.output,args.shell_width)

