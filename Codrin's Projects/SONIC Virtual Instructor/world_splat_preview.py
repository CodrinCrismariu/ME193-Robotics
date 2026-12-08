"""Render the local FaceLift PLY with depth-sorted, elliptical Gaussian alpha compositing."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from plyfile import PlyData
from scipy.spatial.transform import Rotation
from scipy.special import expit


def scene(path):
    v = PlyData.read(str(path))["vertex"].data
    def fields(keys):
        return np.stack([v[key] for key in keys],axis=1)
    xyz = fields(("x","y","z"))
    rgb = (.5+.28209479*fields([f"f_dc_{i}" for i in range(3)])).clip(0,1)
    opacity = expit(v["opacity"])
    scale = np.exp(fields([f"scale_{i}" for i in range(3)]))
    quat = fields([f"rot_{i}" for i in (1,2,3,0)])
    # Projected covariance includes the anisotropy and orientation stored for each splat.
    basis = Rotation.from_quat(quat).as_matrix().astype(np.float32)*scale[:,None,:]
    return xyz, rgb, opacity, basis @ basis.transpose(0,2,1)


def render(xyz, rgb, opacity, covariance, yaw, size):
    a = np.deg2rad(yaw)
    camera = np.array([2.7*np.sin(a),-2.7*np.cos(a),0],np.float32)
    camera_axes = np.array([[np.cos(a),np.sin(a),0],[0,0,-1],[-np.sin(a),np.cos(a),0]],np.float32)
    cam = (xyz-camera)@camera_axes.T
    visible = (cam[:,2]>.1)&(opacity>.01)
    cam, rgb, opacity, covariance = (x[visible] for x in (cam,rgb,opacity,covariance))
    z = cam[:,2]
    focal = size*548.993774/512
    center = focal*cam[:,:2]/z[:,None]+(size-1)/2
    j = np.zeros((len(z),2,3),np.float32)
    j[:,0,0] = j[:,1,1] = focal/z
    j[:,:,2] = -focal*cam[:,:2]/z[:,None]**2
    jac = j@camera_axes
    cov = jac@covariance@jac.transpose(0,2,1) + np.eye(2,dtype=np.float32)*.3
    radius = np.ceil(3*np.sqrt(np.linalg.eigvalsh(cov)[:,-1])).astype(int)
    radius = radius.clip(1, min(40,size//4))
    selected = ((center+radius[:,None]>=0)&(center-radius[:,None]<size)).all(1)
    ids = np.flatnonzero(selected)
    conic = np.linalg.inv(cov)
    rows, parents, alphas = [],[],[]
    previous = 0
    for cap in (2,3,5,8,12,19,28,40):
        chosen = ids[(radius[ids]>previous)&(radius[ids]<=cap)]
        previous=cap
        if not len(chosen):
            continue
        offsets = np.arange(-cap,cap+1)
        dx,dy = np.meshgrid(offsets,offsets)
        local = np.column_stack((dx.ravel(),dy.ravel()))
        for start in range(0,len(chosen),160):
            group = chosen[start:start+160]
            coords = np.rint(center[group]).astype(int)[:,None,:]+local[None]
            delta = coords-center[group,None,:]
            energy = np.einsum("nki,nij,nkj->nk",delta,conic[group],delta,optimize=True)
            alpha = np.minimum(.99, opacity[group,None]*np.exp(-.5*energy))
            use = (energy<9)&(alpha>1/255)&((coords>=0)&(coords<size)).all(-1)
            i,k = np.where(use)
            pixel = coords[i,k]
            rows.append(pixel[:,0]+pixel[:,1]*size)
            parents.append(group[i])
            alphas.append(alpha[i,k].astype(np.float32))
    if not alphas:
        return Image.new("RGB",(size,size),"white")
    pixel, parent, alpha = map(np.concatenate,(rows,parents,alphas))
    order = np.lexsort((z[parent],pixel))
    pixel,parent,alpha = (x[order] for x in (pixel,parent,alpha))
    starts = np.r_[0,np.flatnonzero(pixel[1:]!=pixel[:-1])+1]
    counts = np.diff(np.r_[starts,len(pixel)])
    prefix = np.r_[0.,np.cumsum(np.log1p(-alpha),dtype=np.float64)]
    weight = alpha*np.exp(prefix[:-1]-np.repeat(prefix[starts],counts))
    background = np.exp(prefix[starts+counts]-prefix[starts])
    image = np.ones((size*size,3),np.float32)
    image[pixel[starts]] = np.add.reduceat(weight[:,None]*rgb[parent],starts,axis=0)+background[:,None]
    return Image.fromarray((image.reshape(size,size,3).clip(0,1)*255+.5).astype(np.uint8))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ply",type=Path)
    parser.add_argument("--size",type=int,default=288)
    args=parser.parse_args()
    arrays=scene(args.ply)
    angles=(0,32,72,132,180,-120,-65,-25)
    sheet=Image.new("RGB",(4*args.size,2*args.size),"white")
    for i,yaw in enumerate(angles):
        picture=render(*arrays,yaw,args.size)
        sheet.paste(picture,((i%4)*args.size,(i//4)*args.size))
        print("Rendered yaw",yaw,flush=True)
    sheet.save(args.ply.with_name("gaussian-turntable.jpg"),quality=94)

