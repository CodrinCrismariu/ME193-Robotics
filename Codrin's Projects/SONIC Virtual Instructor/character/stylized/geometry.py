"""Small surface builders used to model clay, hair locks, teeth and glass eyes."""
from collections import defaultdict
import json
import numpy as np
from scipy.interpolate import CubicSpline
import trimesh
from character.stylized.sculpt import OUT, morph, robot

def unit(x):
    x=np.asarray(x)
    return x / np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))

def grid(n, m, wrap=False):
    f=[]
    for i in range(n-1):
        for j in range(m if wrap else m-1):
            k=(j+1)%m
            f.extend(((i*m+j,(i+1)*m+j,i*m+k),(i*m+k,(i+1)*m+j,(i+1)*m+k)))
    return np.array(f, dtype=np.int32)

class Pieces:
    def __init__(self):
        self.parts=defaultdict(list)

    def add(self, name, rgba, vertices, faces, *, bone="head", shine=.07, gloss=.14, deform=True, outward=None):
        v=morph(np.asarray(vertices).reshape(-1,3)) if deform else np.asarray(vertices).reshape(-1,3)
        v=robot(v)
        f=np.asarray(faces,dtype=np.int32)
        if outward is not None:
            # Test local outwardness with a representative point. Closed objects subsequently get consistent normals.
            xyz=v[f]
            normal=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
            if np.sum(normal*(xyz.mean(1)-robot(np.asarray(outward).reshape(1,3))))<0:
                f=f[:,::-1]
        self.parts[(name,tuple(rgba),bone,shine,gloss)].append((v,f))

    def save(self):
        manifest=[]
        for (name,rgba,bone,shine,gloss),chunks in self.parts.items():
            vertices=[];faces=[];offset=0
            for v,f in chunks:
                vertices.append(v);faces.append(f+offset);offset+=len(v)
            mesh=trimesh.Trimesh(np.vstack(vertices),np.vstack(faces),process=False)
            mesh.fix_normals(multibody=True)
            # OBJ is used by both MuJoCo and desktop 3D tools.
            path=OUT/(name+".obj")
            path.write_text(trimesh.exchange.obj.export_obj(mesh,include_normals=True,digits=7),encoding="ascii")
            manifest.append(dict(name=name,rgba=list(rgba),bone=bone,shine=shine,gloss=gloss,
                                 vertices=len(mesh.vertices),triangles=len(mesh.faces)))
        return manifest

def ellipsoid(center, radii, rows=18, cols=32, exponent=1.):
    center=np.asarray(center);radii=np.asarray(radii)
    t=np.linspace(0,np.pi,rows)
    a=np.linspace(0,np.pi*2,cols,endpoint=False)
    p=np.stack(np.broadcast_arrays(np.sin(t[:,None])*np.cos(a),np.cos(t)[:,None],np.sin(t[:,None])*np.sin(a)),axis=-1)
    if exponent!=1:
        p=np.sign(p)*abs(p)**exponent
    return center+p.reshape(-1,3)*radii,grid(rows,cols,True)

def tube(points, radii, flat=1., steps=30, sides=9):
    points=np.asarray(points)
    t=np.linspace(0,1,steps)
    s=np.linspace(0,1,len(points))
    path=CubicSpline(s,points,axis=0,bc_type="natural")(t)
    tangent=unit(np.gradient(path,axis=0))
    radii=np.interp(t,np.linspace(0,1,len(radii)),radii)
    axis=np.tile([0.,0.,1.],(len(path),1))
    axis[np.abs(tangent[:,2])>.90]=[0.,1.,0.]
    lateral=unit(np.cross(tangent,axis));depth=unit(np.cross(lateral,tangent))
    angle=np.arange(sides)*np.pi*2/sides
    v=path[:,None]+radii[:,None,None]*(lateral[:,None]*np.cos(angle)[None,:,None] +
                                       depth[:,None]*np.sin(angle)[None,:,None]*flat)
    return v.reshape(-1,3),grid(steps,sides,True)

