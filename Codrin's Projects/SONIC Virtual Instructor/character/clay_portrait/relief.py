"""Integrate multiview normal predictions into a fitted clay face while preserving eye and lip seams."""
import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
import trimesh

from character.stylized.clay_fit import sample
from character.stylized.clay_surface import raster
from .normal_guides import PRIVATE


def unit(values):
    return values / np.maximum(1e-8,np.linalg.norm(values,axis=-1,keepdims=True))


def observed_normals(xyz, faces, normals, cameras, directory):
    observations = []
    weights = []
    camera_names=[]
    for camera in cameras:
        path = directory/(camera.name+".npz")
        if not path.is_file():
            continue
        with np.load(path) as data:
            directions = data["normal"].astype("f4")
        foreground = (camera.labels==3).astype("u1")
        clearance = cv2.distanceTransform(foreground,cv2.DIST_L2,5)
        xy = camera.project(xyz).astype("f4")
        h,w = camera.labels.shape
        raw_depth = (xyz @ camera.R[2]).astype("f4")
        _,_,depth = raster(xy,faces.astype("i4"),raw_depth,w,h)
        visible = np.clip(1-np.maximum(0,sample(depth,xy,cv2.INTER_NEAREST)-raw_depth)/.004,0,1)
        inside = (xy[:,0]>0)&(xy[:,1]>0)&(xy[:,0]<w-1)&(xy[:,1]<h-1)
        uv = camera.corrected(xyz) if camera.warp is not None else xy
        target = unit(sample(directions,uv) @ camera.R)
        alignment = np.einsum("ij,ij->i",normals,target)
        cosine = np.maximum(0,normals @ camera.R[2])
        quality = (cosine**3) * visible * inside * np.clip((sample(clearance,uv)-1.5)/5,0,1)
        quality *= np.clip((alignment-.27)/.43,0,1)
        if camera.name=="clay-reverse-0":
            quality *= 1.55
        observations.append(target.astype("f4"))
        weights.append(quality)
        camera_names.append(camera.name)
    if not weights:
        raise FileNotFoundError("Run clay_portrait.normal_guides first.")
    obs,weight=np.stack(observations),np.stack(weights)
    mean=unit(np.einsum("vn,vnc->nc",weight,obs))
    agreement=np.einsum("vnc,nc->vn",obs,mean)
    robust=weight*np.clip((agreement-.30)/.55,0,1)
    summed=robust.sum(0)
    mean=unit(np.einsum("vn,vnc->nc",robust,obs))
    return mean,np.clip(summed,0,1),camera_names


def integrate(xyz, faces, cameras, protected=None, directory=None, limit=.0026):
    directory=directory or PRIVATE/"clay-portrait/normals"
    mesh=trimesh.Trimesh(xyz,faces,process=False)
    normals=np.array(mesh.vertex_normals)
    target,support,names=observed_normals(xyz,faces,normals,cameras,directory)
    # A normal-graph displacement with gradient g has normal proportional to n-g.
    dot=np.einsum("ij,ij->i",target,normals)
    tangent=target-dot[:,None]*normals
    gradient=-tangent/np.maximum(dot[:,None],.40)
    gradient *= np.minimum(1,.85/np.maximum(.001,np.linalg.norm(gradient,axis=1)))[:,None]
    edges=mesh.edges_unique
    a,b=edges.T
    span=xyz[b]-xyz[a]
    steps=np.einsum("ij,ij->i",.5*(gradient[a]+gradient[b]),span)
    if protected is None:
        preserve=np.ones(len(xyz))
    else:
        distance=cKDTree(protected).query(xyz,workers=2)[0]
        t=np.clip((distance-.0012)/.0031,0,1)
        preserve=t*t*(3-2*t)
    evidence=support*preserve
    w=.5*(evidence[a]+evidence[b])
    # The screen term bounds low-frequency changes to the existing multiview fit.
    screen=.019+1.1*(1-preserve)**2+.12*(1-support)**2
    incidence=sparse.csr_matrix((np.tile([-1.,1.],len(a)),
           (np.repeat(np.arange(len(a)),2),edges.ravel())),shape=(len(a),len(xyz)))
    system=(incidence.T@sparse.diags(.05+w)@incidence+sparse.diags(screen)).tocsr()
    rhs=incidence.T@(w*steps)
    height,status=cg(system,rhs,rtol=5e-6,maxiter=350,M=sparse.diags(1/system.diagonal()))
    if status!=0:
        raise RuntimeError(f"Normal integration did not converge ({status})")
    height=limit*np.tanh(height/limit)*preserve
    output=xyz+normals*height[:,None]
    after=np.asarray(trimesh.Trimesh(output,faces,process=False).vertex_normals)
    valid=(support>.38)&(preserve>.80)
    def error(n):
        angle=np.rad2deg(np.arccos(np.einsum("ij,ij->i",n,target).clip(-1,1)))
        return float(np.average(angle[valid],weights=support[valid]))
    report=dict(views=names,compared_vertices=int(valid.sum()),mean_normal_error_before_deg=error(normals),
                mean_normal_error_after_deg=error(after),absolute_displacement_p95_mm=float(np.quantile(np.abs(height),.95)*1000),
                maximum_displacement_mm=float(np.abs(height).max()*1000))
    return output,report

