"""Fuse joint DA3 depth and confidence into a genuine multiview signed-distance surface."""
import argparse
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from threadpoolctl import threadpool_limits
import trimesh

from da3_head.fetch import OUT
from stylized.clay_surface import raster
from stylized.clay_views import CANDIDATE
from tripo_clay.orientation import outward_faces


def project(v,e,k):
    camera=v@e[:3,:3].T+e[:3,3]
    return camera[:,:2]/camera[:,2,None]*[k[0,0],k[1,1]] + k[:2,2], camera[:,2]


def sample2(array,xy):
    h,w=array.shape[:2];x=np.rint(xy[:,0]).astype("i4").clip(0,w-1);y=np.rint(xy[:,1]).astype("i4").clip(0,h-1)
    return array[y,x]


def export_cloud(data,pred,mode):
    points=[];colors=[];qconf=[]
    for image,mask,e,k,z,conf in zip(data["rgb"],data["masks"],pred["extrinsics"],pred["intrinsics"],pred["depth"],pred["depth_conf"]):
        keep=ndi.binary_erosion(mask,iterations=2)&(conf>=np.quantile(conf[mask],.12))
        yy,xx=np.where(keep[::2,::2]);yy*=2;xx*=2;dist=z[yy,xx]
        cam=np.c_[(xx-k[0,2])/k[0,0]*dist,(yy-k[1,2])/k[1,1]*dist,dist]
        world=(cam-e[:3,3])@e[:3,:3]
        reg=float(pred["raw_to_registered_scale"])*(world@pred["raw_to_registered_R"].T)+pred["raw_to_registered_t"]
        points.append(reg);colors.append(image[yy,xx]);qconf.append(conf[yy,xx])
    cloud=trimesh.PointCloud(np.concatenate(points),colors=np.concatenate(colors))
    cloud.export(OUT/f"{mode}-raw-point-cloud.ply")
    print(mode,"raw filtered points",len(cloud.vertices),flush=True)
    return len(cloud.vertices)


def signed_image(mask):
    return (ndi.distance_transform_edt(mask)-ndi.distance_transform_edt(~mask)).astype("f4")


def grid_axes(step):
    return [np.arange(lo,hi+step/2,step,dtype="f4") for lo,hi in ((-.148,.148),(-.171,.162),(-.190,.119))]


def blocks(axes):
    for i in range(0,len(axes[0]),5):
        stack=np.meshgrid(axes[0][i:i+5],axes[1],axes[2],indexing="ij")
        yield i,np.stack(stack,axis=-1).reshape(-1,3)


def surface(field,axes):
    space=tuple(float(x[1]-x[0]) for x in axes);v,f,_,_=marching_cubes(field,0,spacing=space,allow_degenerate=False)
    v+=np.array([x[0] for x in axes]);f=outward_faces(v,f)
    mesh=trimesh.Trimesh(v,f,process=False)
    groups=mesh.split(only_watertight=False)
    if len(groups)>1:mesh=max(groups,key=lambda x:x.area)
    if mesh.volume<0:mesh.invert()
    return mesh


def render_depth(mesh,e,k,sz):
    v=np.asarray(mesh.vertices,"f4");xy,z=project(v,e,k);ids,_,depth=raster(xy.astype("f4"),np.asarray(mesh.faces,"i4"),-z.astype("f4"),sz,sz)
    depth=-depth;depth[ids<0]=0
    return depth


def triangulate(data, return_ids=False):
    """Triangulate measured 2D face features using conditioned camera orbits with a 3-pixel rejection threshold."""
    chosen=[i for i,name in enumerate(data["names"]) if name in {"clay-reverse-0","clay-reverse-1","clay-right-1","clay-crown-0"}]
    pixels=[]
    for i in chosen:
        pt=np.load(CANDIDATE/"views"/(str(data["names"][i])+".npz"))["points"][:,:2]
        a=data["pixel_from_sheet"][i];pixels.append(pt@a[:,:2].T+a[:,2])
    ps=[data["K"][i]@data["E"][i,:3] for i in chosen]
    eq=[]
    for pt,p in zip(pixels,ps):eq.extend((pt[:,0,None]*p[2]-p[0],pt[:,1,None]*p[2]-p[1]))
    _,_,vec=np.linalg.svd(np.stack(eq,axis=1));v=vec[:,-1,:3]/vec[:,-1,3,None]
    err=np.stack([np.linalg.norm(project(v,data["E"][i],data["K"][i])[0]-pt,axis=1) for i,pt in zip(chosen,pixels)],axis=1)
    accepted=np.median(err,axis=1)<3.0
    return (v[accepted],np.flatnonzero(accepted)) if return_ids else v[accepted]


def depth_offsets(hull,measure,data,pred,sd):
    chosen={"clay-reverse-0","clay-reverse-1","clay-right-1","clay-crown-0"};result=[];stats=[]
    for name,e,k,d,conf,bound in zip(data["names"],data["E"],data["K"],pred["depth_registered_units"],pred["depth_conf"],sd):
        observed=render_depth(hull,e,k,d.shape[0]);ok=(bound>12)&(observed>0)&(conf>np.quantile(conf[bound>0],.4))
        delta=(observed-d)[ok];sil=float(np.median(delta))
        facial=None
        if name in chosen and len(measure):
            xy,z=project(measure,e,k);use=(sample2(bound,xy)>5)&(sample2(observed,xy)>0)
            facial=float(np.median(z[use]-sample2(d,xy)[use]))
        offset=float(np.clip(facial if facial is not None else sil,-.025,.025))
        result.append(offset);stats.append(dict(view=str(name),silhouette_offset=sil,triangulated_face_offset=facial,applied_offset=offset,
            hull_median_abs_depth_error=float(np.median(np.abs(delta)))))
    return np.array(result,"f4"),stats


def confidence_terms(depth,confidence,mask,k):
    m=ndi.binary_erosion(mask,iterations=2)
    nearest=ndi.distance_transform_edt(~m,return_distances=False,return_indices=True)
    z=ndi.gaussian_filter(depth[tuple(nearest)],1.0)
    gy,gx=np.gradient(z);angle=1/np.sqrt(1+(gx*k[0,0]/z)**2+(gy*k[1,1]/z)**2)
    strength=np.sqrt(np.clip(confidence/np.median(confidence[m]),.05,2.5))
    return (np.maximum(.14,angle)**1.5*strength).astype("f4")


def colorize(mesh,data):
    """Bake a single fixed vertex color by depth-buffered, facing-weighted projection of the input RGBs."""
    v=np.asarray(mesh.vertices,"f4");n=np.asarray(mesh.vertex_normals,"f4");sh=data["rgb"].shape[1]
    eall=data["E"];kall=data["K"];colors=data["rgb"];masks=data["masks"]
    total=np.zeros((len(v),3),"f4");sw=np.zeros(len(v),"f4");mw=sw.copy();fallback=np.zeros_like(total)
    for i,(e,k,im,mask) in enumerate(zip(eall,kall,colors,masks)):
        xy,z=project(v,e,k);db=render_depth(mesh,e,k,sh);surface_z=sample2(db,xy)
        center=-e[:3,:3].T@e[:3,3];r=center-v;r/=np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-8)
        angle=np.maximum(0,(n*r).sum(axis=1));inside=sample2(signed_image(mask),xy)
        normal_view=angle**5
        if i==0:normal_view*=2.8
        w=normal_view*np.clip((inside+1)/5,0,1)*np.clip(1-np.abs(surface_z-z)/.009,0,1)
        # When an illustrated boundary falls off this surface, extend its nearest actual foreground color.
        near=ndi.distance_transform_edt(~mask,return_distances=False,return_indices=True);col=sample2(im[tuple(near)],xy).astype("f4")
        total+=col*w[:,None];sw+=w
        backup=angle**4*np.exp(-np.maximum(-inside,0)/15);take=backup>mw;fallback[take]=col[take];mw[take]=backup[take]
    rgb=np.where(sw[:,None]>.0002,total/np.maximum(sw[:,None],1e-9),fallback)
    return np.clip(rgb,0,255).astype("u1")


def export(mesh,colors,name):
    mesh.visual.vertex_colors=colors;mesh.export(OUT/(name+"-native.ply"))
    # PLY stores familiar display RGB. glTF COLOR_0 multiplies a material in linear light.
    srgb=colors.astype("f4")/255
    lin=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    values=np.rint(np.clip(lin,0,1)*255).astype("u1")
    glb=trimesh.Trimesh(mesh.vertices,mesh.faces,process=False,vertex_normals=mesh.vertex_normals,vertex_colors=values)
    scene=glb.scene()
    def material(spec):
        spec["materials"]=[{"name":"Projected clay illustrations","doubleSided":False,"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":.95}}]
        spec["meshes"][0]["primitives"][0]["material"]=0
    (OUT/(name+".glb")).write_bytes(trimesh.exchange.gltf.export_glb(scene,tree_postprocessor=material))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--size",type=int,default=336)
    parser.add_argument("--step",type=float,default=.0021);args=parser.parse_args()
    data=np.load(OUT/f"inputs-{args.size}.npz");pred=np.load(OUT/f"conditioned-{args.size}.npz")
    cloud_counts={"conditioned":export_cloud(data,pred,"conditioned")}
    free_archive=OUT/f"free-{args.size}.npz"
    if free_archive.exists():
        cloud_counts["free"]=export_cloud(data,np.load(free_archive),"free")
    sd=np.stack([signed_image(m) for m in data["masks"]])
    bottoms=[int(np.where(m)[0].max()) for m in data["masks"]]
    axes=grid_axes(args.step);shape=tuple(map(len,axes));hullfield=np.zeros(shape,"f4")
    for i,xyz in blocks(axes):
        residual=[]
        for index,(e,k) in enumerate(zip(data["E"],data["K"])):
            uv,z=project(xyz,e,k);margin=sample2(sd[index],uv)*z/k[0,0]
            if index>=7:margin[uv[:,1]>bottoms[index]-3]=.10
            residual.append(-margin)
        sorted_margin=np.sort(residual,axis=0)
        # A single inconsistent drawing can move a silhouette by several pixels.
        sdf=.38*sorted_margin[-1]+.62*sorted_margin[-2]
        hullfield[i:i+5]=sdf.reshape(hullfield[i:i+5].shape)
    hull=surface(ndi.gaussian_filter(hullfield,.6),axes)
    measured=triangulate(data)
    offsets,statistics=depth_offsets(hull,measured,data,pred,sd)
    print("Visual hull",len(hull.faces),"triangulated facial points",len(measured),"offsets",np.round(offsets,3),flush=True)
    weights=np.stack([confidence_terms(d,c,m,k) for d,c,m,k in zip(pred["depth_registered_units"],pred["depth_conf"],data["masks"],data["K"])])
    fields={kind:np.empty(shape,"f4") for kind in ("raw","aligned")}
    trunc=.021
    for i,xyz in blocks(axes):
        base=hullfield[i:i+5].ravel();acc={k:np.zeros(len(xyz),"f4") for k in fields};wt={k:np.zeros(len(xyz),"f4") for k in fields}
        for j,(e,k,d,w) in enumerate(zip(data["E"],data["K"],pred["depth_registered_units"],weights)):
            xy,z=project(xyz,e,k);r=sample2(d,xy)-z;bound=sample2(sd[j],xy);confidence=sample2(w,xy)*np.clip((bound-1)/8,0,1)
            for kind in fields:
                distance=r+(offsets[j] if kind=="aligned" else 0)
                strength=confidence*np.clip((distance+trunc)/(.34*trunc),0,1)
                acc[kind]+=np.clip(distance,-trunc,trunc)*strength;wt[kind]+=strength
        for kind in fields:
            measured_sdf=np.where(wt[kind]>.15,acc[kind]/np.maximum(wt[kind],1e-7),-trunc)
            # A soft silhouette envelope caps unsupported volume; DA3 supplies the observed surface depth.
            combined=np.maximum(base-.0018,measured_sdf)
            fields[kind][i:i+5]=combined.reshape(fields[kind][i:i+5].shape)
    export(hull,np.full((len(hull.vertices),3),154,"u1"),"silhouette-hull")
    results={}
    for kind,field in fields.items():
        mesh=surface(ndi.gaussian_filter(field,.65),axes);colors=colorize(mesh,data);export(mesh,colors,"da3-"+kind)
        zerr=[];iou=[]
        for idx,(e,k,m,z,conf) in enumerate(zip(data["E"],data["K"],data["masks"],pred["depth_registered_units"],pred["depth_conf"])):
            output=render_depth(mesh,e,k,args.size);keep=(output>0)&m&(sd[idx]>7)
            zerr.append(float(np.median(np.abs(output[keep]-z[keep]-(offsets[idx] if kind=="aligned" else 0)))))
            if idx<7:iou.append(float(np.sum((output>0)&m)/np.sum((output>0)|m)))
        results[kind]=dict(vertices=len(mesh.vertices),triangles=len(mesh.faces),watertight=bool(mesh.is_watertight),
            volume=float(mesh.volume),bounds=mesh.bounds.tolist(),median_source_silhouette_iou=float(np.median(iou)),
            median_source_depth_residual_in_registered_units=float(np.median(zerr)),per_view_depth_residual=zerr)
        print(kind,results[kind],flush=True)
    (OUT/"fusion.json").write_text(json.dumps({"method":"confidence- and visibility-weighted projective TSDF of nine jointly inferred depth maps bounded by observed silhouettes",
        "coordinate_unit":"registration convention only", "conditioned_and_free_point_counts":cloud_counts,"triangulated_2d_face_anchors":len(measured),"input_shape":list(shape),
        "voxel_spacing":args.step,"truncation":trunc,"depth_alignment":statistics,"results":results},indent=2)+"\n")


if __name__=="__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(2):main()

