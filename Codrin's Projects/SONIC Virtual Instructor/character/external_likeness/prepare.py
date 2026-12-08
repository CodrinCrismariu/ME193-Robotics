"""Fit an external generator mesh into the instructor rig while preserving its source-space geometry."""
import argparse
import hashlib
import json
import os

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
from pathlib import Path
import numpy as np
from PIL import Image

from character.external_likeness import source
from character.external_likeness.align import ROOT,auto,donor_landmarks,matrix_fit
from character.external_likeness.skin import Transfer,write
from character.external_likeness.articulate import articulate
from character.external_likeness.neck import create as neck_continuation
from character.external_likeness.texture import bake

BASE=ROOT/"assets/likeness/private/external-clay"
DONOR=ROOT/"assets/likeness/private/stylized/image-reconstruction/clay-head.skn"


def apply(xyz,matrix):
    return xyz@matrix[:3,:3].T+matrix[:3,3]


def preparation(args):
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    parts=source.read(args.source)
    allpoints=None;target=donor_landmarks()
    if args.posed_world and not args.posed_context:
        raise ValueError("Studio world coordinates require the exported posed-context ZIP.")
    if args.posed_context and len(parts)!=1:
        raise ValueError("Atlas camera projection requires one external surface.")
    if args.posed_context and not (args.transform or args.anchors):
        from character.external_likeness.atlas_material import register
        mat,registration,allpoints=register(parts[0],args.posed_context,out,args.posed_world)
    elif args.anchors:
        record=json.loads(args.anchors.read_text())
        keys=[int(k) for k in record if int(k) in target]
        if len(keys)<7:raise ValueError("At least seven matching, well-distributed facial landmarks are needed.")
        src=np.asarray([record[str(k)] for k in keys])
        mat,err,ok=matrix_fit(src,np.stack([target[i] for i in keys]))
        allpoints=np.full((468,3),np.nan)
        for k in keys:allpoints[k]=record[str(k)]
        registration=dict(method="Supplied external source landmarks",features=len(keys),retained=int(ok.sum()),
                          median_error_mm=float(np.median(err)*1000))
    elif args.transform:
        mat=np.asarray(json.loads(args.transform.read_text()),float)
        if mat.shape!=(4,4) or not np.allclose(mat[3],[0,0,0,1]):raise ValueError("Expected a homogeneous 4x4 transform.")
        singular=np.linalg.svd(mat[:3,:3],compute_uv=False)
        if not np.allclose(singular,singular[0],rtol=1.e-4) or np.linalg.det(mat[:3,:3])<=0:
            raise ValueError("Expected a proper rotation and uniform scaling.")
        registration=dict(method="Supplied source-to-G1 similarity transform")
        measured=args.transform.with_name("registration.json")
        if measured.is_file():registration["measured_fit"]=json.loads(measured.read_text(encoding="utf-8"))
        archive=args.transform.with_name("source-anchors.npz")
        if archive.is_file():
            with np.load(archive,allow_pickle=False) as cached:allpoints=cached["xyz"]
    else:
        mat,registration,allpoints=auto(parts,target,args.front,args.up,out)
    supplied_eyes=None
    if args.source_detail:
        with np.load(args.source_detail,allow_pickle=False) as a:
            reference=a["faces"]
            same=np.array_equal(parts[0].faces,reference) or np.array_equal(parts[0].faces,reference[:,[0,2,1]])
            if len(parts)!=1 or not same or not np.allclose(parts[0].xyz,a["vertices_gltf"],atol=1e-6):
                raise ValueError("The source landmark and eyelid measurements do not match this exact generated mesh.")
            allpoints=a["mp_landmarks_gltf"]
            supplied_eyes={side:a[side+"_eye"] for side in ("left","right")}
    aligned_points=None if allpoints is None else apply(allpoints,mat)
    (out/"similarity.json").write_text(json.dumps(mat.tolist(),indent=2),encoding="utf-8")
    if allpoints is not None:np.savez_compressed(out/"source-anchors.npz",xyz=allpoints)
    donor=Transfer(DONOR);surfaces=[];supports=[];vertices=0;triangles=0
    if args.main_component and len(parts)!=1:
        raise ValueError("Select the principal component only on a single-material external mesh.")
    masks=[]
    for part in parts:
        mask=np.ones(len(part.faces),dtype=bool)
        if args.main_component:
            import trimesh
            mesh=trimesh.Trimesh(part.xyz,part.faces,process=False)
            labels=trimesh.graph.connected_component_labels(mesh.face_adjacency,node_count=len(mesh.faces))
            mask=labels==np.argmax(np.bincount(labels))
        if args.neck_cut is not None:
            heights=apply(part.xyz,mat)[:,2]
            mask&=np.min(heights[part.faces],axis=1)>=args.neck_cut
        masks.append(mask)
    floor=min(float(np.min(apply(part.xyz,mat)[part.faces[mask],2])) for part,mask in zip(parts,masks) if mask.any())
    # In a bust cropped by its generator, place the cutoff just inside the
    # polo. The source's rest geometry and relative facial pivots stay intact.
    drop=float(np.clip(floor+.040,0,.045))
    donor.bind[donor.names.index("torso_link"),2]+=drop
    for i,item in enumerate(parts):
        pos=apply(item.xyz,mat).astype("f4");weights,distance=donor.weights(pos)
        original=pos[item.faces].astype("f8")
        volume=float(np.einsum("ij,ij->",original[:,0],np.cross(original[:,1],original[:,2]))/6)
        reverse=volume < -1.e-10
        mask=masks[i].copy()
        if not args.keep_bust:
            mask&=donor.dressable(pos,distance)[item.faces].all(1)
        faces=item.faces[mask]
        if not len(faces):continue
        used,remap=np.unique(faces,return_inverse=True)
        f=remap.reshape(-1,3).astype("i4")
        pos=pos[used];w=weights[used]
        f,original,w,facial=articulate(pos,f,w,aligned_points,donor.names,continuous=args.continuous_lips,
                                      weld_uv=args.join_uv_seams)
        used=used[original];pos=pos[original]
        if supplied_eyes is not None:
            for side,mask_eye in supplied_eyes.items():
                val=mask_eye[used].clip(0,1)
                w*=1-val[:,None];w[:,donor.names.index("sculpt_eye_"+side)]+=val
        label=f"surface-{i:02d}";details={};color=item.rgba.copy()
        if args.color_uv:
            if len(parts)!=1 or not args.color_image:raise ValueError("An external UV/color override requires one source mesh and its paired atlas.")
            with np.load(args.color_uv,allow_pickle=False) as atlas:
                reference=atlas["faces"] if "faces" in atlas else item.faces
                flip_uv=not np.array_equal(reference,item.faces)
                if flip_uv and not np.array_equal(reference[:,[0,2,1]],item.faces):
                    raise ValueError("The supplied UV package does not describe the triangles of this generator output.")
                get="face_uv" if "face_uv" in atlas else "uv"
                sides=atlas[get][mask]
                if flip_uv:sides=sides[:,[0,2,1]]
            if sides.shape!=(len(f),3,2):raise ValueError("Expected source UVs at every original triangle corner.")
            keys=np.column_stack((f.ravel(),np.rint(sides.reshape(-1,2)*1.e7).astype(int)))
            _,first,ix=np.unique(keys,axis=0,return_index=True,return_inverse=True)
            ids=f.ravel()[first];f=ix.reshape(-1,3).astype("i4");uv=sides.reshape(-1,2)[first]
            texture=Image.open(args.color_image).convert("RGBA");color=np.ones(4)
            pos=pos[ids];w=w[ids];details=dict(supplied_atlas=args.color_image.name)
        elif args.appearance=="approved-views":
            ids,f,uv,texture,details=bake(pos,f,aligned_points,args.size,
                                          posed_context=args.posed_context,source_xyz=item.xyz[used],world_coordinates=args.posed_world)
            pos=pos[ids];w=w[ids];color=np.ones(4)
        else:
            local=source.Part(item.name,pos,f,item.uv[used] if item.uv is not None else None,item.image,item.rgba,
                              item.vertex_color[used] if item.vertex_color is not None else None)
            uv,texture,corner=source.original_color_texture(local,f)
            if corner is not None:
                pos=pos[corner];w=w[corner]
                f=np.arange(len(corner),dtype="i4").reshape(-1,3)
        if texture is not None:texture.save(out/(label+".png"))
        if reverse:f=f[:,[0,2,1]]
        write(out/(label+".skn"),pos,f,uv,w,donor.names,donor.bind)
        if not supports:
            support=neck_continuation(out,pos,f,uv,texture,color,w,donor)
            if support:supports.append(support)
        face_indices=None
        if not mask.all():
            face_indices=label+"-source-faces.npy"
            np.save(out/face_indices,np.flatnonzero(mask).astype(np.int32))
        surfaces.append(dict(source_face_indices=face_indices,name=item.name,stem=label,texture=label+".png" if texture is not None else None,
                             linear_rgba=list(map(float,color)),mesh_vertices=len(pos),triangles=len(f),
                             original_triangles=len(item.faces),texture_projection=details,face_binding=facial,
                             source_signed_volume_in_rig_m3=volume,winding_reversed=reverse))
        vertices+=len(pos);triangles+=len(f)
    if not surfaces:raise ValueError("No generator triangles fell in the registered head and neck region.")
    metadata=dict(format=1,generator=args.generator,original_mesh=args.source.name,
                  source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),registration=registration,
                  similarity=mat.tolist(),geometry="Original external generator triangles under one uniform similarity",
                  appearance=args.appearance,vertices=vertices,triangles=triangles,bones=donor.names,
                  surfaces=surfaces,collar_support=supports,presentation_head_lowering_m=drop)
    if args.source_baked:metadata["source_baked_appearance"]=True
    if args.main_component or args.neck_cut is not None:
        metadata.update(geometry="Registered subset of original external generator triangles under one uniform similarity",
                        surface_selection=dict(principal_connected_component=bool(args.main_component),
                                               lower_cut_in_head_frame_m=args.neck_cut,
                                               original_triangles=sum(len(part.faces) for part in parts),
                                               retained_triangles=triangles))
    (out/"external.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    if args.fit_mouth:
        from character.external_likeness.oral import fit
        fit(out)
    print(args.generator,vertices,triangles,registration,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",type=Path)
    p.add_argument("--output",type=Path,required=True);p.add_argument("--generator",required=True)
    p.add_argument("--appearance",choices=("source","approved-views"),default="source")
    p.add_argument("--size",type=int,default=2048);p.add_argument("--keep-bust",action="store_true")
    p.add_argument("--posed-world",action="store_true",help="Input geometry is in the original Atlas Studio RUB world frame.")
    p.add_argument("--source-baked",action="store_true",help="Use the input asset’s baked emissive appearance for its fitted head material.")
    p.add_argument("--posed-context",type=Path,help="World Labs posed-context ZIP for exact perspective projection on its fused mesh.")
    p.add_argument("--join-uv-seams",action="store_true",help="Use exactly coincident surface positions to trace a lip edge across texture islands while retaining the original UVs.")
    p.add_argument("--continuous-lips",action="store_true",help="Carry adjacent source triangles with their corresponding lip along the existing mouth edge chain.")
    p.add_argument("--fit-mouth",action="store_true",help="Fit a separate oral recess behind this source mesh’s measured lip line.")
    p.add_argument("--main-component",action="store_true",help="Keep the largest connected triangle surface of a single-material input.")
    p.add_argument("--neck-cut",type=float,help="Keep complete original triangles above this height in the registered head frame, in metres.")
    p.add_argument("--color-uv",type=Path);p.add_argument("--color-image",type=Path)
    p.add_argument("--source-detail",type=Path)
    p.add_argument("--front",choices=["auto","+x","-x","+y","-y","+z","-z"],default="auto")
    p.add_argument("--up",choices=["+x","-x","+y","-y","+z","-z"],default="+y")
    a=p.add_mutually_exclusive_group();a.add_argument("--anchors",type=Path);a.add_argument("--transform",type=Path)
    preparation(p.parse_args())
