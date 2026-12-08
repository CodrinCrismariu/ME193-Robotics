"""Check a native textured Atlas mesh against the calibrated input views and reserved illustration."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import trimesh

from character.external_likeness.atlas_splat_orbit import Camera, DARK, RUB_TO_RDF, heldout_face_error, labelled_font, normalized, orbit
from character.external_likeness.source import colorspace_factor, read
from character.stylized.clay_surface import raster


@dataclass
class MaterialPart:
    xyz: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    uv: np.ndarray | None
    tex: np.ndarray | None
    vertex: np.ndarray | None
    color: np.ndarray


def texture_colors(tex, uv):
    h, w = tex.shape[:2]
    uv = np.rint(np.clip(uv, 0, 1) * [w-1,h-1]).astype("i4")
    return tex[h-1-uv[:,1],uv[:,0],:3]


def render(parts, cam, height):
    k = cam.intrinsics
    scale = height/k["height"]
    width = round(scale*k["width"])
    depth = np.zeros((height,width),"f4")
    image = np.full((height,width,3),DARK,dtype="u1")
    relief = image.copy()
    rot = np.stack((cam.right,cam.up,cam.outward)).T
    light = normalized(np.array([-.46,.52,.73]))
    for part in parts:
        loc = ((part.xyz-cam.position) @ rot).astype("f4")
        z = -loc[:,2]
        faces = part.triangles[(z[part.triangles]>.01).all(1)]
        if not len(faces):
            continue
        safe = np.maximum(z,.01)
        pix = (loc[:,:2]/safe[:,None]*[k["fx"],-k["fy"]] + [k["cx"],k["cy"]])*scale
        ids, bary, invz = raster(pix.astype("f4"),faces,(1./safe).astype("f4"),width,height)
        hit = (ids>=0)&(invz>depth)
        tri = faces[ids[hit]]
        w = bary[hit] / z[tri]
        w /= np.maximum(w.sum(1,keepdims=True),1e-12)
        if part.tex is not None:
            uv = np.einsum("ni,nij->nj",w,part.uv[tri])
            rgb = texture_colors(part.tex,uv).astype("f4")*part.color
        elif part.vertex is not None:
            rgb = np.einsum("ni,nij->nj",w,part.vertex[tri,:3])*part.color
        else:
            rgb = 255*part.color
        image[hit] = np.rint(np.clip(rgb,0,255)).astype("u1")
        n = normalized(np.einsum("ni,nij->nj",w,part.normals[tri])) @ rot
        n[n[:,2]<0] *= -1
        tone = .35+.65*np.maximum(0,n@light)
        relief[hit] = np.rint(tone[:,None]*[215,206,193]).astype("u1")
        depth[hit] = invz[hit]
    return Image.fromarray(image), Image.fromarray(relief), depth>0


def board(rows, output):
    width = max(sum(im.width for im,_ in row) for row in rows)
    height = sum(max(im.height for im,_ in row)+32 for row in rows)
    page = Image.new("RGB",(width,height),DARK)
    draw = ImageDraw.Draw(page)
    y=0
    for row in rows:
        x=0
        for im,label in row:
            page.paste(im,(x,y))
            draw.text((x+7,y+im.height+5),label,font=labelled_font(16),fill="white")
            x+=im.width
        y+=max(im.height for im,_ in row)+32
    page.save(output,quality=94)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb",type=Path)
    parser.add_argument("posed",type=Path)
    parser.add_argument("fused",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--coordinates",choices=["rub","rdf","depth"],default="rub")
    parser.add_argument("--heldout-camera",type=Path)
    parser.add_argument("--heldout-image",type=Path)
    parser.add_argument("--orbit-frames",type=int,default=0)
    parser.add_argument("--orbit-height",type=int,default=576)
    parser.add_argument("--fps",type=int,default=24)
    args=parser.parse_args()
    if bool(args.heldout_camera) != bool(args.heldout_image):
        parser.error("Supply both the reserved camera and its reference.")
    if args.orbit_frames < 0 or args.orbit_height < 32 or args.fps < 1:
        parser.error("Use a nonnegative frame count, positive fps and a height of at least 32.")
    args.output.mkdir(parents=True,exist_ok=True)
    reg=json.loads((args.fused/"fusion.json").read_text())["registration"]
    r=np.asarray(reg["first_camera_to_world_rotation"])
    origin=np.asarray(reg["world_origin"])
    factor=reg["viewfinder_units_per_display_unit"]
    reference=trimesh.load(args.fused/"atlas-depth-head.glb",force="mesh",process=False)
    tree=cKDTree(reference.vertices)
    parts=[]; stats=[]
    for item in read(args.glb):
        xyz=item.xyz.astype("f4")
        if args.coordinates=="rdf":
            xyz=xyz*RUB_TO_RDF
        elif args.coordinates=="depth":
            xyz=xyz@r.T*factor+origin
        weighted = trimesh.Trimesh(xyz,item.faces,process=False)
        tex=np.asarray(item.image) if item.image else None
        parts.append(MaterialPart(xyz,item.faces,weighted.vertex_normals.astype("f4"),item.uv,tex,
                                  item.vertex_color,colorspace_factor(item.rgba)[:3]))
        local=(xyz-origin)@r/factor
        sample=local[::max(1,len(local)//10000)]
        d=tree.query(sample,k=1,workers=2)[0]
        stats.append(dict(name=item.name,vertices=len(xyz),triangles=len(item.faces),
                          texture_resolution=list(item.image.size) if item.image else None,
                          raw_bounds=[item.xyz.min(0).tolist(),item.xyz.max(0).tolist()],
                          median_distance_to_fused_surface=float(np.median(d)),
                          p90_distance_to_fused_surface=float(np.quantile(d,.90))))
    with ZipFile(args.posed) as archive:
        frames=json.loads(archive.read("scene.json"))["frames"]
        cams=[Camera.from_frame(f) for f in frames]
        source=[]; painted=[]; neutral=[]
        for idx,label in ((0,"Front"),(1,"Three-quarter"),(2,"Profile"),(3,"Rear")):
            image,gray,_=render(parts,cams[idx],320)
            with archive.open(frames[idx]["imageAsset"]["url"]) as stream:
                illustration=Image.open(stream).convert("RGB").resize(image.size,Image.Resampling.LANCZOS)
            source.append((illustration,label+" input"))
            painted.append((image,"Studio texture"))
            neutral.append((gray,"Neutral geometry"))
        board([source,painted,neutral],args.output/"mesh-source-views.jpg")
    colors=[]; gray=[]
    for angle in (0,45,90,135,180,225,270,315):
        im,relief,_=render(parts,orbit(cams,angle),352)
        colors.append((im,f"{angle} degrees"))
        gray.append((relief,f"{angle} degrees"))
    board([colors[:4],colors[4:]],args.output/"mesh-angles.jpg")
    board([gray[:4],gray[4:]],args.output/"mesh-neutral-angles.jpg")
    face_error=None
    if args.orbit_frames:
        intr=cams[0].intrinsics
        size=(round(args.orbit_height*intr["width"]/intr["height"]),args.orbit_height)
        if any(length%2 for length in size):
            parser.error("A YUV 4:2:0 movie requires even pixel dimensions.")
        movie=imageio_ffmpeg.write_frames(str(args.output/"native-mesh-orbit.mp4"),size,fps=args.fps,quality=None,
            codec="libx264",output_params=["-crf","18","-threads","2","-movflags","+faststart"],macro_block_size=2)
        movie.send(None)
        try:
            for i in range(args.orbit_frames):
                frame=render(parts,orbit(cams,360.*i/args.orbit_frames),args.orbit_height)[0]
                movie.send(frame.tobytes())
                if i%24==0:
                    print(f"Rendered native mesh frame {i+1}/{args.orbit_frames}",flush=True)
        finally:
            movie.close()
    if args.heldout_camera:
        obj=json.loads(args.heldout_camera.read_text())
        rot=np.asarray(obj["rotation_rub_columns"]).T
        cam=Camera(np.asarray(obj["position_rub"]),*rot,obj["intrinsics"])
        im,relief,mask=render(parts,cam,480)
        reference_image=Image.open(args.heldout_image).convert("RGB")
        guide=reference_image.resize(im.size,Image.Resampling.LANCZOS)
        board([[(guide,"Reserved clay illustration"),(im,"Native Atlas mesh"),(relief,"Native surface relief")]],
              args.output/"mesh-heldout.jpg")
        from character.external_likeness.align import detector
        from character.external_likeness.compare_generators import face_pixels
        with detector() as face:
            raw=np.asarray(reference_image)
            face_error=heldout_face_error(raw,np.asarray(im),face_pixels(raw,face))
    with args.glb.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    report=dict(file=args.glb.name,bytes=args.glb.stat().st_size,sha256=digest,coordinates=args.coordinates,
                parts=stats,registered_against=args.fused.name,
                coordinates_note="Spatial residuals use the display units of the independently fused Atlas depth surface.")
    if args.orbit_frames:
        report["orbit"]=dict(frames=args.orbit_frames,fps=args.fps,size=list(size),
                             material="Baked texture sampled without additional scene lights.")
    if face_error is not None:
        report["heldout_inner_face_mean_absolute_rgb_error_8bit"]=face_error
    (args.output/"mesh-inspection.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report))


if __name__=="__main__":
    main()
