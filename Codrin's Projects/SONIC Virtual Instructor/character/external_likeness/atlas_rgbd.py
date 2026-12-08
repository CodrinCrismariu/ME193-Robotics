"""Fuse a downloaded World Labs Viewfinder posed-context ZIP into a colored head mesh locally."""
import argparse
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
import cv2
import numpy as np
from PIL import Image, ImageDraw
from character.external_likeness.compare_generators import font
from scipy import ndimage
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
import trimesh

from da3_head.fuse import blocks, confidence_terms, project, sample2, signed_image, surface
from character.stylized.clay_surface import raster

ROOT = Path(__file__).resolve().parents[2]


def foreground(rgb):
    # The exported RGB keeps the flat matte used for all nine clay input images.
    background = np.median(rgb[:8, :8], axis=(0, 1))
    distance = np.linalg.norm(rgb.astype("f4") - background, axis=2)
    labels, count = ndimage.label(ndimage.binary_closing(distance > 24, iterations=2))
    if not count:
        raise ValueError("No visible head on the common matte")
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    return ndimage.binary_fill_holes(labels == areas.argmax())


def read_views(path):
    views, clouds = [], []
    with ZipFile(path) as archive:
        scene = json.loads(archive.read("scene.json"))
        for frame in scene["frames"]:
            camera = frame["camera"]
            params, pose = camera["intrinsics"], camera["extrinsics"]
            if pose["coordinateSystem"] != "rub":
                raise ValueError("Expected a World Labs right/up/back camera")
            name = frame["imageAsset"]["url"]
            rgb = np.asarray(Image.open(io.BytesIO(archive.read(name))).convert("RGB"))
            depth_data = archive.read(frame["depth"]["depthAsset"]["url"])
            depth = cv2.imdecode(np.frombuffer(depth_data, np.uint8), cv2.IMREAD_UNCHANGED)
            conf_data = archive.read(frame["depth"]["confidenceAsset"]["url"])
            confidence = np.asarray(Image.open(io.BytesIO(conf_data)).convert("L"), dtype="f4") / 255
            if depth is None or depth.shape != rgb.shape[:2] or confidence.shape != depth.shape:
                raise ValueError(f"Unaligned RGB, depth or confidence for {name}")
            k = np.array([[params["fx"],0,params["cx"]],[0,params["fy"],params["cy"]],[0,0,1]], "f4")
            rot = Rotation.from_quat(pose["quaternion"]).as_matrix()
            center = np.asarray(pose["position"])
            mask = foreground(rgb)
            measured = np.isfinite(depth) & (depth>0)
            valid = mask & measured & (confidence > .45)
            # Atlas marks unknown rays with nonfinite depth. Their weight must stay
            # zero even when a face vertex projects just outside the object.
            nearest = ndimage.distance_transform_edt(~measured,return_distances=False,return_indices=True)
            depth = depth[tuple(nearest)]
            confidence = np.where(measured,confidence,0)
            y,x = np.where(valid[::4,::4])
            y,x = y*4,x*4
            z = depth[y,x]
            rub = np.stack(((x-k[0,2])*z/k[0,0], -(y-k[1,2])*z/k[1,1], -z),axis=1)
            clouds.append(rub @ rot.T + center)
            views.append(dict(name=name,rgb=rgb,mask=mask,k=k,rot=rot,center=center,
                              depth=depth,conf=confidence,measured=measured))
    if len(views) < 3:
        raise ValueError("This object reconstruction requires overlapping views around the head")
    # Use the frontal input's axes. The median point and robust extent only set display scale.
    first = views[0]["rot"]
    cloud = np.concatenate(clouds)
    origin = np.median(cloud, axis=0)
    oriented = (cloud-origin) @ first
    low, high = np.quantile(oriented,[.002,.998],axis=0)
    height = float(high[1]-low[1])
    for item in views:
        camera = np.diag([1.,-1.,-1.]) @ item["rot"].T
        item["e"] = np.column_stack((camera @ first,camera @ (origin-item["center"])/height)).astype("f4")
        item["depth"] = item["depth"]/height
        item["margin"] = signed_image(item["mask"])
        item["weight"] = confidence_terms(item["depth"],item["conf"],item["mask"],item["k"])*item["measured"]
    transform = dict(first_camera_to_world_rotation=first.tolist(),world_origin=origin.tolist(),
                     viewfinder_units_per_display_unit=height)
    return views,np.stack((low,high))/height,transform


def fuse(views, bounds, resolution):
    low, high = bounds + np.array([[-.065],[.065]])
    spacing = float(max(high-low)/resolution)
    axes = [np.arange(lo, hi+spacing, spacing, dtype="f4") for lo,hi in zip(low,high)]
    shape = tuple(map(len,axes))
    field = np.empty(shape,"f4")
    truncation = .055
    for i,xyz in blocks(axes):
        total = np.zeros(len(xyz),"f4")
        weights = np.zeros_like(total)
        boundaries = []
        for view in views:
            xy,z = project(xyz,view["e"],view["k"])
            margin = sample2(view["margin"],xy)
            diff = sample2(view["depth"],xy) - z
            w = sample2(view["weight"],xy) * np.clip((margin-1)/7,0,1)
            w *= np.clip((diff+truncation)/(.4*truncation),0,1)
            total += np.clip(diff,-truncation,truncation)*w
            weights += w
            boundaries.append(-margin*z/view["k"][0,0])
        order = np.partition(np.stack(boundaries),-2,axis=0)
        outline = .30*order[-1] + .70*order[-2]
        measured = np.where(weights>.13,total/np.maximum(weights,1e-8),-truncation)
        values = np.maximum(outline-.006,measured)
        field[i:i+5] = values.reshape(field[i:i+5].shape)
    return surface(ndimage.gaussian_filter(field,.65),axes),spacing


def appearance(mesh, views):
    xyz = np.asarray(mesh.vertices,"f4")
    normals = np.asarray(mesh.vertex_normals,"f4")
    faces = np.asarray(mesh.faces,"i4")
    accumulated = np.zeros_like(xyz)
    weights = np.zeros(len(xyz),"f4")
    best = np.zeros_like(weights)
    backup = np.zeros_like(xyz)
    metrics = []
    for i,view in enumerate(views):
        e,k = view["e"],view["k"]
        uv,z = project(xyz,e,k)
        h,w = view["depth"].shape
        ids,_,negative_z = raster(uv.astype("f4"),faces,-z.astype("f4"),w,h)
        visible = ids>=0
        depth = -negative_z
        mask = view["mask"]
        good = visible & mask & (view["margin"]>8) & (view["conf"]>.55)
        metrics.append(dict(view=view["name"],
            silhouette_iou=float((visible & mask).sum()/(visible | mask).sum()),
            median_absolute_depth_residual_in_head_heights=float(np.median(np.abs(depth[good]-view["depth"][good])))))
        camera_center = -e[:,:3].T @ e[:,3]
        direction = camera_center-xyz
        direction /= np.maximum(1e-9,np.linalg.norm(direction,axis=1,keepdims=True))
        facing = np.maximum(0,(direction*normals).sum(axis=1))
        margin = sample2(view["margin"],uv)
        support = np.clip(1-np.abs(sample2(depth,uv)-z)/.024,0,1)
        weight = facing**6 * support * np.clip((margin+1)/5,0,1)
        if i==0:
            weight *= 2.5
        nearest = ndimage.distance_transform_edt(~mask,return_distances=False,return_indices=True)
        colors = sample2(view["rgb"][tuple(nearest)],uv).astype("f4")
        accumulated += colors*weight[:,None]
        weights += weight
        quality = facing**3 * np.exp(-np.maximum(-margin,0)/12)
        take = quality>best
        backup[take],best[take] = colors[take],quality[take]
    rgb = np.where(weights[:,None]>.0002,accumulated/np.maximum(weights[:,None],1e-8),backup)
    return np.clip(rgb,0,255).astype("u1"),metrics


def render_heldout(mesh, colors, transform, camera_file, image_file, output):
    camera = json.loads(camera_file.read_text(encoding="utf8"))
    rotation = np.asarray(camera["rotation_rub_columns"])
    center = np.asarray(camera["position_rub"])
    k = camera["intrinsics"]
    width = 500
    scale = width / k["width"]
    height = round(scale*k["height"])
    front = np.asarray(transform["first_camera_to_world_rotation"])
    origin = np.asarray(transform["world_origin"])
    world = mesh.vertices @ front.T * transform["viewfinder_units_per_display_unit"] + origin
    local = (world - center) @ rotation
    z = -local[:,2]
    pixels = (local[:,:2] / z[:,None] * [k["fx"],-k["fy"]] + [k["cx"],k["cy"]]) * scale
    triangles = np.asarray(mesh.faces,"i4")
    ids, bary, _ = raster(pixels.astype("f4"),triangles,-z.astype("f4"),width,height)
    within = ids>=0
    face_ids = triangles[ids[within]]
    fractions = bary[within]
    rgb = np.einsum("ij,ijk->ik",fractions,colors[face_ids])
    normals = np.einsum("ij,ijk->ik",fractions,mesh.vertex_normals[face_ids])
    normals = (normals @ front.T) @ rotation
    normals /= np.maximum(1e-9,np.linalg.norm(normals,axis=1,keepdims=True))
    light = np.array([-.42,.54,.72])
    strength = .44 + .56*np.maximum(0,normals @ (light/np.linalg.norm(light)))
    board = Image.new("RGB",(3*width,height+44),(31,42,44))
    reference = Image.open(image_file).convert("RGB").resize((width,height),Image.Resampling.LANCZOS)
    board.paste(reference,(0,0))
    for i,values in enumerate((rgb,strength[:,None]*np.array([216,202,181]))):
        background = np.full((height,width,3),[31,42,44],dtype="u1")
        background[within] = np.clip(values,0,255)
        board.paste(Image.fromarray(background),((i+1)*width,0))
    draw = ImageDraw.Draw(board)
    for i,label in enumerate(("Reserved clay illustration","Viewfinder depth mesh","Same surface in neutral light")):
        draw.text((i*width+12,height+9),label,font=font(18),fill=(234,235,230))
    board.save(output,quality=94)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context",type=Path)
    parser.add_argument("--resolution",type=int,default=192)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--heldout-camera",type=Path)
    parser.add_argument("--heldout-image",type=Path)
    args=parser.parse_args()
    if bool(args.heldout_camera) != bool(args.heldout_image):
        parser.error("Supply both the held-out camera and its illustration.")
    folder=args.output or args.context.parent/"depth-fusion"
    folder.mkdir(exist_ok=True,parents=True)
    views,bounds,transform=read_views(args.context)
    mesh,spacing=fuse(views,bounds,args.resolution)
    if not np.isfinite(mesh.vertices).all() or not np.isfinite(mesh.volume):
        raise ValueError("The recovered head contains non-finite positions")
    colors,metrics=appearance(mesh,views)
    mesh.visual.vertex_colors=colors
    mesh.export(folder/"atlas-depth-display-colors.ply")
    srgb=colors.astype("f4")/255
    linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    mesh.visual.vertex_colors=np.rint(np.clip(linear,0,1)*255).astype("u1")
    def matte(doc):
        doc["materials"]=[{"name":"Clay illustrations","pbrMetallicRoughness":{"roughnessFactor":.95,"metallicFactor":0}}]
        doc["meshes"][0]["primitives"][0]["material"]=0
    (folder/"atlas-depth-head.glb").write_bytes(
        trimesh.exchange.gltf.export_glb(mesh.scene(),include_normals=True,tree_postprocessor=matte))
    report = dict(source="World Labs Atlas Viewfinder posed-context export",
        extraction="Local confidence-weighted projective TSDF, bounded by the drawn head outlines",
        views=len(views),resolution=args.resolution,spacing=spacing,vertices=len(mesh.vertices),
        triangles=len(mesh.faces),watertight=bool(mesh.is_watertight),surface_volume=float(mesh.volume),
        registration=transform,per_view=metrics)
    if args.heldout_camera:
        render_heldout(mesh,colors,transform,args.heldout_camera,args.heldout_image,folder/"heldout-depth.jpg")
    (folder/"fusion.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report["triangles"],"triangles; median input-mask IoU",np.median([v["silhouette_iou"] for v in metrics]),flush=True)


if __name__=="__main__":
    cv2.setNumThreads(1)
    with threadpool_limits(2):
        main()

