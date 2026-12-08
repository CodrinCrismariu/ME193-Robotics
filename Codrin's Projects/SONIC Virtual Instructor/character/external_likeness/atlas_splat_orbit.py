"""Render an exported Atlas SPZ, decoded by Niantic into Gaussian PLY, at its calibrated cameras."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from zipfile import ZipFile

import imageio_ffmpeg
from numba import njit
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plyfile import PlyData
from scipy.spatial.transform import Rotation
from scipy.special import expit


RUB_TO_RDF = np.array([1, -1, -1], dtype="f4")
DARK = (32, 41, 43)


def normalized(values):
    return values / np.maximum(1e-10, np.linalg.norm(values, axis=-1, keepdims=True))


def labelled_font(size):
    for font in ("C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(font).is_file():
            return ImageFont.truetype(font, size)
    return ImageFont.load_default(size=size)


def scalar_sh(degree, d):
    """Real spherical harmonic basis, ordered by band and m from -l through l."""
    x, y, z = d.T
    vals = []
    if degree >= 1:
        k = .4886025119029199
        vals.extend((-k*y, k*z, -k*x))
    if degree >= 2:
        vals.extend((1.0925484305920792*x*y, -1.0925484305920792*y*z,
                     .31539156525252005*(3*z*z-1), -1.0925484305920792*x*z,
                     .5462742152960396*(x*x-y*y)))
    if degree >= 3:
        vals.extend((-.5900435899266435*y*(3*x*x-y*y), 2.890611442640554*x*y*z,
                     -.4570457994644658*y*(5*z*z-1), .3731763325901154*z*(5*z*z-3),
                     -.4570457994644658*x*(5*z*z-1), 1.445305721320277*z*(x*x-y*y),
                     -.5900435899266435*x*(x*x-3*y*y)))
    if degree >= 4:
        vals.extend((2.5033429417967046*x*y*(x*x-y*y),-1.7701307697799304*y*z*(3*x*x-y*y),
                     .9461746957575601*x*y*(7*z*z-1),-.6690465435572892*y*z*(7*z*z-3),
                     .10578554691520431*(35*z**4-30*z*z+3),-.6690465435572892*x*z*(7*z*z-3),
                     .47308734787878004*(x*x-y*y)*(7*z*z-1),-1.7701307697799304*x*z*(x*x-3*y*y),
                     .6258357354491761*(x**4-6*x*x*y*y+y**4)))
    return vals


@dataclass
class Cloud:
    points: np.ndarray
    covariance: np.ndarray
    alpha: np.ndarray
    ambient: np.ndarray
    harmonics: np.ndarray
    degree: int

    @classmethod
    def load(cls, path):
        vertex = PlyData.read(str(path))["vertex"].data
        def fields(names):
            return np.ascontiguousarray(np.column_stack([vertex[name] for name in names]), dtype="f4")
        points = fields("xyz")
        rgba = .5 + .28209479177387814 * fields([f"f_dc_{i}" for i in range(3)])
        alpha = expit(vertex["opacity"])
        scale = np.exp(fields([f"scale_{i}" for i in range(3)]))
        q = fields(["rot_1", "rot_2", "rot_3", "rot_0"])
        rot = Rotation.from_quat(q).as_matrix().astype("f4") * scale[:, None, :]
        cov = rot @ rot.transpose(0,2,1)
        n = sum(name.startswith("f_rest_") for name in vertex.dtype.names)
        degree = int(round(np.sqrt(n / 3 + 1))) - 1
        if n != 3 * ((degree + 1)**2 - 1) or not 0 <= degree <= 4:
            raise ValueError("Unrecognized spherical-harmonic band layout in PLY.")
        sh = fields([f"f_rest_{i}" for i in range(n)]).reshape(len(points), 3, -1) if n else np.empty((len(points), 3, 0), "f4")
        for array in (points, rgba, alpha, cov, sh):
            if not np.isfinite(array).all():
                raise ValueError("The Gaussian export contains non-finite attributes.")
        return cls(points, cov, alpha, rgba, sh, degree)


@njit(cache=True)
def composite(order, xy, cxx, cxy, cyy, colors, opacity, width, height):
    canvas = np.empty((height, width, 3), np.float32)
    canvas[:, :, 0] = DARK[0] / 255.
    canvas[:, :, 1] = DARK[1] / 255.
    canvas[:, :, 2] = DARK[2] / 255.
    for i in order:
        xx = cxx[i]
        yy = cyy[i]
        xy_cov = cxy[i]
        det = xx * yy - xy_cov * xy_cov
        if det <= 1.e-10 or opacity[i] <= .0039:
            continue
        inv_xx, inv_xy, inv_yy = yy / det, -xy_cov / det, xx / det
        cx, cy = xy[i]
        rx, ry = 3.1 * np.sqrt(xx), 3.1 * np.sqrt(yy)
        left, right = max(0, int(np.floor(cx-rx))), min(width-1, int(np.ceil(cx+rx)))
        top, bottom = max(0, int(np.floor(cy-ry))), min(height-1, int(np.ceil(cy+ry)))
        for y in range(top, bottom+1):
            dy = y+.5-cy
            yy_term = dy*dy*inv_yy
            cross_term = 2.*inv_xy*dy
            for x in range(left, right+1):
                dx = x+.5-cx
                distance = dx*dx*inv_xx + dx*cross_term + yy_term
                if distance > 9.61:
                    continue
                a = min(.995, opacity[i]*np.exp(-.5*max(distance,0)))
                if a <= 1./255.:
                    continue
                for c in range(3):
                    canvas[y,x,c] += a*(colors[i,c]-canvas[y,x,c])
    return np.minimum(255, np.maximum(0, canvas*255+.5)).astype(np.uint8)


@dataclass
class Camera:
    # Coordinates of all four vectors are in the Atlas RUB world.
    position: np.ndarray
    right: np.ndarray
    up: np.ndarray
    outward: np.ndarray
    intrinsics: dict

    @classmethod
    def from_frame(cls, frame):
        camera = frame["camera"]
        extrinsics = camera["extrinsics"]
        if extrinsics.get("coordinateSystem", "").lower() != "rub":
            raise ValueError("Expected explicit Atlas right/up/back extrinsics.")
        right, up, outward = Rotation.from_quat(extrinsics["quaternion"]).as_matrix().T
        return cls(np.array(extrinsics["position"]), right, up, outward, camera["intrinsics"])

    def rdf(self):
        return (self.position * RUB_TO_RDF).astype("f4"), (np.stack((self.right, -self.up, -self.outward)) * RUB_TO_RDF).astype("f4")


def render(cloud, camera, height):
    intr = camera.intrinsics
    ratio = height / intr["height"]
    width = int(round(intr["width"] * ratio))
    world_origin, basis = camera.rdf()
    view = (cloud.points - world_origin) @ basis.T
    keep = np.flatnonzero((view[:, 2] > .2) & (cloud.alpha >= 1./255.))
    view = view[keep]
    z = view[:, 2]
    xy = view[:, :2] / z[:, None]
    fx, fy = intr["fx"] * ratio, intr["fy"] * ratio
    # Bound the projection derivatives just beyond the viewport, matching the
    # reference 3DGS rasterizer for splats outside the frustum near the lens.
    tangent_limits = 1.3 * np.array([width/(2*fx), height/(2*fy)], dtype="f4")
    derivative_xy = np.clip(xy, -tangent_limits, tangent_limits)
    sx = (basis[0] - derivative_xy[:, 0, None] * basis[2]) * (fx / z[:, None])
    sy = (basis[1] - derivative_xy[:, 1, None] * basis[2]) * (fy / z[:, None])
    xy = xy * [fx, fy] + np.array([intr["cx"], intr["cy"]]) * ratio
    cov = cloud.covariance[keep]
    csx = np.einsum("nij,nj->ni", cov, sx)
    csy = np.einsum("nij,nj->ni", cov, sy)
    cxx = np.einsum("ni,ni->n", sx, csx) + .30
    cxy = np.einsum("ni,ni->n", sx, csy)
    cyy = np.einsum("ni,ni->n", sy, csy) + .30
    rx, ry = 3.1*np.sqrt(cxx), 3.1*np.sqrt(cyy)
    visible = (xy[:, 0]+rx>=0) & (xy[:, 0]-rx<width) & (xy[:, 1]+ry>=0) & (xy[:, 1]-ry<height)
    px = np.flatnonzero(visible)
    selected = keep[px]
    color = cloud.ambient[selected].copy()
    if cloud.degree:
        viewdirs = normalized(cloud.points[selected] - world_origin)
        for j, coefficient in enumerate(scalar_sh(cloud.degree, viewdirs)):
            color += coefficient[:,None] * cloud.harmonics[selected,:,j]
    order = np.argsort(-z[px], kind="stable")
    return composite(order, xy[px].astype("f4"), cxx[px], cxy[px], cyy[px], color.clip(0,1),
                     cloud.alpha[selected].astype("f4"), width, height)


def orbit(cameras, azimuth):
    origins = np.stack([cam.position for cam in cameras])
    outward = np.stack([cam.outward for cam in cameras])
    perpendicular = np.eye(3)[None] - outward[:, :, None] * outward[:, None, :]
    target = np.linalg.solve(perpendicular.sum(0), np.einsum("nij,nj->i", perpendicular, origins))
    # The original seven level views define the turntable plane. The last two see the crown.
    up = normalized(np.mean([c.up for c in cameras[:7]],axis=0))
    v0 = origins[0]-target
    distance = np.linalg.norm(v0)
    height = v0 @ up
    flat = v0-height*up
    rotated = Rotation.from_rotvec(up * np.deg2rad(azimuth)).apply(flat)
    back = normalized(rotated + height*up)
    right = normalized(np.cross(up,back))
    intr = dict(cameras[0].intrinsics)
    intr["cx"], intr["cy"] = intr["width"]/2, intr["height"]/2
    return Camera(target+distance*back, right, normalized(np.cross(back,right)), back, intr)


def register_heldout(archive, images, cameras, source):
    """Estimate a held-out view from 2D landmarks with a second set reserved for validation."""
    import cv2
    from scipy.optimize import least_squares
    from character.external_likeness.align import detector
    from character.external_likeness.compare_generators import face_pixels, FIT_FEATURES, CHECK_FEATURES

    illustration = np.asarray(Image.open(source).convert("RGB"))
    origins = []
    directions = []
    with detector() as face:
        observed = face_pixels(illustration, face)
        for filename, cam in zip(images, cameras):
            if cam.outward @ cameras[0].outward < np.cos(np.deg2rad(55)):
                continue
            with archive.open(filename) as im:
                pix = face_pixels(np.asarray(Image.open(im).convert("RGB")), face)
            intr = cam.intrinsics
            x = (pix[:, 0] - intr["cx"]) / intr["fx"]
            y = (pix[:, 1] - intr["cy"]) / intr["fy"]
            directions.append(normalized(x[:, None]*cam.right - y[:, None]*cam.up - cam.outward))
            origins.append(cam.position)
    if len(origins) < 3:
        raise ValueError("Fewer than three calibrated near-frontal views produced facial anchors.")
    dirs = np.asarray(directions)
    perpendicular = np.eye(3)[None, None] - dirs[:, :, :, None]*dirs[:, :, None, :]
    # Independent least-squares intersection for each labeled landmark.
    rhs = np.einsum("vnij,vj->ni", perpendicular, np.asarray(origins))
    anchors = np.linalg.solve(perpendicular.sum(0), rhs[:, :, None])[:, :, 0]
    height, width = illustration.shape[:2]
    f = np.median([c.intrinsics["fx"] / c.intrinsics["width"] for c in cameras]) * width
    intrinsic = np.array([[f, 0, width/2], [0, f, height/2], [0,0,1]], dtype=float)
    ok, rot, trans = cv2.solvePnP(anchors[FIT_FEATURES], observed[FIT_FEATURES], intrinsic, None,
                                  flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise ValueError("The held-out landmarks could not establish a camera pose.")

    def residual(parameters, idx):
        camera_xyz = anchors[idx] @ Rotation.from_rotvec(parameters[:3]).as_matrix().T + parameters[3:]
        coords = camera_xyz[:, :2] / camera_xyz[:, 2, None] * f + [width/2, height/2]
        return (coords-observed[idx]).ravel()

    result = least_squares(residual, np.r_[rot.ravel(),trans.ravel()], args=(FIT_FEATURES,),
                           loss="soft_l1", f_scale=3)
    mat = Rotation.from_rotvec(result.x[:3]).as_matrix()
    err = residual(result.x,CHECK_FEATURES).reshape(-1,2)
    rms = np.sqrt(np.mean(np.sum(err*err, axis=1)))
    eye_span = np.linalg.norm(observed[33]-observed[263])
    relative = float(rms / eye_span)
    if relative > .085:
        raise ValueError(f"Held-out camera registration error was {relative:.1%} of the eye span.")
    cam = Camera(-mat.T @ result.x[3:], mat[0], -mat[1], -mat[2],
                 {"fx":f,"fy":f,"cx":width/2,"cy":height/2,"height":height,"width":width})
    return cam, illustration, observed, {"source":source.name, "camera_views_for_triangulation":len(origins),
             "camera_fit_landmarks":len(FIT_FEATURES),"independent_camera_check_landmarks":len(CHECK_FEATURES),
             "camera_check_rmse_pixels":round(float(rms),3),"camera_check_fraction_of_eye_span":round(relative,4),
             "position_rub":cam.position.tolist(),"rotation_rub_columns":np.stack((cam.right,cam.up,cam.outward)).T.tolist(),
             "intrinsics":cam.intrinsics}


def heldout_face_error(illustration, generated, labels):
    import cv2
    height,width=generated.shape[:2]
    observed=np.asarray(Image.fromarray(illustration).resize((width,height),Image.Resampling.LANCZOS))
    xy = labels * np.array([width/illustration.shape[1],height/illustration.shape[0]])
    region = np.zeros((height,width),"u1")
    cv2.fillConvexPoly(region,cv2.convexHull(np.rint(xy).astype("i4")),1)
    region=cv2.erode(region,np.ones((7,7),"u1")).astype(bool)
    return round(float(np.abs(observed[region].astype("f4")-generated[region]).mean()),2)


def heldout_comparison(cloud, camera, illustration, labels, output):
    height=480
    generated = render(cloud,camera,height)
    width=generated.shape[1]
    observed=np.asarray(Image.fromarray(illustration).resize((width,height),Image.Resampling.LANCZOS))
    board=Image.new("RGB",(2*width,height+42),DARK)
    draw=ImageDraw.Draw(board)
    for i,(img,title) in enumerate(((observed,"Reserved clay illustration"),(generated,"Atlas splat at the fitted camera"))):
        board.paste(Image.fromarray(img),(i*width,0))
        draw.text((i*width+8,height+10),title,font=labelled_font(17),fill="white")
    board.save(output,quality=95)
    return heldout_face_error(illustration,generated,labels)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ply", type=Path)
    p.add_argument("posed", type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--height", type=int, default=576)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--fps", type=int, default=24)
    p.add_argument("--heldout", type=Path)
    args = p.parse_args()
    if args.height < 32 or args.frames < 0 or args.fps < 1:
        p.error("Height must be at least 32, frames nonnegative, and fps positive.")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cloud = Cloud.load(args.ply)
    with ZipFile(args.posed) as archive:
        frames = json.loads(archive.read("scene.json"))["frames"]
        cameras = [Camera.from_frame(frame) for frame in frames]
        images = sorted(name for name in archive.namelist() if name.endswith(".png") and not name.endswith("-confidence.png"))
        if len(cameras) != len(images) or len(cameras) < 4:
            raise ValueError("Calibration archive did not pair each camera and illustration.")
        height = 300
        w = round(height*cameras[0].intrinsics["width"]/cameras[0].intrinsics["height"])
        pairs = Image.new("RGB",(w*4, height*2+65), DARK)
        draw = ImageDraw.Draw(pairs)
        metrics = {}
        for col, idx in enumerate((0,2,3,len(cameras)-1)):
            with archive.open(images[idx]) as stream:
                picture = Image.open(stream).convert("RGB").resize((w,height), Image.Resampling.LANCZOS)
            rendered = render(cloud,cameras[idx],height)
            pairs.paste(picture,(w*col,26))
            pairs.paste(Image.fromarray(rendered),(w*col,height+61))
            draw.text((col*w+4,5),images[idx][6:-4].replace("-"," ").capitalize(),fill="white",font=labelled_font(15))
            obs = np.asarray(picture).astype("f4")
            red,green,blue = obs.transpose(2,0,1)
            mask = (red>green*1.035)&(red>blue*1.07)&(red>50)
            if mask.any():
                metrics[images[idx]] = round(float(np.abs(obs[mask] - rendered[mask]).mean()),2)
        draw.text((5,height+34),"Rendered from the exported Atlas Gaussian splat",fill="white",font=labelled_font(15))
        pairs.save(out/"source-and-splat.jpg",quality=94)
        heldout = None
        if args.heldout:
            try:
                camera, illustration, labels, heldout = register_heldout(archive, images, cameras, args.heldout)
                (out/"heldout-camera.json").write_text(json.dumps(heldout,indent=2)+"\n",encoding="utf-8")
                heldout["mean_abs_rgb_error_on_face"] = heldout_comparison(
                    cloud, camera, illustration, labels, out/"heldout-atlas.jpg")
            except ValueError as error:
                heldout = {"unavailable": str(error)}
    angles = (0,45,90,135,180,225,270,315)
    height = 320
    width = round(height * cameras[0].intrinsics["width"] / cameras[0].intrinsics["height"])
    sheet = Image.new("RGB",(4*width,2*(height+28)),DARK)
    draw = ImageDraw.Draw(sheet)
    for i, angle in enumerate(angles):
        image = Image.fromarray(render(cloud,orbit(cameras,angle),height))
        x,y = i%4*width, i//4*(height+28)
        sheet.paste(image,(x,y))
        draw.text((x+8,y+height+4),f"{angle} degrees",fill="white",font=labelled_font(15))
    sheet.save(out/"atlas-splat-angles.jpg",quality=95)
    if args.frames:
        width = round(args.height*cameras[0].intrinsics["width"]/cameras[0].intrinsics["height"])
        writer = imageio_ffmpeg.write_frames(str(out/"atlas-splat-orbit.mp4"), (width,args.height), fps=args.fps, quality=None,
            codec="libx264", output_params=["-crf","18","-pix_fmt","yuv420p","-threads","2","-movflags","+faststart"], macro_block_size=2)
        writer.send(None)
        try:
            for i in range(args.frames):
                frame = render(cloud,orbit(cameras,360.*i/args.frames),args.height)
                writer.send(frame.tobytes())
                if i%12==0: print(f"Rendered orbit frame {i+1}/{args.frames}",flush=True)
        finally:
            writer.close()
    info={"gaussians":len(cloud.points),"spherical_harmonic_degree":cloud.degree,
          "heldout_registration":heldout,
          "source_comparison_mean_abs_rgb_error_in_foreground":metrics,
          "orbit_frames":args.frames,"fps":args.fps,"height":args.height,
          "method":"Perspective ellipse projection of the original Gaussian covariances, spherical harmonics in Niantic RDF PLY and depth-sorted alpha compositing, using Atlas camera calibration."}
    (out/"orbit-metadata.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()

