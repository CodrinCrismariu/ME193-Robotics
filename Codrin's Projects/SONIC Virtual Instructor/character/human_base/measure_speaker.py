"""Measure mouth articulation for the Vincent speaker profile from a consented video."""
import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from scipy.cluster.vq import kmeans2
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2]


def head_metrics(points):
    across = points[263] - points[33]
    eye_span = np.linalg.norm(across)
    across /= eye_span
    down = points[152] - points[10]
    down -= (across @ down) * across
    down /= np.linalg.norm(down)
    axes = np.stack((across, down, np.cross(across, down)), axis=1)
    face = (points - points[2]) @ axes / eye_span
    upper, lower, left, right = face[[13, 14, 61, 291]]
    middle = (upper + lower) / 2
    corners = (left + right) / 2
    return [lower[1]-upper[1], right[0]-left[0], middle[1]-corners[1],
            face[87,1]-face[82,1], face[317,1]-face[312,1], middle[2]-corners[2],
            upper[1], lower[1], face[152,1], face[402,1]-face[311,1], face[178,1]-face[81,1]]


def mouth_colours(rgb, points):
    coords = points[[13, 14, 61, 291, 78, 308, 82, 87, 312, 317], :2]
    upper, lower, left, right, _, _, ul, ll, ur, lr = coords
    rays = np.linspace(-1, 1, 7)
    levels = ((np.arange(27) + .5) / 27)[:, None]
    def curve(a, b, c):
        return np.column_stack([np.interp(rays, [-1, 0, 1], v) for v in zip(a, b, c)])
    def sample(positions):
        xy = positions.reshape(-1, 2).T
        return np.column_stack([map_coordinates(rgb[:,:,ch], xy[::-1], order=1, mode="nearest")
                                for ch in range(3)]).reshape(*positions.shape[:-1], 3)
    a, b = curve(ul, upper, ur), curve(ll, lower, lr)
    colours = sample(a[:,None]*(1-levels) + b[:,None]*levels)
    width = right-left
    cheek = sample(np.stack([left-k*width for k in (.16,.20,.24)] +
                            [right+k*width for k in (.16,.20,.24)]))
    return colours / np.maximum(np.median(cheek, axis=0), .01), np.linalg.norm(lower-upper), coords


def optical_rims(balanced, gap, training):
    features = np.stack((balanced[...,1], balanced[...,2], balanced[...,0]-balanced[...,1]), axis=-1)
    eligible = training & (gap >= 8)
    if eligible.sum() < 10:
        raise ValueError("The mouth needs to span more pixels in the calibration video.")
    centres, _ = kmeans2(features[eligible].reshape(-1,3)[::4], 5, iter=35, minit="++", seed=31)
    ranked = (centres[:,0]+centres[:,1]-centres[:,2]).argsort()
    distances = ((features[:,:,:,None,:]-centres)**2).sum(-1)
    label = distances.argmin(-1)
    lighter = np.isin(label, ranked[-2:])
    shadow = np.isin(label, ranked[-3:])
    dark_interior = features[:,:,5:23,0].min(-1) < centres[ranked[-3],0]-.12
    def edge_fraction(edge):
        return np.cumprod(edge, axis=-1).sum(-1).mean(1) / features.shape[2]
    upper = edge_fraction(shadow[:,:,:14] & dark_interior[:,:,None])
    lower = edge_fraction(lighter[:,:,::-1][:,:,:14])
    return dict(upper=upper, lower=lower, gap_pixels=gap, fit_eligible=eligible, centres=centres)


def capture(video, output, model, fit_seconds, stop):
    camera = cv2.VideoCapture(str(video))
    fps = camera.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        raise ValueError(f"Cannot read video {video}")
    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
                    running_mode=vision.RunningMode.IMAGE, num_faces=1)
    times, metrics, colours, gaps, pixels = [], [], [], [], []
    frame = 0
    try:
        with vision.FaceLandmarker.create_from_options(options) as detector:
            while frame / fps < stop:
                ok, image = camera.read()
                if not ok:
                    break
                seconds = frame / fps
                frame += 1
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                detection = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if not detection.face_landmarks:
                    continue
                h,w = image.shape[:2]
                points = np.array([(v.x*w, v.y*h, v.z*w) for v in detection.face_landmarks[0]])
                colour, gap, xy = mouth_colours(rgb.astype(float)/255, points)
                times.append(seconds)
                metrics.append(head_metrics(points))
                colours.append(colour)
                pixels.append(xy)
                gaps.append(gap)
    finally:
        camera.release()
    times = np.asarray(times)
    if len(times) < 2:
        raise ValueError("No usable face track in the calibration video.")
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"recorded-lips.npz", time=times, geometry=metrics, fps=fps, pixels=pixels)
    dental = optical_rims(np.asarray(colours), np.asarray(gaps), times < fit_seconds)
    np.savez_compressed(output/"dental-display.npz", time=times, **dental)
    print(f"Measured {len(times)} video frames and {dental['fit_eligible'].sum()} open-mouth calibration frames.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--landmarker", type=Path, default=ROOT/"assets/likeness/models/face.task")
    cli.add_argument("--fit-seconds", type=float, default=9.2)
    cli.add_argument("--stop", type=float, default=17.2)
    args = cli.parse_args()
    capture(args.video, args.output, args.landmarker, args.fit_seconds, args.stop)

