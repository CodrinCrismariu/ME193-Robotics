"""Download documented inputs and extract registered observations of the instructor's head."""
from pathlib import Path
from dataclasses import dataclass
import argparse
import hashlib
import json
import requests
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "assets/likeness"
PRIVATE = BASE / "private"
MODELS = BASE / "models"
VIEWS = PRIVATE / "views"
INTERVIEW = ROOT / "assets/voice/private/source.mp4"

# Rectangles isolate the lecturer from other attendees in the Stevens event photos.
REFERENCES = {
    "manifold": ("https://now.tufts.edu/sites/default/files/inline-images/181019_keith_moore_3d_printing_manifold_inside.jpg", (53, 0, 196, 161)),
    "stagewide": ("https://images.ctfassets.net/mviowpldu823/QoaB9dfL5UpVNEmAoSf3Z/68b0dcba73ad3882cddb24a0ab2f0c5f/ChrisRogers.png", (562, 45, 998, 483)),
    "winter": ("https://engineering.tufts.edu/sites/g/files/lrezom421/files/2024-02/news-2402-winter.png", (444, 92, 688, 328)),
    "profile": ("https://ceeo.tufts.edu/sites/g/files/lrezom281/files/2024-05/people-chris-rogers02.png", None),
    "lecture": ("https://images.stevens.edu/mviowpldu823/dscn3WBVHVWQlCPjDpJ9k/85fd7d61138afad89a1ca509fe1a8908/421_0082-LoRes.jpg", (665, 92, 995, 456)),
    "conversation": ("https://images.stevens.edu/mviowpldu823/1NzVAGsBt6djUVYFIIp2YH/64c97c0e25480aa4d200997e6a0775b9/421_0037-LoRes.jpg", (454, 215, 677, 520)),
}

REFERENCE_SHA = {
    "manifold": "b6a1ec8642bf22f3f962af61b1ca754922287de027823180e72357b40b788663",
    "stagewide": "7ad164535565da01558e77a94e7b40dde8d53cafc185038e949dd3ceccb50db5",
    "winter": "7c4d1162b00c6911b4e3516b8d63faf101feeb25668fb5acdfef5f5433dd4146",
    "profile": "71115eca7ac215ce6105151ff5ef9e338b5939dd23ca35ca0ced499050999332",
    "lecture": "b0c185f7898cfbf63580bfec9b699526c3442b9b277c3dae09c4d7f0628f055b",
    "conversation": "7855b3a234d349908ef45fe8a8c59928c3cf08cb83b70ac48499f9a74af3fdc8",
}

MODEL_FILES = {
    "flame-masks.zip": ("https://files.is.tue.mpg.de/tbolkart/FLAME/FLAME_masks.zip", "c196afebe600b360d8b905e0f777f997a6de73e481d328503edc324924c5dd31"),
    "flame-open-basis.bin": ("https://raw.githubusercontent.com/jwj1342/LangerFace/f17cb563afc2d131589e8d76bd7382eabdd2f50b/web/assets/flame_basis.bin", "bd54372750ae5aa312ac63134de9f03eacfa8a6da09cea92d376bb0c66127361"),
    "flame-uv.obj": ("https://raw.githubusercontent.com/yfeng95/DECA/a11554ae2a2b0f3998cf1fa94dd4db03babb34a2/data/head_template.obj", "dd5bfbce75adb99b1963f43bca7ec3557bd4a7321f8fc515f4100599e80d99f2"),
    "template.obj": ("https://raw.githubusercontent.com/google-ai-edge/mediapipe/v0.10.21/mediapipe/modules/face_geometry/data/canonical_face_model.obj", "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618"),
    "headbase.obj": ("https://raw.githubusercontent.com/makehumancommunity/makehuman/master/makehuman/data/3dobjs/base.obj", "8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c"),
    "segment.tflite": ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite", "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
    "face.task": ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
}


def fetch(path, url, sha=None):
    if not path.exists() or (sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha):
        r = requests.get(url, timeout=40)
        r.raise_for_status()
        if sha and hashlib.sha256(r.content).hexdigest() != sha:
            raise ValueError(f"Asset changed upstream: {url}")
        path.write_bytes(r.content)


def input_images(video):
    for name, (url, rect) in REFERENCES.items():
        raw = PRIVATE / (name + Path(url).suffix)
        fetch(raw, url, REFERENCE_SHA[name])
        rgb = cv2.cvtColor(cv2.imread(str(raw)), cv2.COLOR_BGR2RGB)
        if rect:
            x, y, x1, y1 = rect
            rgb = rgb[y:y1, x:x1].copy()
        yield name, rgb
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Could not open the supplied interview at {video}")
    for sec in np.arange(.05, 18, .38):
        cap.set(cv2.CAP_PROP_POS_MSEC, sec*1000)
        ok, bgr = cap.read()
        if ok:
            # Captions are below the subject's head throughout this interview.
            h,w = bgr.shape[:2]
            yield f"interview-{sec:05.2f}", cv2.cvtColor(bgr[:round(h*.62), round(w*.18):round(w*.81)], cv2.COLOR_BGR2RGB)
    cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=INTERVIEW)
    args = parser.parse_args()
    for p in (MODELS, PRIVATE, VIEWS):
        p.mkdir(exist_ok=True, parents=True)
    for name,(url,sha) in MODEL_FILES.items():
        fetch(MODELS/name, url, sha)
    options = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODELS/"face.task")),
        num_faces=1, min_face_detection_confidence=.35, min_face_presence_confidence=.35)
    seg_options = vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(MODELS/"segment.tflite")), output_category_mask=True)
    review = []
    with vision.FaceLandmarker.create_from_options(options) as face, vision.ImageSegmenter.create_from_options(seg_options) as seg:
        for name,rgb in input_images(args.video):
            image=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
            result=face.detect(image)
            if not result.face_landmarks:
                continue
            h,w=rgb.shape[:2]
            lm=np.array([(p.x*w,-p.y*h,-p.z*w) for p in result.face_landmarks[0][:468]])
            labels=seg.segment(image).category_mask.numpy_view().copy()
            cv2.imwrite(str(VIEWS/(name+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            np.savez_compressed(VIEWS/(name+".npz"),lm=lm,labels=labels)
            # Locate open-eyed, lightly closed-mouth neutral frames, then rank sharpness.
            gap=np.linalg.norm(lm[13,:2]-lm[14,:2])/np.linalg.norm(lm[33,:2]-lm[263,:2])
            eyes=np.mean([np.linalg.norm(lm[159,:2]-lm[145,:2]),np.linalg.norm(lm[386,:2]-lm[374,:2])])/np.linalg.norm(lm[33,:2]-lm[263,:2])
            a,b=lm[168,:2].astype(int)
            patch=rgb[max(0,-b-32):-b+35,max(0,a-45):a+45]
            sharp=cv2.Laplacian(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),cv2.CV_32F).var()
            review.append(dict(name=name,lip_gap=float(gap),eye_opening=float(eyes),sharpness=float(sharp)))
    (VIEWS/"views.json").write_text(json.dumps(review,indent=2),encoding="utf-8")
    (VIEWS/"input.json").write_text(json.dumps({"interview_file":str(args.video.resolve())},indent=2),encoding="utf-8")
    print(f"Registered {len(review)} images under {VIEWS}")


if __name__=="__main__":
    main()
