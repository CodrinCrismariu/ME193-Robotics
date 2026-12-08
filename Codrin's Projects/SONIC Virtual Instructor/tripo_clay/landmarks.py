"""Recover visible semantic feature correspondences on the raw network's rendered face."""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image
from mediapipe.tasks.python import BaseOptions,vision
import mediapipe as mp
ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/"assets/likeness/private/triposr/front/texture-calibration"
if __name__=="__main__":
    with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/face.task")),
        min_face_detection_confidence=.14,min_face_presence_confidence=.17,num_faces=1)) as detect:
        for p in sorted(folder.glob("clay-*.png")):
            im=np.array(Image.open(p).convert("RGB"));h,w=im.shape[:2]
            result=detect.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(im)))
            points=np.array([[q.x*w,q.y*h] for q in result.face_landmarks[0][:468]]) if result.face_landmarks else np.empty((0,2))
            np.save(folder/(p.stem+"-points.npy"),points)
            print(p.stem,len(points),flush=True)

