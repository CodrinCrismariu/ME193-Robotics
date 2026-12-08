"""Segment generated photographic pose sheets and retain full-resolution landmarks and irises."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib,json
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions,vision

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"assets/likeness"
GUIDES=BASE/"private/image-guides"

def main():
    args=ArgumentParser(description=__doc__)
    args.add_argument("sheet",type=Path)
    args.add_argument("--names",nargs="+",required=True)
    args.add_argument("--yaw",nargs="+",type=float,required=True,help="Approximate viewing yaw in degrees; a nose pointing right has negative yaw.")
    args.add_argument("--holdout",nargs="*",default=[])
    cli=args.parse_args()
    if len(cli.names)!=len(cli.yaw):raise ValueError("Provide one approximate yaw per panel.")
    image=cv2.cvtColor(cv2.imread(str(cli.sheet)),cv2.COLOR_BGR2RGB);h,w=image.shape[:2]
    choices=dict(base_options=BaseOptions(model_asset_path=str(BASE/"models/face.task")),num_faces=1,min_face_detection_confidence=.25,min_face_presence_confidence=.20,min_tracking_confidence=.20)
    seg_options=vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(BASE/"models/segment.tflite")), output_category_mask=True)
    source_digest=hashlib.sha256(cli.sheet.read_bytes()).hexdigest()
    GUIDES.mkdir(exist_ok=True,parents=True)
    with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(**choices)) as detector,vision.ImageSegmenter.create_from_options(seg_options) as segment:
        for i,(name,yaw) in enumerate(zip(cli.names,cli.yaw)):
            lo=round(i*w/len(cli.names));hi=round((i+1)*w/len(cli.names))
            rgb=image[:,lo:hi].copy()
            im=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            label=segment.segment(im).category_mask.numpy_view().copy()
            result=detector.detect(im)
            if result.face_landmarks:
                points=np.array([(v.x*rgb.shape[1],v.y*h,-v.z*rgb.shape[1]) for v in result.face_landmarks[0]],"f4")
            else:points=np.empty((0,3),"f4")
            cv2.imwrite(str(GUIDES/(name+".png")),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            np.savez_compressed(GUIDES/(name+".npz"),points=points,labels=label)
            record=dict(name=name,sheet=cli.sheet.name,sheet_sha256=source_digest,index=i,nominal_yaw=yaw,holdout=name in cli.holdout,landmarks=len(points))
            (GUIDES/(name+".json")).write_text(json.dumps(record,indent=2),encoding="utf-8");print(name,points.shape,flush=True)

if __name__=="__main__":main()
