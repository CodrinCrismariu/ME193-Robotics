"""Prepare the optional private generated hair study. Only its rear hair pixels are used."""
from argparse import ArgumentParser
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions,vision

ROOT=Path(__file__).resolve().parents[2]

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("sheet",type=Path,default=ROOT/"assets/likeness/private/generated-angles/photographic.png",nargs="?")
    args=parser.parse_args()
    bgr=cv2.imread(str(args.sheet));rgb=cv2.cvtColor(bgr[:,3*(bgr.shape[1]//4):],cv2.COLOR_BGR2RGB).copy()
    options=vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/segment.tflite")),output_category_mask=True)
    with vision.ImageSegmenter.create_from_options(options) as seg:
        labels=seg.segment(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)).category_mask.numpy_view().copy()
    output=args.sheet.parent
    cv2.imwrite(str(output/"rear-guide.png"),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    np.savez_compressed(output/"rear-guide.npz",labels=labels)
    yy,xx=np.where(labels==1);print(rgb.shape,[int(q) for q in (xx.min(),yy.min(),xx.max(),yy.max())])

if __name__=="__main__":main()
