"""Register each independent full-resolution clay turnaround panel and label its visible surfaces."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from scipy import ndimage as ndi
from character.stylized.sculpt import ROOT,OUT

CANDIDATE=OUT/"image-reconstruction"
GUIDES=ROOT/"assets/likeness/private/generated-angles"

def register(name):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions,vision
    source=GUIDES/(name+".png")
    if not source.is_file():
        raise FileNotFoundError(source)
    folder=CANDIDATE/"views";folder.mkdir(parents=True,exist_ok=True)
    img=cv2.cvtColor(cv2.imread(str(source)),cv2.COLOR_BGR2RGB)
    segopts=vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/segment.tflite")),output_category_mask=True)
    faceopts=vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/face.task")),num_faces=1,min_face_detection_confidence=.14,min_face_presence_confidence=.18)
    with vision.ImageSegmenter.create_from_options(segopts) as seg,vision.FaceLandmarker.create_from_options(faceopts) as face:
        panels=2 if name=='clay-crown' else 4
        for k in range(panels):
            l,r=round(k*img.shape[1]/panels),round((k+1)*img.shape[1]/panels)
            rgb=np.ascontiguousarray(img[: ,l:r]);H,W=rgb.shape[:2]
            image=mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb)
            labels=seg.segment(image).category_mask.numpy_view().copy()
            found=face.detect(image)
            points=np.array([[p.x*W,p.y*H,-p.z*W] for p in found.face_landmarks[0][:468]]) if found.face_landmarks else np.empty((0,3))
            # A shared dark teal backdrop is very different in chroma from the modeled skin/hair.
            red,green,blue=rgb.transpose(2,0,1).astype("f4")
            head=(red>1.025*green)&(red>1.06*blue)&(red>43)
            lcc,n=ndi.label(ndi.binary_closing(head,iterations=2))
            lab=np.bincount(lcc.ravel());lab[0]=0
            head=ndi.binary_fill_holes(lcc==np.argmax(lab));head=ndi.binary_opening(head,iterations=1)
            hair=(labels==1)&head
            # Desaturated taupe locks continue down past the ear and into the nape.
            taupe=(red-green<.195*red)&(red-blue<.337*red)&(red>45)&(red<244)
            y=np.indices(head.shape)[0];y0=np.nonzero(head)[0].min()
            hair|=taupe&head&(y<y0+.52*H)
            hair=ndi.binary_fill_holes(ndi.binary_closing(hair,iterations=3))
            labels=np.where(head,np.where(hair,1,3),0).astype("u1")
            dst=folder/f"{name}-{k}.npz";np.savez_compressed(dst,rgb=rgb,labels=labels,points=points)
            print(dst.name,rgb.shape,len(points),[(int((labels==i).sum())) for i in (1,3)],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("sheets",nargs="*",default=["clay-reverse"])
    for sheet in p.parse_args().sheets:register(sheet)

if __name__=="__main__":main()
