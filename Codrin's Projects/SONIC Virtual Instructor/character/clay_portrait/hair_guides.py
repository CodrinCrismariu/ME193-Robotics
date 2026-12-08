"""Extract the illustrated clay locks using the official CPU SAM 2.1 image model."""
import argparse
import sys
import time

import cv2
import numpy as np
from PIL import Image

from character.stylized.clay_views import CANDIDATE
from character.stylized.sculpt import ROOT

OUT = ROOT/"assets/likeness/private/clay-portrait/hair"
VIEWS = ("clay-reverse-0","clay-reverse-2","clay-right-2","clay-reverse-3",
         "clay-crown-0","clay-crown-1","clay-reverse-1","clay-right-1","clay-right-3")


def generate(model, view, density):
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from scipy import ndimage as ndi
    reg=np.load(CANDIDATE/"views"/(view+".npz"))
    rgb,labels=reg["rgb"],reg["labels"]
    y,x=np.where(labels>0)
    # Keep the whole hair, with less cheek/shirt/background than the full panel.
    left,right=max(0,x.min()-8),min(rgb.shape[1],x.max()+9)
    top,bottom=max(0,y.min()-9),min(rgb.shape[0],round(y.min()+.55*rgb.shape[0]))
    source=np.ascontiguousarray(rgb[top:bottom,left:right])
    literary=labels[top:bottom,left:right]==1
    height,width=source.shape[:2]
    gx,gy=np.meshgrid(np.arange(density),np.arange(density))
    px=(gx.ravel()+.5)/density;py=(gy.ravel()+.5)/density
    field=ndi.maximum_filter(literary,size=13)
    inside=field[np.minimum(height-1,(py*height).astype(int)),np.minimum(width-1,(px*width).astype(int))]
    grid=np.stack((px[inside],py[inside]),axis=1)
    gen=SAM2AutomaticMaskGenerator(model,points_per_side=None,point_grids=[grid],points_per_batch=8,
        pred_iou_thresh=.53,stability_score_thresh=.79,box_nms_thresh=.81,min_mask_region_area=0)
    generated=gen.generate(source)
    accepted=[]
    for pred in generated:
        seg=pred["segmentation"]
        area=seg.sum()
        if area<.0008*width*height or area>.40*width*height:
            continue
        coverage=np.count_nonzero(seg&literary)/area
        if coverage<.64:
            continue
        contours,_=cv2.findContours(seg.astype("u1"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
        contour=max(contours,key=cv2.contourArea)
        if cv2.contourArea(contour)<80:
            continue
        accepted.append((area,pred["predicted_iou"],contour.reshape(-1,2)+[left,top]))
    accepted.sort(key=lambda item:-item[0])
    lengths=np.array([len(q[2]) for q in accepted],"i4")
    merged=np.concatenate([q[2] for q in accepted]).astype("i4") if accepted else np.empty((0,2),"i4")
    folder=OUT/"observations"
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/(view+".npz"),coords=merged,lengths=lengths,
        scores=np.array([q[1] for q in accepted]),areas=np.array([q[0] for q in accepted]))
    overlay=rgb.copy()
    rng=np.random.default_rng(67)
    for i,(_,_,c) in enumerate(accepted):
        color=rng.integers(25,245,3).tolist()
        cv2.polylines(overlay,[c.astype("i4")],True,color,2,cv2.LINE_AA)
        cy,cx=np.unravel_index(np.argmax(ndi.distance_transform_edt(cv2.fillPoly(np.zeros(labels.shape,"u1"),[c.astype("i4")],1))),labels.shape)
        cv2.putText(overlay,str(i),(cx-4,cy+3),cv2.FONT_HERSHEY_SIMPLEX,.38,[20,20,20],2,cv2.LINE_AA)
        cv2.putText(overlay,str(i),(cx-4,cy+3),cv2.FONT_HERSHEY_SIMPLEX,.38,[255,255,255],1,cv2.LINE_AA)
    Image.fromarray(overlay[top:bottom,left:right]).save(folder/(view+".jpg"),quality=95)
    return len(accepted)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("views",nargs="*",default=VIEWS)
    p.add_argument("--density",type=int,default=21)
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    import torch
    torch.set_num_threads(args.threads)
    sys.path.insert(0,str(ROOT/"assets/tools/clay-sam2"))
    from sam2.build_sam import build_sam2
    ckpt=ROOT/"assets/likeness/models/sam2.1_hiera_tiny.pt"
    model=build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml",str(ckpt),device="cpu")
    for view in args.views:
        start=time.perf_counter()
        n=generate(model,view,args.density)
        print(view,n,"regions",round(time.perf_counter()-start,1),"seconds",flush=True)


if __name__=="__main__":
    main()
