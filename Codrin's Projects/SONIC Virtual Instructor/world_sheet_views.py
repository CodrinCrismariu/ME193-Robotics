"""Prepare the same six cropped character images for local Gaussian and multiview shape models."""
from pathlib import Path
import argparse
import json
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import cv2
from PIL import Image
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions,vision

ROOT=Path(__file__).resolve().parent
PRIVATE=ROOT/"assets/likeness/private"
GUIDES=PRIVATE/"generated-angles"
SIZE=512
# FaceLift expects front, right-facing three-quarter and profile, rear, left-facing profile and three-quarter.
SOURCES={
    "photographic":[("photographic",0),("photographic",1),("photographic",2),
                    ("photographic-left",3),("photographic-left",1),("photographic-left",0)],
    "clay":[("clay-reverse",0),("clay-right",1),("clay-right",2),
            ("clay-reverse",3),("clay-reverse",2),("clay-reverse",1)]}


def foreground(im,segment,style):
    rgb=np.asarray(im)
    image=mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(rgb))
    labels=segment.segment(image).category_mask.numpy_view().copy()
    # Blue fabric lies below the neck. For these two neutral studio sheets its
    # hue is stronger evidence than the multiclass parser at the shirt collar.
    r,g,b=rgb.astype(float).transpose(2,0,1)
    blue=(b>r*1.10+2)&(g>r*1.015)
    hair_or_skin=np.isin(labels,[1,2,3]).astype(np.uint8)
    if style=="clay":
        # Tan clay locks can be classified as a hat or background. The painted
        # head and its deep teal photographic background have distinct chroma.
        hair_or_skin = ((r>g+2)&(r>b+5)&(r>48)).astype(np.uint8)
    mask=np.full(labels.shape,cv2.GC_PR_BGD,np.uint8)
    mask[hair_or_skin>0]=cv2.GC_PR_FGD
    mask[cv2.erode(hair_or_skin,np.ones((11,11),np.uint8))>0]=cv2.GC_FGD
    mask[blue&(np.indices(labels.shape)[0]>.51*im.height)]=cv2.GC_BGD
    mask[:2,:]=cv2.GC_BGD
    for x in (0,-1):
        mask[:,x]=cv2.GC_BGD
    cv2.grabCut(np.ascontiguousarray(rgb),mask,None,np.zeros((1,65),float),np.zeros((1,65),float),4,cv2.GC_INIT_WITH_MASK)
    cut=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
    _,cc,stats,_=cv2.connectedComponentsWithStats(cut)
    cut=(cc==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype(np.uint8)
    return cv2.GaussianBlur(cut.astype(np.float32),(3,3),.65)


def process(name,segment):
    folder=PRIVATE/"world-study"/(name+"-guides")
    folder.mkdir(exist_ok=True,parents=True)
    result=Image.new("RGB",(6*SIZE,SIZE),"white")
    transform=[]
    upload_files=[]
    for i,(sheet,panel) in enumerate(SOURCES[name]):
        im=Image.open(GUIDES/(sheet+".png")).convert("RGB")
        w=im.width/4
        im=im.crop((round(panel*w),0,round((panel+1)*w),im.height))
        alpha=foreground(im,segment,name)
        y,x=np.where(alpha>.5)
        # A common vertical scale and hair-top fixes the head size in every view. Use
        # the widest part of the skull to center the head independently of the nose.
        y0=np.quantile(y,.003)
        band=(y>y0+.17*im.height)&(y<y0+.39*im.height)
        cx=(np.quantile(x[band],.015)+np.quantile(x[band],.985))*.5
        scale=(SIZE*.70)/(.743*im.height if name=="photographic" else .685*im.height)
        affine=np.float32([[scale,0,SIZE*.5-scale*cx],[0,scale,SIZE*.125-scale*y0]])
        rgba=np.dstack((np.asarray(im),(alpha*255+.5).astype("u1")))
        view_names={0:"01-front",2:"02-profile-nose-right",3:"03-back",4:"04-profile-nose-left"}
        if name=="clay" and i in view_names:
            # Only the four generated art panels are needed by hosted mesh tools.
            # Preserve native detail here. The 512 px calibration below is GS-LRM specific.
            high=Image.fromarray(rgba)
            box=high.getchannel("A").point(lambda x:255 if x>70 else 0).getbbox()
            crop=high.crop((max(0,box[0]-2),max(0,box[1]-2),min(im.width,box[2]+2),min(im.height,box[3]+2)))
            side=int(np.ceil(max(crop.size)/.88))
            padded=Image.new("RGBA",(side,side),(0,0,0,0))
            padded.paste(crop,((side-crop.width)//2,(side-crop.height)//2))
            folder_inputs=folder/"external-inputs"
            folder_inputs.mkdir(exist_ok=True)
            output_path=folder_inputs/(view_names[i]+".png")
            padded.save(output_path)
            upload_files.append(output_path)
        frame=cv2.warpAffine(rgba,affine,(SIZE,SIZE),flags=cv2.INTER_CUBIC,borderValue=(255,255,255,0))
        output=Image.fromarray(frame)
        output.save(folder/f"cutout-{i}.png")
        white=Image.new("RGB",output.size,"white")
        white.paste(output,mask=output.getchannel("A"))
        white.save(folder/f"view-{i}.png")
        result.paste(white,(SIZE*i,0))
        transform.append(dict(sheet=sheet,panel=panel,matrix=affine.tolist()))
    result.thumbnail((1536,256))
    result.save(folder/"source-views.jpg",quality=95)
    (folder/"camera-preparation.json").write_text(json.dumps(transform,indent=2))
    if upload_files:
        archive=ROOT/"runs/phrasing-review/options/animated/clay-generator-inputs.zip"
        archive.parent.mkdir(exist_ok=True,parents=True)
        with ZipFile(archive,"w",ZIP_DEFLATED) as zip_file:
            for input_file in upload_files:
                zip_file.write(input_file,input_file.name)
            zip_file.writestr("views.txt","Four synthetic clay character references. Send the frontal image first. The side filenames describe the visible direction of the nose. The separate held-out portrait is excluded.\n")
    print(folder,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design",choices=("clay","photographic","both"),default="both")
    selection=parser.parse_args().design
    options=vision.ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(ROOT/"assets/likeness/models/segment.tflite")),output_category_mask=True)
    with vision.ImageSegmenter.create_from_options(options) as segment:
        for style in (SOURCES if selection=="both" else [selection]):
            process(style,segment)

