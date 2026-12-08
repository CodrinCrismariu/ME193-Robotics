"""Arrange genuine studio renders into compact, reproducible model comparison sheets."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"runs/phrasing-review/human-base"
REF=ROOT/"assets/likeness/private/generated-angles/clay-withheld.png"


def font(size,bold=False):
    choices=(['C:/Windows/Fonts/seguisb.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf']
             if bold else ['C:/Windows/Fonts/segoeui.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'])
    return next((ImageFont.truetype(n,size) for n in choices if Path(n).exists()),ImageFont.load_default(size=size))


def tile(p,size,center=(.50,.46)):
    with Image.open(p) as im:
        return ImageOps.fit(im.convert('RGB'),size,Image.Resampling.LANCZOS,centering=center)


def proof():
    w,h=525,603
    margin=16
    canvas=Image.new('RGB',(2*w+3*margin,h+70),(29,40,41));d=ImageDraw.Draw(canvas)
    for i,(path,title) in enumerate([(OUT/'original/portrait.png','Original Vincent'),(OUT/'edited/portrait.png','Professor edit')]):
        x=margin+(w+margin)*i
        canvas.paste(tile(path,(w,h)),(x,margin))
        d.text((x+5,h+24),title,font=font(23,True),fill=(239,236,225))
    canvas.save(OUT/'original-and-edited.jpg',quality=94,subsampling=0)
    vals=[(REF,'Clay reference'),(OUT/'edited/portrait.png','Blender portrait'),(OUT/'edited/reference-profile.png','Blender profile')]
    w,h=400,472;canvas=Image.new('RGB',(3*w+4*margin,h+66),(29,40,41));d=ImageDraw.Draw(canvas)
    for i,(src,title) in enumerate(vals):
        x=margin+(w+margin)*i
        canvas.paste(tile(src,(w,h)),(x,margin));d.text((x+4,h+23),title,font=font(20,True),fill=(239,236,225))
    canvas.save(OUT/'reference-and-model.jpg',quality=94,subsampling=0)


def performance(full,portrait):
    center=(.50,.50)
    canvas=Image.new('RGB',(1226,718),(29,40,41));d=ImageDraw.Draw(canvas)
    src1=tile(portrait,(658,648),center)
    with Image.open(full) as im:
        # A portrait render can be narrower than the panel. Preserve both shoe soles and the coiffure.
        src2=ImageOps.contain(im.convert('RGB'),(530,648),Image.Resampling.LANCZOS)
    canvas.paste(src1,(12,12));canvas.paste(src2,(684+(530-src2.width)//2,12+(648-src2.height)//2))
    d.text((18,668),"Edited professor",font=font(22,True),fill=(239,236,225))
    d.text((690,668),"Recorded teaching pose",font=font(22,True),fill=(239,236,225))
    canvas.save(OUT/'professor-preview.jpg',quality=94,subsampling=0)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('--full',type=Path);p.add_argument('--portrait',type=Path)
    a=p.parse_args();proof()
    if a.full and a.portrait:performance(a.full,a.portrait)

