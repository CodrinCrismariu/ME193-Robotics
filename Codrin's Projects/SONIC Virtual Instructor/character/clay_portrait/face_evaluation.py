"""Assemble the independent Blender renders beside their registered source views and record actual outline errors."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from character.clay_portrait.face_fit import OUT,base_fit,rowmesh


def render_pair():
    _,views=base_fit()
    names=("clay-reverse-0","clay-reverse-1","clay-reverse-2")
    output=OUT/"blender-with-hair" if (OUT/"blender-with-hair").is_dir() else OUT/"blender-neutral"
    colors=(34,46,46);font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
    board=Image.new("RGB",(3*318,2*390+68),colors);draw=ImageDraw.Draw(board)
    small=Image.new("RGB",(2*405,407),colors);d=ImageDraw.Draw(small)
    for j,name in enumerate(names):
        c=next(c for c in views if c.name==name)
        image=Image.open(output/(name+".png")).convert("RGBA")
        backdrop=Image.new("RGB",image.size,(34,47,46));backdrop.paste(image,mask=image.getchannel("A"))
        for row,im in enumerate((Image.fromarray(c.rgb),backdrop)):
            x=j*318;y=row*424
            board.paste(im.crop((0,20,480,605)).resize((318,390),Image.Resampling.LANCZOS),(x,y))
            label=("Source illustration" if row==0 else "Actual Blender render")+"   ·   "+("Front","Three-quarter","Profile")[j]
            draw.text((x+8,y+397),label,font=font,fill=(232,229,213))
            if j==0:
                small.paste(im.crop((115,217,370,442)).resize((405,358),Image.Resampling.LANCZOS),(row*405,0))
                d.text((row*405+9,370),("Reference detail" if row==0 else "Blender detail"),font=font,fill=(232,229,213))
    board.save(OUT/"matched-three-views.jpg",quality=94)
    small.save(OUT/"matched-face-detail.jpg",quality=94)


def measure():
    _,cams=base_fit();fitted=np.load(OUT/"fitted-surface.npz");f,v=fitted["faces"],fitted["vertices"];results={}
    for c in (cams[0],cams[1],cams[2],cams[5]):
        fi,_,_=rowmesh(v,f,c);geo=fi>=0;src=c.labels>0;rows=np.arange(373,499) if c.angle else np.arange(421,540)
        sides=(0,-1) if c.angle==0 else (0 if c.angle<0 else -1,)
        record={}
        for side in sides:
            edge=lambda m:np.array([np.flatnonzero(m[y])[side] for y in rows])
            off=edge(geo)-edge(src)
            record["image_left" if side==0 else "image_right"]={"median_abs_px":float(np.median(np.abs(off))),"mean_abs_px":float(np.mean(np.abs(off)))}
        results[c.name]={"rows":[int(rows[0]),int(rows[-1])],**record}
    (OUT/"contour-accuracy.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    render_pair()
    measure()

