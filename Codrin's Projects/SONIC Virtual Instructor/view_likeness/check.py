"""Check depth-layer fidelity at a source camera and with an entire yaw removed."""
import argparse,json
from pathlib import Path
import cv2,mujoco
import numpy as np
from PIL import Image,ImageDraw
from avatar import display_model
from render import font
from .build import PRIVATE,SHIFT,UNITS
from .render import Appearance,draw_layer,blend


def run(style,out):
    cv2.setNumThreads(1)
    a=Appearance(PRIVATE/"depth-layers"/style)
    name="guide-left45" if style=="realistic" else "clay-reverse-1"
    layer=next(q for q in a.layers if q["name"]==name)
    model=display_model(True,style=style);data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    b=model.body("instructor_head").id;R=data.xmat[b].reshape(3,3)
    view=layer["cam"];axis=(view[:,[2,0,1]]@R.T)
    h0,w0=layer["alpha"].shape;s=min(1.,500/h0);w,h=round(w0*s),round(h0*s)
    camera=dict(pos=data.xpos[b]+R@SHIFT+axis[2]*2,side=axis[0],up=axis[1],forward=-axis[2],
                orthographic=True,center=layer["shift"]*[s,-s],f=layer["scale"]*s/UNITS)
    raw=cv2.resize(layer["rgb"],(w,h),interpolation=cv2.INTER_AREA)
    mask=cv2.resize(layer["alpha"],(w,h),interpolation=cv2.INTER_AREA)/255
    backdrop=np.full_like(raw,[51,58,60])
    src=draw_layer(layer,model,data,camera,w,h,0.)
    a.layers=[q for q in a.layers if q is not layer];a.angles=np.array([q["yaw"] for q in a.layers])
    l,r,t=a.views(float(layer["yaw"]))
    novel=blend(draw_layer(l,model,data,camera,w,h,0),draw_layer(r,model,data,camera,w,h,0),t,backdrop)
    def composite(rgb,alpha):
        return (rgb*alpha[...,None]+backdrop*(1-alpha[...,None])).clip(0,255).astype("u1")
    def stats(rgb,alpha):
        m=(mask>.75)&(alpha>.75)
        return dict(foreground_mean_absolute_srgb_error_0_255=float(abs(rgb[m].astype(float)-raw[m]).mean()),
                    matte_iou=float(np.count_nonzero((mask>.5)&(alpha>.5))/np.count_nonzero((mask>.5)|(alpha>.5))))
    images=[composite(raw,mask),composite(*src[:2]),composite(*novel[:2])]
    titles=["Source image","Depth rendering, source used","Depth rendering, source withheld"]
    canvas=Image.new("RGB",(w*3,h+39),(30,37,43));draw=ImageDraw.Draw(canvas)
    for i,(image,title) in enumerate(zip(images,titles)):
        canvas.paste(Image.fromarray(image),(i*w,0));draw.text((i*w+6,h+8),title,font=font(14),fill="white")
    out.mkdir(parents=True,exist_ok=True);canvas.save(out/"leave-one-view-out.jpg",quality=94)
    result=dict(target=name,yaw=float(layer["yaw"]),adjacent_sources=[l["name"],r["name"]],with_source=stats(*src[:2]),
                withheld=stats(*novel[:2]),reference="AI-generated design image")
    (out/"leave-one-view-out.json").write_text(json.dumps(result,indent=2),encoding="utf-8");print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("style",choices=("realistic","animated"));p.add_argument("out",type=Path)
    args=p.parse_args();run(args.style,args.out)
