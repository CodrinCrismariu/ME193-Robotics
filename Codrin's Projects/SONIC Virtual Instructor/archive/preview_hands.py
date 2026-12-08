"""Make a short, equally framed preview from the two actual simulated G1 videos."""
from PIL import Image,ImageDraw
import imageio_ffmpeg
from render import font
from sonic import ROOT


def main():
    root=ROOT/"runs/naturalness"
    readers=[imageio_ffmpeg.read_frames(str(root/folder/"feedback/demo.mp4"),pix_fmt="rgb24")
             for folder in ("before","revised")]
    size=[next(g)["size"] for g in readers]
    frames=[]
    try:
        for i,(old,new) in enumerate(zip(*readers)):
            if i%2:
                continue
            frame=Image.new("RGB",(628,264),(19,26,34))
            for k,(data,label) in enumerate(((old,"Earlier"),(new,"Learned bilateral motion"))):
                crop=Image.frombytes("RGB",size[k],data).crop((100,145,395,365)).resize((312,232))
                frame.paste(crop,(k*316,30))
                ImageDraw.Draw(frame).text((k*316+10,4),label,font=font(16,True),fill=(233,241,240))
            frames.append(frame)
    finally:
        for g in readers: g.close()
    # Use one palette for the whole animation so the lighting does not flicker.
    atlas=Image.new("RGB",(314*4,132*3))
    for j in range(12):
        atlas.paste(frames[round(j*(len(frames)-1)/11)].resize((314,132)),((j%4)*314,(j//4)*132))
    colors=atlas.quantize(colors=160)
    converted=[im.quantize(palette=colors,dither=Image.Dither.NONE) for im in frames]
    converted[0].save(root/"hand-comparison.gif",save_all=True,append_images=converted[1:],
                      duration=80,loop=0,optimize=True,disposal=1)
    print("Wrote",len(frames),"comparison frames.")


if __name__=="__main__":
    main()

