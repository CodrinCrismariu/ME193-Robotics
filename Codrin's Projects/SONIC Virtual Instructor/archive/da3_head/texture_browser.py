"""Build the self-contained local inspector and check the real WebGL materials at three camera angles."""
import argparse
from io import BytesIO
from time import sleep

from PIL import Image, ImageDraw, ImageFont
from selenium import webdriver
from selenium.webdriver.support.ui import WebDriverWait

from da3_head.texture_bake import DEST
from make_model_viewer import build


def main():
    p=argparse.ArgumentParser(description=__doc__);choice=p.add_mutually_exclusive_group()
    choice.add_argument("--profile-aligned",action="store_true");choice.add_argument("--final",action="store_true")
    args=p.parse_args();folder=DEST/"profile-aligned" if args.profile_aligned else DEST
    if args.final:folder=DEST/"final"
    page=folder/"inspect.html"
    build(folder/"da3-base-textured.glb",None,None,page,"Depth Anything 3 Base · fixed multiview UV")
    options=webdriver.ChromeOptions()
    for flag in ("--headless=new","--window-size=800,865","--use-angle=swiftshader","--enable-unsafe-swiftshader",
                 "--disable-background-networking","--renderer-process-limit=1","--no-first-run"):
        options.add_argument(flag)
    with webdriver.Chrome(options=options) as browser:
        browser.get(page.as_uri());WebDriverWait(browser,75).until(lambda b:b.execute_script("return document.documentElement.dataset.loaded==='raw'"))
        canvas=browser.find_element("id","model");captures=[]
        for yaw in (0,34,88):
            browser.execute_script("const m=document.querySelector('model-viewer');m.cameraOrbit=arguments[0]+'deg 87deg 108%';m.jumpCameraToGoal();",yaw)
            sleep(.65)
            screen=Image.open(BytesIO(canvas.screenshot_as_png)).convert("RGB")
            w,h=screen.size;side=min(w,h);x,y=(w-side)//2,(h-side)//2
            captures.append(screen.crop((x,y,x+side,y+side)).resize((300,300),Image.Resampling.LANCZOS))
    sheet=Image.new("RGB",(900,338),(25,38,40));ink=ImageDraw.Draw(sheet);font=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",16)
    for i,(im,label) in enumerate(zip(captures,("Frontal WebGL view","34-degree WebGL view","88-degree WebGL view"))):
        sheet.paste(im,(i*300,0));ink.text((i*300+10,308),label,font=font,fill=(237,232,220))
    sheet.save(folder/"browser-orbit.jpg",quality=94)


if __name__=="__main__":main()

