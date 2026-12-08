"""Render the learned shape under the angles supplied by the clay design sheets."""
import numpy as np
from PIL import Image
from tripo_clay.generate import OUT
from tripo_clay.preview import render_source

VIEWS={"clay-reverse-0":(0,0),"clay-reverse-1":(38,1),"clay-reverse-2":(88,1),
       "clay-reverse-3":(180,1),"clay-right-1":(-40,2),"clay-right-2":(-88,1),
       "clay-right-3":(-145,1),"clay-crown-0":(0,32),"clay-crown-1":(180,34)}
def axes(yaw,el):
    a,b=np.deg2rad([yaw,el]);d=np.array([np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)])
    r=np.array([-np.sin(a),np.cos(a),0]);return np.stack((r,np.cross(d,r),d))
if __name__=="__main__":
    base=OUT/"front";folder=base/"texture-calibration";folder.mkdir(exist_ok=True)
    draw=render_source(base/"learned-native.ply")
    for name,(a,b) in VIEWS.items():Image.fromarray(draw(a,b)).save(folder/(name+".png"))

