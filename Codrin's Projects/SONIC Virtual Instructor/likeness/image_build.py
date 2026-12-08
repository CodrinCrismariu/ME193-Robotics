"""Build a portable G1 head using multiview generated photographic appearance."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from fit import BASE
from flame_fit import calculate
from flame_surface import anatomy
from flame_build import write_head
from image_registration import cameras,GUIDES,dense_anchors
from image_material import bake,surface_model,design_contour


def main():
    args=ArgumentParser(description=__doc__)
    args.add_argument("--output",type=Path,default=BASE/"private/image-candidate");a=args.parse_args()
    model,real,primary,report=calculate()
    surf=anatomy(model,real,primary)
    views,lm=cameras(model,primary,surf,include_holdout=False)
    reserved=[json.loads(f.read_text()) for f in GUIDES.glob("*.json")]
    if not any(abs(v.nom)<.17 for v in views):raise ValueError("Prepare a front guide with guide_views.py")
    current=next(v for v in views if abs(v.nom)<.17)
    _,normals=dense_anchors(model,primary,surf)
    lm=design_contour(surf,views,lm,normals)
    fit=surface_model(surf,views)
    print("Calibrated",len(views),"appearance cameras",flush=True)
    np.savez_compressed(GUIDES/"calibration.npz",landmarks=lm,**{v.name:np.r_[v.angles,v.scale,v.shift] for v in views})
    img,detail=bake(surf,views,current)
    more={"generated_primary":True,"model":"Measured FLAME identity with guide-conditioned hair surface and dense multiview generated photographic material",
          "posterior_hair_source":"Calibrated photographic rear and rear three-quarter guides","hair_geometry":fit,
          "withheld_generated_views":[m["name"] for m in reserved if m["holdout"]],**detail}
    write_head(a.output,model,surf,img,detail["guide_atlas_support"],current,report,metadata=more)

if __name__=="__main__":main()
