"""Frame the nine design views and independently register the held-out drawing for Blender inspection."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from character.external_likeness.compare_generators import FIT_FEATURES, CHECK_FEATURES, camera


ROOT=Path(__file__).resolve().parents[2]
PRIVATE=ROOT/"assets/likeness/private"
OUT=PRIVATE/"clay-portrait/studio-guides"


def register_heldout():
    face=np.load(PRIVATE/"clay-portrait/face/fitted-surface.npz")["landmarks"]
    xy=np.load(PRIVATE/"stylized/image-reconstruction/evaluation-camera.npz")["points"][:,:2]
    base=camera(-25,7)
    fit=np.asarray(FIT_FEATURES)
    test=np.asarray(CHECK_FEATURES)
    scale=np.linalg.norm(xy[33]-xy[263])/np.linalg.norm((face[33]-face[263])@base[:2].T)
    center=xy[fit].mean(0)-(face[fit]@base[:2].T).mean(0)*[scale,-scale]

    def projection(params,idx):
        r=Rotation.from_rotvec(params[:3]).as_matrix()@base
        s=np.exp(params[3])
        return (face[idx]@r[:2].T)*[s,-s]+params[4:]

    result=least_squares(lambda p:(projection(p,fit)-xy[fit]).ravel(),
                         np.r_[np.zeros(3),np.log(scale),center],loss="soft_l1",f_scale=3)
    p=result.x
    R=Rotation.from_rotvec(p[:3]).as_matrix()@base
    err=np.linalg.norm(projection(p,test)-xy[test],axis=1)
    info=dict(camera_fit_ids=fit.tolist(),unused_check_ids=test.tolist(),
              check_euclidean_rms_px=float(np.sqrt(np.mean(err**2))),
              check_error_px=err.tolist(),
              check_rms_percent_eye_spacing=float(np.sqrt(np.mean(err**2))*100/np.linalg.norm(xy[33]-xy[263])),
              meaning="Reprojection of ten face landmarks on a different clay drawing using a similarity camera estimated from fifteen other landmarks. This measures drawing agreement, not physical likeness.")
    return R,np.exp(p[3]),p[4:],info


def main():
    OUT.mkdir(exist_ok=True)
    prior=np.load(PRIVATE/"clay-portrait/face/fit-camera-prior.npz")
    entries=[]
    for name,rot,scale,shift in zip(prior["names"],prior["R"],prior["scale"],prior["shift"]):
        data=np.load(PRIVATE/f"stylized/image-reconstruction/views/{name}.npz")
        im=Image.fromarray(data["rgb"])
        im.save(OUT/(str(name)+".png"))
        entries.append(dict(name=str(name),rotation=rot.tolist(),scale=float(scale),shift=shift.tolist(),size=list(im.size)))
    r,s,t,info=register_heldout()
    im=Image.open(PRIVATE/"generated-angles/clay-withheld.png").convert("RGB")
    im.save(OUT/"held-out.png")
    entries.append(dict(name="held-out",rotation=r.tolist(),scale=float(s),shift=t.tolist(),size=list(im.size)))
    (OUT/"cameras.json").write_text(json.dumps(entries,indent=2),encoding="utf8")
    (OUT/"held-out-fit.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print(info)


if __name__=="__main__":
    main()

