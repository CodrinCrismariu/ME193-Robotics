"""Render baked photographic colors on the skinned head while preserving scene occlusion."""
import numpy as np
import mujoco


def reference_frame(renderer,model,enabled=None):
    import cv2
    if enabled is None:
        enabled=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"photographic_head_appearance")>=0
    scene=renderer.scene
    base=renderer.render().copy()
    if not enabled:return base
    head=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SKIN,"instructor_likeness")
    oral=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,"avatar_mouth")
    if min(head,oral)<0:return base
    renderer.enable_segmentation_rendering()
    try:
        selection=renderer.render()
    finally:
        renderer.disable_segmentation_rendering()
    mask=((selection[:,:,0]==head)&(selection[:,:,1]==int(mujoco.mjtObj.mjOBJ_SKIN)))|((selection[:,:,0]==oral)&(selection[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)))
    if not mask.any():return base
    lights=[]
    for light in scene.lights[:scene.nlight]:
        lights.append((light,light.ambient.copy(),light.diffuse.copy(),light.specular.copy(),light.castshadow))
        light.ambient[:]=0;light.diffuse[:]=0;light.specular[:]=0;light.castshadow=0
    geoms=[]
    for g in scene.geoms[:scene.ngeom]:
        if (g.objtype==mujoco.mjtObj.mjOBJ_SKIN and g.objid==head) or (g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid==oral):
            geoms.append((g,g.emission,g.specular,g.shininess))
            g.emission=1.0;g.specular=0;g.shininess=0
    shadow=scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]
    scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=0
    try:
        emitted=renderer.render().copy()
    finally:
        for g,e,s,h in geoms:g.emission=e;g.specular=s;g.shininess=h
        for light,a,d,s,cast in lights:light.ambient[:]=a;light.diffuse[:]=d;light.specular[:]=s;light.castshadow=cast
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=shadow
    # The ID buffer accounts for foreground fingers, accessories and the collar.
    # Anti-alias the boundary while leaving every interior texel in its original color.
    alpha=cv2.GaussianBlur(mask.astype("f4"),(3,3),.44)[:,:,None]
    return np.uint8(np.clip(base*(1-alpha)+emitted*alpha,0,255))


def photographic_frame(renderer,model,enabled=None):
    """Render the baked head in one normal depth-tested pass on MuJoCo 3.3 classic."""
    if enabled is None:
        enabled=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_NUMERIC,"photographic_head_appearance")>=0
    if not enabled:return renderer.render()
    head=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SKIN,"instructor_likeness")
    mouth=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,"avatar_mouth")
    saved=[]
    for g in renderer.scene.geoms[:renderer.scene.ngeom]:
        if (g.objtype==mujoco.mjtObj.mjOBJ_SKIN and g.objid==head) or (g.objtype==mujoco.mjtObj.mjOBJ_GEOM and g.objid==mouth):
            saved.append((g,g.rgba.copy(),g.emission,g.specular,g.shininess))
            # MuJoCo's classic shader computes emitted RGB as emission times
            # diffuse RGB. Their reciprocal pairing preserves unit emission while
            # limiting redundant diffuse light to less than one 8-bit level.
            g.rgba[:3]/=512.
            g.emission=512.;g.specular=0;g.shininess=0
    try:return renderer.render()
    finally:
        for g,rgba,e,s,h in saved:g.rgba[:]=rgba;g.emission=e;g.specular=s;g.shininess=h
