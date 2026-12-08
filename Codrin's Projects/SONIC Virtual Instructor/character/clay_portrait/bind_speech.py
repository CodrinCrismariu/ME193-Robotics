"""Drive the portrait's soft mouth from coarticulated speech and solve actual lip contacts."""
from weakref import WeakKeyDictionary
import numpy as np
import mujoco

from character.clay_portrait.bind import RIG,rig_info
from character.clay_portrait.bind_lips import LEVELS,BANDS,key
from character.clay_portrait.bind_acoustics import ORAL

_controls=WeakKeyDictionary()


def controls(model):
    if model in _controls:return _controls[model]
    names=rig_info()["bone_names"];a=rig_info()["anchors_robot"]
    bodies=np.array([model.body(n).id for n in names],int)
    axes=("forward","width","height","roll")
    movable=[key(k,s) for k in LEVELS for s in BANDS]
    j=np.array([[model.joint(name+"_"+axis).id for axis in axes] for name in movable],int)
    adj=[names.index(name) for name in movable]
    head=model.body("instructor_head").id
    with np.load(RIG/"lip-contact.npz",allow_pickle=False) as f:
        xyz=np.stack([f[k+"_vertices"] for k in LEVELS])
        w=np.stack([f[k+"_weights"] for k in LEVELS])
        bary=np.stack([f[k+"_bary"] for k in LEVELS])
    result=dict(bodies=bodies,joints=j,addresses=model.jnt_qposadr[j],head=head,
                bind=np.array([a[name] for name in names]),weights=w,xyz=xyz,bary=bary,
                mass=(w*bary[...,None]).sum(2),adjust=adj,
                incisor=np.load(RIG/"incisor-edge.npy",allow_pickle=False),
                corners=[model.joint("sculpt_corner_"+side+"_span").id for side in ("right","left")],
                corner_forward=[model.jnt_qposadr[model.joint("sculpt_corner_"+side+"_forward").id] for side in ("right","left")],
                jaw=model.jnt_qposadr[model.joint("instructor_speech_jaw").id])
    _controls[model]=result
    return result


def lip_points(data,c):
    head=c["head"];bones=c["bodies"];xyz=c["xyz"]
    rot=data.xmat[bones].reshape(-1,3,3)
    rhead=data.xmat[head].reshape(3,3)
    rel=np.einsum("ij,bjk->bik",rhead.T,rot)
    pos=(data.xpos[bones]-data.xpos[head])@rhead
    off=pos-np.einsum("bij,bj->bi",rel,c["bind"])
    w=c["weights"]*c["bary"][...,None]
    # Express each linear blend in head-local axes so a head turn cannot be
    # misread as a change in lip separation.
    rotated=np.einsum("njk,lpck->lpcnj",rel,xyz,optimize=True)
    return ((rotated+off[None,None,None,:,:])*w[...,None]).sum(axis=(2,3))


def contact(model,data,c,seal,dental):
    if max(seal,dental)<=.008:return
    mujoco.mj_kinematics(model,data)
    up,lower=lip_points(data,c);difference=up-lower
    # The lateral ends merge naturally into a commissure and have identical
    # support. Constrain the central three quarters of the existing contact rim.
    use=np.arange(8,len(up)-8,2)
    attitude=data.xmat[c["head"]].reshape(3,3)
    bilabial=seal>=dental
    if bilabial:
        anchors=c["mass"][0,use][:,c["adjust"]]-c["mass"][1,use][:,c["adjust"]]
        residual=(np.array([.00022,.00014])-difference[use][:,[0,2]]).ravel()
        strength=seal
    else:
        use=np.arange(20,len(up)-20,2)
        anchors=c["mass"][1,use][:,c["adjust"]].copy()
        anchors[:,:3]=0
        residual=(c["incisor"][use]-lower[use])[:,[0,2]].ravel()
        strength=dental
    joints=c["joints"][:,[0,2]]
    local_axes=data.xaxis[joints.ravel()].reshape(6,2,3)@attitude
    jac=(anchors[:,:,None,None]*np.take(local_axes,[0,2],axis=-1)[None]).transpose(0,3,1,2).reshape(len(use)*2,12)
    regular=np.tile([.115,.09],6);regular[:6]*=1.28
    delta=np.linalg.solve(jac.T@jac+np.diag(regular**2),jac.T@residual).reshape(6,2)
    ids=c["addresses"][:,[0,2]]
    data.qpos[ids]=np.clip(data.qpos[ids]+np.clip(delta,-.011,.011)*strength,
                           model.jnt_range[joints,0],model.jnt_range[joints,1])


def drive(model,data,semantic=None,strength=0.):
    c=controls(model);sample=data.userdata[-56:];has_audio=data.userdata[-57]>.5
    if not has_audio and semantic is None:
        data.qpos[c["jaw"]]=.16*float(strength);return
    if semantic is None:channels=sample[:51].copy()
    else:
        channels=np.asarray(semantic).copy()
        if has_audio:
            # The audio-based predictor carries fine word timing, and the SemTalk
            # face retains expressive, independently varying left and right action units.
            channels[ORAL]=.55*sample[ORAL]+.45*channels[ORAL]
    seal=sample[51] if has_audio else 0.;dental=sample[52] if has_audio else 0.
    open_shape,round_shape,wide_shape=sample[53:56] if has_audio else (0.,0.,0.)
    jaw,close=channels[24],channels[26]
    aperture=.83+.43*open_shape-.20*max(0,round_shape)
    jaw_angle=np.clip(.58*jaw*aperture*(1-.59*close)*(1-.84*seal)*(1-.48*dental),0,.31)
    data.qpos[c["jaw"]]=jaw_angle
    funnel=channels[31];pucker=channels[37]
    lateral=channels[38]-channels[32]
    commissure=(.0052*wide_shape-.0048*round_shape)*(1-.52*seal)
    for side,j,fore in zip((-1,1),c["corners"],c["corner_forward"]):
        index=45 if side==1 else 46
        neutral=.0030*channels[index]+.0022*channels[index-2]-.0032*pucker
        data.qpos[model.jnt_qposadr[j]]=np.clip(side*(neutral+commissure),*model.jnt_range[j])
        # The mobile commissure comes forward over the fixed dental arch as it
        # narrows. Both motion axes are needed to keep the lip outside the teeth.
        data.qpos[fore]=np.clip(.0090*max(0.,round_shape)+.28*max(0.,-commissure),0,.013)
    amounts=np.zeros((6,4))
    for idx,level in enumerate(LEVELS):
        upper=level=="upper"
        for n,band in enumerate(BANDS):
            # The central vermilion receives both sides' recorded action units.
            pair=(0,1) if band=="mid" else ((0,) if band=="left" else (1,))
            grab=lambda j:float(np.mean(channels[[j+i for i in pair]]))
            up,down,smile,stretch,press=grab(47),grab(33),grab(43),grab(45),grab(35)
            side={"right":-1,"mid":0,"left":1}[band]
            middle=1. if not side else .65
            protrude=(.009*funnel+.010*pucker-.004*stretch-.0019*smile+.0055*round_shape)*middle
            spread=side*(.013*stretch+.005*smile-.015*pucker-.009*funnel+commissure)
            if upper:
                height=.0084*up+.0021*channels[42]-.0031*close-.0027*press+.0023*dental
                roll=.70*channels[40]-.25*funnel+.11*close
            else:
                height=-.0076*down+.0030*channels[41]+.0038*close+.0033*press+.0044*dental
                protrude-=.0044*dental
                roll=-.72*channels[39]+.26*funnel-.30*dental
            amounts[3*idx+n]=(protrude,spread+.005*lateral,height,roll)
    j=c["joints"];data.qpos[c["addresses"]]=np.clip(amounts,model.jnt_range[j,0],model.jnt_range[j,1])
    contact(model,data,c,float(seal),float(dental))
