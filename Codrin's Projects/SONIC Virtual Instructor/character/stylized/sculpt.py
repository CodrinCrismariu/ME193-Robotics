"""Fit and sculpt the instructor in 3D. Coordinates here use x across, y up, z forward."""
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/likeness/private/stylized"
MODEL = ROOT / "assets/likeness/models"

def smooth(lo, hi, value):
    t = np.clip((value - lo) / (hi - lo), 0, 1)
    return t*t*(3-2*t)

def morph(p):
    """Preserve the measured feature locations while exaggerating form for a stop-motion puppet."""
    p = np.array(p, dtype=float, copy=True)
    x,y,z = p.T
    side = np.sign(x)
    face = smooth(-.018,.037,z)
    # Expand each orbit about its own center. The eyelid rim and eyeball share this deformation.
    eye = np.exp(-(((abs(x)-.031)/.023)**4 + ((y-.021)/.016)**4)) * smooth(.004,.026,z)
    xx = x + eye*.22*(x-side*.031)
    yy = y + eye*.37*(y-.021)
    zz = z + eye*.002
    # Long cheek and chin, stronger tip/bridge, and a softer upturn at the corners of the mouth.
    xx *= 1.100 - .027 * smooth(.025,.073,-y)*face
    yy *= 1.075
    nose = np.exp(-(x/.014)**2 - ((y+.012)/.027)**2) * smooth(.033,.062,z)
    zz += nose*.0035
    yy -= nose*.0034
    cheek = np.exp(-((abs(x)-.039)/.019)**2-((y+.012)/.020)**2)*face
    zz += .0026*cheek
    # Distinct cheek planes and a shallow furrow beside the muzzle.
    crease=.010+.016*np.clip((-y-.020)/.036,0,1)
    zz -= .0021*np.exp(-((abs(x)-crease)/.0038)**2-((y+.037)/.018)**2)*face
    zz -= .0018*np.exp(-((abs(x)-.047)/.015)**2-((y+.034)/.017)**2)*face
    smile = np.exp(-((abs(x)-.024)/.0085)**2-((y+.045)/.010)**2)*face
    yy += smile*(.00165+.0004*side)
    chin = np.exp(-(x/.026)**2-((y+.072)/.018)**2)*face
    zz += .003*chin
    # A collar-sized neck and no exposed shoulder skirt under the fitted polo.
    neck = smooth(.086,.145,-y)
    xx *= 1-.44*neck
    zz = zz*(1-.25*neck) + .021*neck
    return np.stack([xx,yy,zz],axis=1)

def robot(p):
    return np.asarray(p)[..., [2,0,1]] + np.array([.025, 0, .145])

def loop_components(faces, n):
    e = np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    graph = coo_matrix((np.ones(len(e)),e.T),shape=(n,n)).tocsr()
    _, labels = connected_components(graph,directed=False)
    return labels

def open_flame_basis():
    """Read the pinned 2023 Open binary fetched by character/likeness/photos.py."""
    import hashlib
    raw=(MODEL/"flame-open-basis.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest()!="bd54372750ae5aa312ac63134de9f03eacfa8a6da09cea92d376bb0c66127361":
        raise ValueError("The FLAME Open compact asset differs from the documented input.")
    offset=0
    def take(dtype,shape):
        nonlocal offset
        arr=np.frombuffer(raw,dtype=dtype,count=int(np.prod(shape)),offset=offset).reshape(shape)
        offset+=arr.nbytes
        return arr
    n=5023
    v=take("<f4",(n,3));shape=take("<f4",(n,3,60));take("<f4",(n,3,50))
    f=take("<i4",(9976,3));idx=take("<i4",(105,));bary=take("<f4",(105,3))
    ids=take("<i4",(105,))
    return dict(v_template=v,shapedirs=shape,faces=f,lmk_face_idx=idx,lmk_b_coords=bary,landmark_indices=ids)


def load_face():
    from character.likeness.fit import fit, similarity
    OUT.mkdir(parents=True, exist_ok=True)
    neutral,_,_,_,_ = fit()
    b = open_flame_basis()
    template, tri = b["v_template"].astype(float), b["faces"].astype(int)
    face_ids = tri[b["lmk_face_idx"]]
    bary = b["lmk_b_coords"][:,:,None]
    lm = (template[face_ids]*bary).sum(1)
    shape = b["shapedirs"].astype(float)
    design = (shape[face_ids]*bary[:,:,:,None]).sum(1)
    ids = b["landmark_indices"]
    mp = neutral[ids]
    current = lm
    for _ in range(4):
        rotation, scale, translate = similarity(mp,current)
        target = mp@rotation*scale + translate
        A = design.reshape(-1,shape.shape[2])
        coef = np.linalg.solve(A.T@A + .000028*np.eye(A.shape[1]), A.T@(target-lm).reshape(-1))
        coef = np.clip(coef,-2.4,2.4)
        current = lm + np.einsum("nik,k->ni",design,coef)
    fitted = template + np.einsum("nik,k->ni",shape,coef)
    # A broad post-fit correction transfers remaining identity landmarks smoothly.
    # The nearly overlapping upper/lower-inner-lip anchors are already represented by the PCA fit.
    stable = np.array([i for i,idx in enumerate(ids) if idx not in (13,14,78,308)])[::2]
    pin = np.array([[x,y,z] for x in (-.10,0,.10) for y in (-.14,.13) for z in (-.10,.025)])
    corr = RBFInterpolator(np.concatenate((current[stable],pin)),
        np.concatenate((np.clip((target-current)[stable],-.006,.006),np.zeros_like(pin))),
        kernel="thin_plate_spline", smoothing=.00015)
    fitted += .60*corr(fitted)
    res = (fitted[face_ids]*bary).sum(1)
    anatomical = dict(zip(ids,res))
    components = loop_components(tri,len(template))
    largest = np.bincount(components).argmax()
    body_faces = (components[tri[:,0]]==largest)&(fitted[tri][:,:,1].mean(1)>-.137)
    eyes = [np.flatnonzero(components==i) for i in np.unique(components) if i!=largest]
    return fitted,tri,body_faces,eyes,anatomical

def load_uv(tri):
    vt, indices, f = [], [], []
    for l in (MODEL/"flame-uv.obj").read_text().splitlines():
        s=l.split()
        if not s: continue
        if s[0]=="vt": vt.append([float(s[1]),float(s[2])])
        elif s[0]=="f":
            a=[tuple(int(n)-1 for n in c.split("/")[:2]) for c in s[1:]]
            f.append([c[0] for c in a]); indices.append([c[1] for c in a])
    f=np.asarray(f); idx=np.asarray(indices)
    # The source models share topology but do not promise identical face order or winding.
    lookup={tuple(sorted(row)):dict(zip(row,uv)) for row,uv in zip(f,idx)}
    fi=np.array([[lookup[tuple(sorted(row))][i] for i in row] for row in tri])
    return np.array(vt), fi
