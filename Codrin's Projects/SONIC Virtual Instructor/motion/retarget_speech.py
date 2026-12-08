"""Retarget captured SMPL-X upper-arm/forearm directions to the G1's shoulder and elbow."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from motion.sonic import REST



def unit(vector):
    return vector/np.maximum(1e-6,np.linalg.norm(vector,axis=-1,keepdims=True))


def apply(matrix,vector):
    return np.einsum("...ij,...j->...i",matrix,vector)


class Arm:
    def __init__(self,model,side):
        names=["shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw"]
        links=[model.body(side+"_"+n+"_link") for n in names]
        self.pos=[link.pos.copy() for link in links]
        self.rot=[Rotation.from_quat(link.quat[[1,2,3,0]]).as_matrix() for link in links]
        joints=[model.joint(side+"_"+n+"_joint") for n in names[:4]]
        self.axes=[j.axis.copy() for j in joints]
        limits=np.array([j.range.copy() for j in joints])
        self.lo,self.hi=limits[:,0]+.015,limits[:,1]-.015
        self.rest=REST[15:19].copy() if side=="left" else REST[22:26].copy()
        self.sign=1 if side=="left" else -1

    def frame(self,angles):
        n=len(angles)
        origin=np.zeros((n,3))
        orientation=np.tile(np.eye(3),(n,1,1))
        origins,axes=[],[]
        for j in range(7):
            origin=origin+apply(orientation,self.pos[j])
            orientation=orientation @ self.rot[j]
            if j<4:
                origins.append(origin)
                axes.append(apply(orientation,self.axes[j]))
                orientation=orientation @ Rotation.from_rotvec(angles[:,j,None]*self.axes[j]).as_matrix()
        shoulder,elbow=origins[0],origins[3]
        wrist=origin
        def derivative(endpoint,stop):
            cols=[np.cross(axes[j],endpoint-origins[j]) if j<stop else np.zeros_like(endpoint) for j in range(4)]
            return np.stack(cols,axis=2)
        upper=elbow-shoulder
        lower=wrist-elbow
        du=derivative(elbow,3)
        dl=derivative(wrist,4)-du
        def normalized(v,d):
            u=unit(v)
            proj=d-u[:,:,None]*np.einsum("ni,nik->nk",u,d)[:,None,:]
            return u,proj/np.linalg.norm(v,axis=1)[:,None,None]
        u,ju=normalized(upper,du)
        v,jv=normalized(lower,dl)
        return np.concatenate([u,v],axis=1),np.concatenate([ju,jv],axis=1)

    def solve(self,target):
        q=np.tile(self.rest,(len(target),1))
        ridge=.065
        for _ in range(9):
            pred,j=self.frame(q)
            jt=j.transpose(0,2,1)
            rhs=apply(jt,target-pred)+.007*(self.rest-q)
            # Keep a specialist wrist orientation feasible at the elbow singularity.
            delta=np.linalg.solve(jt@j+ridge*np.eye(4)[None],rhs[...,None])[...,0]
            q=np.clip(q+delta.clip(-.36,.36),self.lo,self.hi)
        pred,_=self.frame(q)
        cos=np.sum(pred.reshape(-1,2,3)*target.reshape(-1,2,3),axis=2).clip(-1,1)
        return q,float(np.median(np.rad2deg(np.arccos(cos))))


class Retarget:
    def __init__(self,model):
        self.arms=[Arm(model,"left"),Arm(model,"right")]

    def __call__(self,poses):
        r=Rotation.from_rotvec(poses.reshape(-1,3)).as_matrix().reshape(len(poses),-1,3,3)
        joints=np.tile(REST,(len(poses),1))
        body=r[:,3]@r[:,6]@r[:,9]
        basis=np.array([[0,0,1],[1,0,0],[0,1,0]])
        body=basis @ body @ basis.T
        eul=Rotation.from_matrix(body).as_euler("ZXY")
        # The full captured spine is represented by three G1 waist joints over stable feet.
        joints[:,12:15]=np.clip(.78*eul,[-.52,-.20,-.20],[.52,.20,.31])
        errors=[]
        for arm,collar,shoulder,elbow,wrist,start in zip(self.arms,(13,14),(16,17),(18,19),(20,21),(15,22)):
            upper=r[:,collar]@r[:,shoulder]
            fore=upper@r[:,elbow]
            x=np.array([arm.sign,0.,0.])
            target=np.concatenate([apply(upper,x)[:,[2,0,1]],apply(fore,x)[:,[2,0,1]]],axis=1)
            q,error=arm.solve(target)
            joints[:,start:start+4]=q
            # Small wrist orientation changes are preserved from the captured rotation.
            wr=Rotation.from_matrix(r[:,wrist]).as_rotvec()
            joints[:,start+4:start+7]=np.clip(wr[:,[0,2,1]]*np.array([arm.sign,.65,.65]),-.65,.65)
            errors.append(error)
        return gaussian_filter1d(joints,sigma=.65,axis=0,mode="nearest"),errors

