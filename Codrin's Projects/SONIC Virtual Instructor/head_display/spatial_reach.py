"""Realize sparse language goals using the robot's geometry and a recorded-motion prior."""
import json
from pathlib import Path

import numpy as np

from head_display.reach_curve import ReachCurve


class ReachGeometry:
    """Forward kinematics and point Jacobians in the measured pelvis frame."""

    def __init__(self, path):
        with np.load(path,allow_pickle=False) as src:
            self.data = dict(src)
        d = self.data
        self.names = {str(s): i for i,s in enumerate(d["names"])}
        self.hinges = np.flatnonzero(d["joint"] >= 0)
        self.eye = np.eye(3)
        x,y,z = d["axis"].T
        zeros = np.zeros_like(x)
        self.skew = np.stack([zeros,-z,y,z,zeros,-x,-y,x,zeros],axis=-1).reshape(-1,3,3)
        self.skew2 = self.skew @ self.skew
        self.mask = d["ancestors"][d["bodies"]]

    def forward(self, q):
        d=self.data
        angles=np.zeros(len(d["parents"]))
        angles[self.hinges]=q[d["joint"][self.hinges]]
        rot=self.eye+np.sin(angles)[:,None,None]*self.skew+(1-np.cos(angles))[:,None,None]*self.skew2
        bind=d["orientation"] @ rot
        world=np.empty_like(bind); world[0]=self.eye
        pos=np.zeros((len(world),3)); axes=np.zeros((29,3)); pivots=np.zeros_like(axes)
        for i in range(1,len(world)):
            parent=d["parents"][i]
            world[i]=world[parent] @ bind[i]
            pos[i]=pos[parent] + world[parent] @ d["translation"][i]
            j=d["joint"][i]
            if j>=0:
                axes[j]=world[i] @ d["axis"][i]
                pivots[j]=pos[i]
        pts=pos[d["bodies"]]+(world[d["bodies"]] @ d["offsets"][:,:,None])[:,:,0]
        jac=np.cross(axes[None,:,:],pts[:,None,:]-pivots[None,:,:])*self.mask[:,:,None]
        return pts,jac.transpose(0,2,1)

    def constraints(self, contacts):
        if not 1<=len(contacts)<=2:
            raise ValueError("Expected one or two effector constraints")
        hands=[g["hand"] for g in contacts]
        if len(set(hands))!=len(hands) or any(x not in ("left","right") for x in hands):
            raise ValueError("A palm can have only one target")
        endpoints=np.array([self.names[x+"_palm"] for x in hands])
        anchors=np.array([self.names[g["anchor"]] for g in contacts])
        offsets=np.array([g["offset"] for g in contacts],dtype=float)
        if offsets.shape!=(len(hands),3) or not np.isfinite(offsets).all() or np.any(np.abs(offsets)>.8):
            raise ValueError("Invalid spatial offset")
        return endpoints, anchors, offsets

    def correction(self, measured, contacts):
        """Damped joint correction for observed palm errors while keeping support feet steady."""
        endpoints, anchors, offsets = contacts
        points, jac = self.forward(measured)
        errors = offsets - (points[endpoints] - points[anchors])
        feet = [self.names["left_foot"], self.names["right_foot"]]
        shape = (len(endpoints) * 3, 29)
        hand_rows = (jac[endpoints] - jac[anchors]).reshape(shape)
        foot_rows = .55 * jac[feet, :2].reshape(-1, 29)
        support = .55 * (jac[feet[0], 2] - jac[feet[1], 2])
        matrix = np.vstack((hand_rows, foot_rows, support))
        residual = np.r_[errors.ravel(), np.zeros(len(foot_rows) + 1)]
        update = matrix.T @ np.linalg.solve(matrix @ matrix.T + .08**2 * np.eye(len(matrix)), residual)
        return update, float(np.linalg.norm(errors, axis=1).max())

    def solve(self, start, contacts):
        endpoints, anchors, offsets = self.constraints(contacts)
        q0=np.array(start,dtype=float)
        if q0.shape!=(29,) or not np.isfinite(q0).all():
            raise ValueError("Expected a finite measured G1 posture")
        limits=self.data["limits"]
        low,high=limits[:,0]+.006,limits[:,1]-.006
        feet=np.array([self.names["left_foot"],self.names["right_foot"]])
        feet_start=self.forward(q0)[0][feet]
        regularizer=.012/np.maximum(.48,(high-low)*.38)
        # Preserve the horizontal support polygon and level of both feet, while
        # permitting a coordinated rise or squat by the whole body.
        def linearize(q):
            points,jac=self.forward(q)
            error=points[endpoints]-points[anchors]-offsets
            foot=points[feet]-feet_start; jf=jac[feet]
            residual=np.r_[error.ravel(),.55*foot[:,:2].ravel(),.55*(foot[0,2]-foot[1,2]),regularizer*(q-q0)]
            matrix=np.vstack([(jac[endpoints]-jac[anchors]).reshape(-1,29),.55*jf[:,:2].reshape(-1,29),
                              .55*(jf[0,2]-jf[1,2]),np.diag(regularizer)])
            return residual,matrix,error

        best=None
        # Restarts cover redundant joint configurations using the same procedure
        # for every effector, landmark and spoken instruction.
        rng=np.random.default_rng(19394)
        for restart in range(3):
            q=np.clip(q0 if not restart else q0+rng.normal(0,.32,29),low,high)
            damping=.04
            for _ in range(50):
                residual,jac,_=linearize(q)
                delta=np.linalg.solve(jac.T@jac+damping**2*np.eye(29),-jac.T@residual)
                delta/=max(1,float(np.max(np.abs(delta)))/.28)
                candidate=np.clip(q+delta,low,high)
                candidate_loss=np.linalg.norm(linearize(candidate)[0])
                if candidate_loss+1e-8 < np.linalg.norm(residual):
                    q=candidate;damping=max(.005,damping*.8)
                else:
                    damping*=2
                    if damping>.8:break
            residual,_,error=linearize(q)
            objective=float(np.linalg.norm(residual))
            accuracy=float(np.linalg.norm(error,axis=1).max())
            if best is None or objective<best[0]:best=(objective,accuracy,q.copy())
            if accuracy<.02:break
        return best[2],best[1]


class SpatialReach:
    def __init__(self, bundle):
        root=Path(bundle)
        self.body=ReachGeometry(root/"robot-geometry.npz")
        self.curve=ReachCurve(root/"reach-curve.npz")
        config = root / "tracking.json"
        settings = json.loads(config.read_text()) if config.exists() else {}
        self.contact_gain = float(settings.get("selected_gain", 0.))
        self.track_approach = bool(settings.get("track_approach", False))

    def withdraw(self, measured, velocity, listening, seconds=None):
        lo,hi=self.body.data["limits"].T
        seconds=self.curve.duration(measured,listening) if seconds is None else seconds
        return np.clip(self.curve(measured,listening,seconds,start_velocity=velocity),lo,hi)
