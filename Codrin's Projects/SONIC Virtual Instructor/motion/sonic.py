"""Native 50 Hz G1 SONIC rollouts using ONNX Runtime and MuJoCo.

Observation layout, order, gains and scales follow NVIDIA's published G1 Web demo:
https://nvlabs.github.io/GEAR-SONIC/js/policy.js
"""
from pathlib import Path
import numpy as np
import onnxruntime as ort
from scipy.spatial.transform import Rotation
import mujoco
from motion.sonic_reference import JOINT_ORDER, reference_inputs

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT/"assets"
IL = JOINT_ORDER
MJ = np.argsort(IL)
REST = np.array([-.312,0,0,.669,-.363,0]*2 + [0,0,0] + [.2,.2,0,.6,0,0,0] + [.2,-.2,0,.6,0,0,0])
KP = np.array([99.0984,99.0984,40.1792,99.0984,28.5012,28.5012]*2 + [40.1792,28.5012,28.5012]+([14.2506]*5+[16.7783]*2)*2)
KD = np.array([6.3088,6.3088,2.5579,6.3088,1.8144,1.8144]*2+[2.5579,1.8144,1.8144]+([.9072]*5+[1.0681]*2)*2)
SCALE = np.array([.3507,.3507,.5475,.3507,.4386,.4386]*2 + [.5475,.4386,.4386] + ([.4386]*5+[.0745]*2)*2)
LIMIT = np.array([88,88,88,139,50,50]*2+[88,50,50]+([25]*5+[5]*2)*2)
FPS = 50


def session(name):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(ASSETS/(name+".onnx")), opts, providers=["CPUExecutionProvider"])


def g1_observations(joints, quaternion, sample_frames):
    """Reference-mode encoder inputs, using the demonstrated root as current attitude."""
    r = Rotation.from_quat(quaternion[:,[1,2,3,0]]).as_matrix()
    return reference_inputs(joints,r,sample_frames)


def rollout(tokens, model=None, decoder=None):
    """Every returned pose is integrated by MuJoCo under SONIC's decoded torques."""
    model = model if model is not None else mujoco.MjModel.from_xml_path(str(ASSETS/"robot/scene.xml"))
    decoder = decoder if decoder is not None else session("model_decoder")
    return _integrate(len(tokens),lambda i,base: tokens[i],model,decoder)


class G1Decoder:
    """Persistent SONIC decoder shared by the local and DDS feedback plants."""
    def __init__(self, decoder):
        self.decoder=decoder
        self.history=[np.zeros((10,dim),np.float32) for dim in (3,29,29,29,3)]
        self.history[-1][:,2]=-1
        self.last=np.zeros(29,np.float32)

    def measurements(self, joints, velocities, gyro, matrix):
        return gyro,(joints-REST)[IL],velocities[IL],self.last,-matrix[2,:]

    def seed(self, joints, velocities, gyro, matrix):
        self.last=((joints-REST)/SCALE)[IL].astype(np.float32)
        for window,value in zip(self.history,self.measurements(joints,velocities,gyro,matrix)):
            window[:]=value

    def target(self, token, joints, velocities, gyro, matrix):
        for window,value in zip(self.history,self.measurements(joints,velocities,gyro,matrix)):
            window[:-1]=window[1:]
            window[-1]=value
        obs=np.concatenate([token,*(window.ravel() for window in self.history)]).astype(np.float32)[None]
        self.last=self.decoder.run(["action"],{"obs_dict":obs})[0][0]
        return REST+self.last[MJ]*SCALE


class G1Simulation(G1Decoder):
    """The same persistent policy and physics state serves live packets and offline turns."""
    def __init__(self,model,decoder):
        super().__init__(decoder)
        self.model=model
        self.data=mujoco.MjData(model)
        self.data.qpos[:]=np.r_[[0,0,.789,1,0,0,0],REST]
        mujoco.mj_forward(model,self.data)
        self.substeps=round(1/(FPS*model.opt.timestep))

    def orientation(self):
        return Rotation.from_quat(self.data.qpos[[4,5,6,3]]).as_matrix()

    def step(self,token,matrix=None):
        data=self.data
        if matrix is None:matrix=self.orientation()
        target=self.target(token,data.qpos[7:],data.qvel[6:],data.qvel[3:6],matrix)
        for _ in range(self.substeps):
            data.ctrl[:] = np.clip(KP*(target-data.qpos[7:]) - KD*data.qvel[6:],-LIMIT,LIMIT)
            mujoco.mj_step(self.model,data)


def _integrate(count,token_at,model,decoder):
    sim=G1Simulation(model,decoder)
    trace=[sim.data.qpos.copy()]
    for index in range(count):
        matrix=sim.orientation()
        sim.step(token_at(index,matrix),matrix)
        trace.append(sim.data.qpos.copy())
    return np.asarray(trace)


def reserve_stance():
    obs = g1_observations(REST[None],np.array([[1,0,0,0]]),[0])
    return session("model_encoder").run(["encoded_tokens"],{"obs_dict":obs})[0][0]


def body_metrics(model, poses):
    data = mujoco.MjData(model)
    names = ["pelvis","torso_link","left_shoulder_pitch_link","right_shoulder_pitch_link",
             "left_wrist_yaw_link","right_wrist_yaw_link","left_knee_link","right_knee_link"]
    idx = [model.body(n).id for n in names]
    xyz, torso = [], []
    for q in poses:
        data.qpos[:] = q
        mujoco.mj_kinematics(model,data)
        xyz.append(data.xpos[idx].copy())
        torso.append(data.xmat[idx[1]].reshape(3,3).copy())
    pts = np.asarray(xyz)
    root = Rotation.from_quat(poses[:,[4,5,6,3]]).as_matrix()
    local = np.einsum("tij,tki->tkj", root, pts-pts[:,:1])
    return {"points":pts,"local":local,"height":poses[:,2],
            "yaw":np.unwrap(np.arctan2(root[:,1,0],root[:,0,0])),
            "pitch":np.arcsin(np.clip(-np.array(torso)[:,2,0],-1,1))}


def summarize(model, poses):
    m = body_metrics(model,poses)
    p = m["points"]
    return {"min_pelvis_m":round(float(m["height"].min()),3),
            "max_pelvis_m":round(float(m["height"].max()),3),
            "heading_change_deg":round(float(np.rad2deg(m["yaw"][-1]-m["yaw"][0])),1),
            "max_left_wrist_above_shoulder_m":round(float((p[:,4,2]-p[:,2,2]).max()),3),
            "max_right_wrist_above_shoulder_m":round(float((p[:,5,2]-p[:,3,2]).max()),3),
            "max_torso_pitch_deg":round(float(np.rad2deg(m["pitch"].max())),1)}
