"""Portable reference observations and streaming native SONIC encoding for the G1."""
import numpy as np


# Published G1 body order used by the SONIC reference encoder.
JOINT_ORDER=np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28])


def reference_inputs(joints, rotations, frames):
    """Reference-mode observation; frames and future samples are in units of 20 ms."""
    frames=np.asarray(frames,dtype=int)
    horizon=np.minimum(frames[:,None]+5*np.arange(10),len(joints)-1)
    velocity=np.diff(joints,axis=0,append=joints[-1:])*50
    rows=np.zeros((len(frames),1762),dtype="f4")
    rows[:,4:294]=joints[horizon][:,:,JOINT_ORDER].reshape(-1,290)
    rows[:,294:584]=velocity[horizon][:,:,JOINT_ORDER].reshape(-1,290)
    rows[:,601:661]=(rotations[frames,None].swapaxes(-1,-2)@rotations[horizon][:,:,:,:2]).reshape(-1,60)
    return rows


class ReferenceStream:
    def __init__(self, joints, target_orientation, encoder):
        frames=np.arange(len(joints))
        self.rows=reference_inputs(joints,np.broadcast_to(target_orientation,(len(joints),3,3)),frames)
        self.orientation=target_orientation
        self.encoder=encoder

    def token(self, index, measured_orientation, joint_bias=None):
        row=self.rows[index:index+1]
        if joint_bias is not None:
            row = row.copy()
            row[:, 4:294].reshape(10, 29)[:] += joint_bias[JOINT_ORDER]
        row[0,601:661]=np.tile((measured_orientation.T@self.orientation[:,:2]).flatten(),10)
        return self.encoder.run(["encoded_tokens"],{"obs_dict":row})[0][0]
