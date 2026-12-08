"""Regression for sparse endpoint keys across a three-part motion."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from professor_action.kimodo_worker import SafeConstraintCrop, pose_frames, read_request


class Keys:
    def __init__(self, frames):
        self.frame_indices = np.asarray(frames)

    def crop_move(self, start, end):
        frames = self.frame_indices
        selected = frames[(frames >= start) & (frames < end)]
        if not len(selected):
            raise AssertionError("Native conditioning received a zero-length frame list")
        return Keys(selected - start)

    def update_constraints(self, data, index):
        index.extend(self.frame_indices.tolist())


class ConstraintCropTests(unittest.TestCase):
    def test_endpoint_keys_skip_an_unconstrained_middle_segment(self):
        output = []
        endpoint_keys = SafeConstraintCrop(Keys([0, 305]))
        for start, end in ((0, 102), (102, 204), (204, 306)):
            endpoint_keys.crop_move(start, end).update_constraints({}, output)
        self.assertEqual(output, [0, 101])


    def test_wrist_keys_are_preserved_and_do_not_become_whole_body_keys(self):
        pose=[0,0,.78,1,0,0,0]+[0]*29
        key=dict(fraction=.64,qpos=pose,effectors=["LeftHand","RightHand"])
        with TemporaryDirectory() as folder:
            request=Path(folder)/"test.json"
            data=dict(id="test",texts=["Bow"],seconds=[4.],start_qpos=pose,end_qpos=pose,key_qpos=[key])
            request.write_text(json.dumps(data),encoding="utf8")
            parsed,_=read_request(request)
            self.assertEqual(parsed["key_qpos"][0]["effectors"],key["effectors"])
            self.assertEqual([ix for ix,_,_ in pose_frames(parsed,120)],[0,119])
            key["effectors"]=["LeftFoot"]
            request.write_text(json.dumps(data),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Wrist keys"):
                read_request(request)


if __name__ == "__main__":
    unittest.main()
