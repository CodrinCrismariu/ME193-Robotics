"""Regressions for measured-state joins and the physical transport contract."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import msgpack
import numpy as np
from scipy.spatial.transform import Rotation
import soundfile as sf

from professor_action.bow_recovery import relaxed_bow_requested, shorten_recovery
from professor_action.human_cospeech import HumanCoSpeech, body_reference
from professor_action.hybrid_motion import Entry, JOIN_TICKS, SpeechArmTracking, SpeechTrack, free_speech_arm
from professor_action.jetson_motion_link import TOPIC, measured_state
from professor_action.kimodo_bridge import Reference, Simulation
from motion.sonic_reference import JOINT_ORDER


class HybridTests(unittest.TestCase):
    def test_plain_bow_can_drop_a_tail_after_a_completed_recovery(self):
        prompt="Bend forward into a bow and return upright"
        self.assertTrue(relaxed_bow_requested(prompt,["Bend forward into a bow","Return upright"]))
        self.assertFalse(relaxed_bow_requested("Bow then raise a hand",["Bow","Raise a hand"]))
        self.assertFalse(relaxed_bow_requested("Bow with both hands behind the back",["Bow with both hands behind the back"]))
        pose=np.zeros((36,36))
        geom=np.zeros((36,8,3))
        geom[:,4:6,2]=-.24
        geom[27:,4:6,2]=.28
        pitch=np.zeros(len(pose))
        pitch[5:15]=np.deg2rad(40.)
        with patch("professor_action.bow_recovery.body_metrics",return_value=dict(points=geom,pitch=pitch)):
            trimmed,receipt=shorten_recovery(None,pose,30)
        self.assertEqual(len(trimmed),18)
        self.assertEqual(receipt["first_unrequested_lift_frame"],27)

    def test_reference_join_starts_from_measured_body_and_rejoins_motion(self):
        q=np.linspace(0.,.58,30)[:,None]*np.ones((1,29))
        base=Rotation.from_euler("z",.3).as_matrix()
        ref=Reference(q,np.repeat(base[None],len(q),axis=0))
        measured=np.r_[[0,0,.79,1,0,0,0],np.full(29,.24)]
        velocity=np.r_[np.zeros(6),np.full(29,.15)]
        rotation=Rotation.from_euler("zyx",[.4,.05,-.18]).as_matrix()
        entry=Entry.from_measurement(ref,4,100,measured,velocity,rotation)
        delta,correction=entry.correction([100,100+JOIN_TICKS])
        np.testing.assert_allclose(ref.joints[4]+delta[0],measured[7:])
        np.testing.assert_allclose(correction[0]@base,rotation)
        np.testing.assert_allclose(delta[1],0)
        np.testing.assert_allclose(correction[1],np.eye(3))

    def test_narration_uses_only_an_unclaimed_arm(self):
        joints=np.zeros((60,29))
        joints[:,22]=np.linspace(0.,.75,len(joints))
        joints[:,15]=np.linspace(0.,.09,len(joints))
        joints[:,17]=np.linspace(0.,.43,len(joints))
        joints[:,22]=np.linspace(0.,1.1,len(joints))
        weights=free_speech_arm(joints)
        self.assertGreater(weights[15],0.)
        self.assertEqual(weights[17],0.)
        np.testing.assert_array_equal(weights[:15],0.)
        np.testing.assert_array_equal(weights[22:],0.)
        joints[:,15]=joints[:,22]
        np.testing.assert_array_equal(free_speech_arm(joints),0.)
        np.testing.assert_array_equal(free_speech_arm(np.zeros_like(joints)),0.)

    def test_speech_arm_feedback_preserves_lower_body_and_joint_limits(self):
        class Encoder:
            def run(self, outputs, inputs):
                return [inputs["obs_dict"]]

        q = np.zeros((51,29))
        q[:,18] = .19
        target = np.full(29,1.)
        tracking = SpeechArmTracking()
        for _ in range(20):
            bias = tracking.update(target, np.zeros(29))
        np.testing.assert_array_equal(bias[:15], 0.)
        self.assertLessEqual(np.max(np.abs(bias[15:])), .22)
        ref = Reference(q, np.tile(np.eye(3), (len(q),1,1)))
        bounds = np.tile([[-.2, .2]], (29, 1))
        result = ref.token(1, np.eye(3), Encoder(), limits=bounds, joint_bias=bias)
        ordered = result[4:294].reshape(10,29)
        np.testing.assert_array_equal(ordered[:,JOINT_ORDER < 15], 0.)
        np.testing.assert_allclose(ordered[:,JOINT_ORDER >= 15], .20, atol=1e-6)
        np.testing.assert_allclose(result[294:584], 0., atol=1e-6)
        tracking.reset()
        np.testing.assert_array_equal(tracking.bias, 0.)

    def test_segment_prepared_after_playback_uses_current_clock_and_cannot_restart_cancelled_turn(self):
        track=SpeechTrack(np.zeros((80,29)),np.tile(np.eye(3),(80,1,1)),np.ones(80,bool),1.6)
        cospeech=Mock()
        del cospeech.stance
        cospeech.prepare.return_value=track
        turn="a"*32
        with TemporaryDirectory() as folder:
            sim=Simulation(None,folder,cospeech=cospeech)
            try:
                self.assertTrue(sim.arm(turn,speech=True,streaming=True))
                sim.audio(turn,part=0,playing=True,offset=.60)
                self.assertIsNone(sim.speech_reference(sim.clock()))
                self.assertTrue(sim.prepare_speech(turn,b"",[],part=0)["ready"])
                reference,tick,key=sim.speech_reference(sim.clock())
                self.assertEqual(key,(turn,0))
                self.assertGreaterEqual(tick,30)
                sim.audio(turn,part=80,playing=True,delay=.25)
                self.assertEqual(sim.speech_reference(sim.clock())[2],(turn,0))
                sim.audio(turn,part=80,playing=True,offset=.02)
                self.assertIsNone(sim.speech_reference(sim.clock()))
                sim.cancel(turn)
                self.assertFalse(sim.prepare_speech(turn,b"",[],part=80)["ready"])
                self.assertFalse(sim.arm(turn,speech=True,streaming=True))
                self.assertIsNone(sim.speech_reference(sim.clock()))
            finally:
                sim.close()

    def test_speech_parts_share_a_heading_after_tracking_error_and_rebase_after_a_move(self):
        sim=Simulation.__new__(Simulation)
        turn="f"*32
        sim.speech_current=turn
        sim.speech_heading=None
        sim.streaming_speech=True
        sim.segment_clocks={0:(0.,2.), 50:(1.,3.)}
        sim.live=Mock()
        initial=Rotation.from_euler("z", .2).as_matrix()
        drifted=Rotation.from_euler("z", .35).as_matrix()
        turned=Rotation.from_euler("z", .95).as_matrix()
        sim.live.orientation.return_value=initial
        sim.owner=("listening",None)
        sim.speech_tracks={}
        angles=Rotation.from_euler("z", [.04,-.08]).as_matrix()
        for offset,rotation in zip((0,50),angles):
            rotations=np.repeat(rotation[None],50,axis=0)
            sim.speech_tracks[turn,offset]=dict(reference=Reference(np.zeros((50,29)),rotations.copy()),
                    rotations=rotations,heading=None,audible=np.ones(50,bool))
        first,_,_=sim.speech_reference(.05)
        np.testing.assert_allclose(first.rotations[0],initial@angles[0])
        sim.owner=("speech",(turn,0))
        sim.live.orientation.return_value=drifted
        second,_,_=sim.speech_reference(1.05)
        np.testing.assert_allclose(second.rotations[0],initial@angles[1])
        self.assertEqual(sim.live.orientation.call_count,1)
        sim.live.orientation.return_value=turned
        sim.owner=("kimodo",turn)
        resumed,_,_=sim.speech_reference(1.2)
        np.testing.assert_allclose(resumed.rotations[0],turned@angles[1])

    def test_stream_heartbeat_expires_and_stop_does_not_cancel_another_turn(self):
        track=SpeechTrack(np.zeros((100,29)),np.tile(np.eye(3),(100,1,1)),np.ones(100,bool),2.)
        cospeech=Mock()
        del cospeech.stance
        cospeech.prepare.return_value=track
        turn="d"*32
        with TemporaryDirectory() as folder:
            sim=Simulation(None,folder,cospeech=cospeech)
            try:
                sim.prepare_speech(turn,b"",[],part=0)
                sim.arm(turn,speech=True,streaming=True)
                sim.audio(turn,part=0,playing=True,offset=.1)
                sim.finish("e"*32)
                self.assertEqual(sim.speech_reference(sim.clock())[2],(turn,0))
                self.assertIsNone(sim.speech_reference(sim.clock()+.49))
            finally:
                sim.close()

    def test_g1_debug_uses_joint_and_imu_measurements(self):
        q=list(np.linspace(-.18,.32,29))
        dq=list(np.linspace(1.,2.,29))
        frame=TOPIC+msgpack.packb(dict(body_q=q,body_dq=dq,base_quat=[1,0,0,0]))
        actual,velocity,quaternion=measured_state(frame)
        np.testing.assert_allclose(actual,q)
        np.testing.assert_allclose(velocity,dq)
        np.testing.assert_allclose(quaternion,[1,0,0,0])
        with self.assertRaises(ValueError):
            measured_state(TOPIC+msgpack.packb(dict(body_q=q[:-1],body_dq=dq,base_quat=[1,0,0,0])))


class HumanMotionTests(unittest.TestCase):
    def test_source_track_follows_exact_waveform_and_keeps_inclination(self):
        sound=BytesIO()
        sf.write(sound,np.zeros(16000,"f4"),16000,format="WAV",subtype="PCM_16")
        wav=sound.getvalue()
        qpos=np.zeros((30,36))
        qpos[:,2]=.79
        qpos[:,3:7]=Rotation.from_euler("y",np.linspace(0.,.2,30)).as_quat()[:,[3,0,1,2]]
        limits=np.repeat([[-3.,3.]],29,axis=0)
        track=body_reference(qpos,30.,wav,limits,None,None)
        self.assertEqual(track.joints.shape,(50,29))
        self.assertEqual(track.seconds,1.)
        self.assertGreater(Rotation.from_matrix(track.rotations[-1]).magnitude(),.15)
        with TemporaryDirectory() as scratch:
            root=Path(scratch)
            folder=root/"matched"
            folder.mkdir()
            sample=folder/"sample-000.npz"
            np.savez_compressed(sample,qpos=qpos,fps=30.)
            (folder/"receipt.json").write_text(json.dumps(dict(
                status="ok",voice_sha256=hashlib.sha256(wav).hexdigest(),
                qpos_sha256=hashlib.sha256(sample.read_bytes()).hexdigest())),encoding="utf8")
            np.save(root/"stance.npy",qpos[0])
            candidate=HumanCoSpeech(root/"stance.npy",tracks=root)
            np.testing.assert_equal(candidate.source(wav,[],None,None)[0],qpos)
            with self.assertRaisesRegex(ValueError,"exact matching"):
                candidate.source(wav+b"wrong",[],None,None)


if __name__=="__main__":
    unittest.main()
