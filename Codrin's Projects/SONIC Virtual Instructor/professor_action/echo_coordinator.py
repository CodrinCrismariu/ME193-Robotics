"""Attach ECHO-G references to the speech and SONIC clocks."""
import base64
import hashlib
from io import BytesIO
import json
import shlex
import subprocess
from uuid import uuid4
from urllib.request import Request,urlopen

import numpy as np

from professor_action.human_cospeech import HumanCoSpeech, body_reference
from motion.sonic import REST


class EchoCoSpeech:
    def __init__(self,stance=None,*,tracks=None,worker=None,spool=None):
        if sum(map(bool,(tracks,worker,spool)))!=1:
            raise ValueError("Choose an exact ECHO-G archive or a running ECHO-G worker")
        from professor_action.hybrid_motion import stance_reference

        self.stance=stance_reference(stance) if stance else np.r_[[0.,0.,.789,1.,0.,0.,0.],REST]
        self.replay=HumanCoSpeech(stance,tracks=tracks) if tracks and stance else None
        if tracks and self.replay is None:
            raise ValueError("An archived ECHO-G comparison requires --speech-stance")
        self.worker=worker.rstrip("/") if worker else None
        self.spool=spool
        self.last_timing={}

    def generate(self,body):
        if self.spool:
            ident=uuid4().hex
            directory=shlex.quote(self.spool.directory)
            command=(f'cd {directory} && test -f ready && umask 077 && '
                     f'cat > requests/.{ident}.upload && mv requests/.{ident}.upload requests/{ident}.json || exit 21; '
                     f'deadline=$(($(date +%s)+58)); result=results/{ident}; '
                     'until test -f "$result.npz"; do '
                     'if test -f "$result.error"; then cat "$result.error" >&2; exit 22; fi; '
                     'if test "$(date +%s)" -ge "$deadline"; then exit 124; fi; sleep .12; done; '
                     'cat "$result.npz"')
            try:
                return self.spool.remote(command,body,timeout=65)
            except subprocess.CalledProcessError as exc:
                detail=(exc.stderr or b"").decode(errors="replace")[:300]
                raise RuntimeError(f"Private ECHO-G worker failed ({exc.returncode}): {detail}") from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("The private ECHO-G relay did not return a result in time.") from exc
        request=Request(self.worker+"/generate",data=body,headers={"Content-Type":"application/json"})
        try:
            with urlopen(request,timeout=65.) as response:
                return response.read(2_000_001)
        except OSError as error:
            raise RuntimeError(f"ECHO-G worker unavailable: {error}") from error

    def prepare(self,wav,words,limits,model=None,reply=None):
        if self.replay:
            qpos,fps=self.replay.source(wav,words,reply,model)
        else:
            text=reply or " ".join(word[2] for word in words)
            body=json.dumps(dict(pcm=base64.b64encode(wav).decode("ascii"),reply=text)).encode()
            raw=self.generate(body)
            if len(raw)>2_000_000:
                raise ValueError("Oversized ECHO-G result")
            with np.load(BytesIO(raw),allow_pickle=False) as result:
                if str(result["voice_sha256"])!=hashlib.sha256(wav).hexdigest():
                    raise ValueError("ECHO-G result does not match the spoken waveform")
                qpos,fps=result["qpos"],float(result["fps"])
                self.last_timing=json.loads(str(result["timing"]))
        # The model already predicts G1 joints. Use the normal audio-clock
        # interpolation and joint bounds without human retargeting or foot IK.
        return body_reference(qpos,fps,wav,limits,None,self.stance)
