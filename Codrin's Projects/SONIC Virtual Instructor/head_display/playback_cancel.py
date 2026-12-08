"""Interrupt only the spoken turn reserved by the requesting display."""


def cancel_owned(app, data):
    player=data.get("player")
    with app.lock:
        stream=app.stream
    if not player or stream is None or data.get("turn")!=stream.id:
        return False
    with stream.cv:
        if stream.owner!=player or stream.cancel.is_set():
            return False
        if stream.complete and stream.ended>=len(stream.parts)-1:
            return False
        stream.user_interrupted=True
        stream.cancel.set()
        stream.mark("interrupted")
        stream.cv.notify_all()
    prepared=getattr(stream,"prepared_reply",None)
    if prepared is not None:
        prepared.close()
    bridge=getattr(app,"kimodo",None)
    if bridge is not None:
        try:
            bridge.cancel(stream.id)
        except (OSError,ValueError):
            pass
    return True


def cancelled_reply(stream, motion):
    return dict(state="cancelled",playback="cancelled",motion=motion,
                reference_frames=stream.frames,parts=len(stream.parts))
