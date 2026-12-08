"""Arduino App Lab entry point for the mounted instructor's microcontroller."""
from pathlib import Path
import json
import time
from arduino.app_utils import App, Bridge

mail = Path("/app/assets/instructor-matrix")
mail.mkdir(parents=True, exist_ok=True)


def serve_matrix():
    request = mail / "request.json"
    if not request.exists():
        time.sleep(.08)
        return
    job = json.loads(request.read_text())
    if time.time() > job["expires"]:
        request.unlink(missing_ok=True)
        return
    try:
        ok = Bridge.call("instructor_matrix", job["text"], timeout=32)
        result = {"id": job["id"], "ok": bool(ok)}
    except Exception as exc:
        result = {"id": job["id"], "ok": False, "error": str(exc)}
    tmp = mail / "answer.tmp"
    tmp.write_text(json.dumps(result))
    tmp.replace(mail / "answer.json")
    request.unlink(missing_ok=True)


App.run(user_loop=serve_matrix)
