"""Select the G1 link and operate the current presentation controller locally."""
import argparse
import hmac
from http.server import BaseHTTPRequestHandler
import ipaddress
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import build_opener, ProxyHandler, Request


PORT = 18488
ADDRESS = f"127.0.0.1:{PORT}"
DIRECT = build_opener(ProxyHandler({}))
CREDENTIAL = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "sonic-instructor" / "g1-operator.key"


def resolve_interface(name):
    if name.casefold() in {"sim", "lo", "localhost", "127.0.0.1"}:
        return dict(name="sim", address="127.0.0.1", connected=True, endpoint="MuJoCo")
    # Pass names as data. Filter by exact alias, including spaces.
    query = """
    $ErrorActionPreference = 'Stop'
    $nic = @(Get-NetAdapter | Where-Object { $_.Name -eq $env:G1_SELECTED_INTERFACE })
    if ($nic.Count -ne 1) { throw 'Select the exact Windows Ethernet adapter name.' }
    if ($nic[0].NdisPhysicalMedium -ne 14 -and $nic[0].MediaType -ne '802.3') {
        throw 'The selected adapter is not Ethernet.'
    }
    $addresses = @(Get-NetIPAddress -InterfaceIndex $nic[0].ifIndex -AddressFamily IPv4 |
        Where-Object AddressState -eq 'Preferred' | Select-Object -ExpandProperty IPAddress)
    @{ name=$nic[0].Name; connected=($nic[0].Status -eq 'Up'); ips=$addresses } | ConvertTo-Json -Compress
    """
    proc = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", query],
                          env={**os.environ, "G1_SELECTED_INTERFACE": name}, text=True,
                          capture_output=True, timeout=15)
    if proc.returncode:
        raise ValueError(proc.stderr.splitlines()[0] if proc.stderr else "Adapter lookup failed")
    nic = json.loads(proc.stdout)
    ips = [ip for ip in nic["ips"] if not ipaddress.IPv4Address(ip).is_loopback]
    if len(ips) > 1:
        raise ValueError("The selected adapter has multiple preferred IPv4 addresses. Select one IPv4 address in the adapter configuration.")
    return dict(name=nic["name"], address=ips[0] if ips else None, connected=nic["connected"], endpoint="G1")


def session_handler():
    class Operator(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, status, value):
            data = json.dumps(value, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            if (self.headers.get("Host") != ADDRESS or self.headers.get("Origin") or
                    not hmac.compare_digest(self.headers.get("Authorization", ""), self.server.credential)):
                return self.reply(403, {"error": "Use the local G1 operator command."})
            sim = self.server.sim
            try:
                if self.path == "/arm":
                    result = sim.arm_output()
                elif self.path == "/disarm":
                    result = sim.disarm_output()
                elif self.path == "/stop":
                    sim.disarm_output()
                    self.server.stopped.set()
                    result = {"stopping": True}
                elif self.path == "/prepare-rehearsal":
                    if self.server.link != resolve_interface("sim"):
                        raise ValueError("A hardware session is active. Rehearsal requires loopback.")
                    result = sim.live.status()
                    if result["state"] in {"fault", "disarmed", "stopped"}:
                        sim.disarm_output()
                        self.server.stopped.set()
                        result = {"stopping": True}
                elif self.path == "/status":
                    result = sim.live.status()
                    timing = sim.live.wire.status(intervals=True)
                    result["command_interval_ms"] = timing.get("command_interval_ms")
                else:
                    return self.reply(404, {"error": "Unknown operator command"})
                self.reply(200, dict(interface=self.server.link, output=result))
            except (RuntimeError, ValueError, OSError) as exc:
                self.reply(409, {"error": str(exc)})

    return Operator


def issue_credential():
    CREDENTIAL.parent.mkdir(parents=True, exist_ok=True)
    value = "Bearer " + secrets.token_urlsafe(32)
    staged = CREDENTIAL.with_suffix(".tmp")
    staged.write_text(value, encoding="ascii")
    staged.replace(CREDENTIAL)
    return value


def operate(action, key=None):
    key = key or CREDENTIAL.read_text(encoding="ascii")
    req = Request("http://" + ADDRESS + "/" + action, data=b"", headers={"Authorization": key})
    try:
        with DIRECT.open(req, timeout=10) as response:
            return json.load(response)
    except HTTPError as exc:
        raise RuntimeError(json.load(exc).get("error", str(exc))) from exc


def operator_listening():
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=4):
            return True
    except ConnectionRefusedError:
        return False
    except TimeoutError:
        # The old listener can have stopped accepting while it drains DDS.
        return True


def prepare_rehearsal():
    if not operator_listening():
        return {"new_session": True}
    result = operate("prepare-rehearsal")
    if result["output"].get("stopping"):
        # The operator socket is reserved first and released after both DDS
        # processes exit. A new loopback publisher must not overlap the old one.
        deadline = time.monotonic() + 35
        while operator_listening():
            if time.monotonic() >= deadline:
                raise RuntimeError("Previous rehearsal is still shutting down.")
            time.sleep(.2)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["describe", "status", "arm", "disarm", "stop", "prepare-rehearsal"])
    parser.add_argument("--interface", default="sim")
    args = parser.parse_args()
    try:
        if args.action == "prepare-rehearsal":
            if args.interface != "sim":
                raise ValueError("Rehearsal requires the sim interface.")
            result = prepare_rehearsal()
        elif args.action == "describe":
            from professor_action.g1_wire import DOMAIN, STATE_TOPIC, CMD_TOPIC
            result = dict(interface=resolve_interface(args.interface), domain=DOMAIN,
                          state=STATE_TOPIC, command=CMD_TOPIC)
        elif args.action == "arm":
            expected = resolve_interface(args.interface)
            key = CREDENTIAL.read_text(encoding="ascii")
            current = operate("status", key)
            if current["interface"] != expected:
                raise ValueError("The running session is bound to a different interface.")
            # A cold simulator loads MuJoCo and discovers DDS concurrently with
            # the tutor and voice services. This wait precedes any motor output.
            deadline = time.monotonic() + (30 if expected["name"] == "sim" else 4)
            while current["output"]["state"] == "idle" and not current["output"]["feedback_ready"]:
                if time.monotonic() >= deadline:
                    raise RuntimeError("No fresh G1 joint and IMU samples on the selected interface.")
                time.sleep(.05)
                current = operate("status", key)
            result = operate("arm", key)
            deadline = time.monotonic() + 5
            while not result["output"].get("engaged"):
                output = result["output"]
                if output.get("fault") or output["state"] in {"stopped", "disarmed"}:
                    raise RuntimeError(output.get("fault_detail") or output.get("fault") or output["state"])
                if time.monotonic() >= deadline:
                    operate("disarm", key)
                    raise RuntimeError("G1 output did not engage within five seconds. Session disarmed.")
                time.sleep(.08)
                result = operate("status", key)
        else:
            result = operate(args.action)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, str(exc) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
