"""Pair the native iPhone client with the laptop coordinator over HTTPS."""
import argparse
from contextlib import ExitStack, closing, contextmanager
import hashlib
from http.client import HTTPSConnection
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import socket
import ssl
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
BOARD = "10.243.94.25"
HTTPS_PORT = 8091
COORDINATOR_PORT = 18485
VOICE_PORT = 18486
SERVICE_TYPE = "_sonic-professor._tcp.local."
PRIVATE_NETWORKS = tuple(map(ipaddress.IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


def fetch(connection, path, *, cookie=None):
    connection.request("GET", path, headers={"Cookie": cookie} if cookie else {})
    response = connection.getresponse()
    return response.status, response.headers, response.read()


def save_json(path, data):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def laptop_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect((BOARD, HTTPS_PORT))
        address = route.getsockname()[0]
    if not any(ipaddress.IPv4Address(address) in network for network in PRIVATE_NETWORKS):
        raise ValueError("Connect the laptop to the private instructor network.")
    return address


def laptop_hostname(output):
    root = (output / "laptop-tls/display-root.cer").read_bytes()
    return f"sonic-professor-{hashlib.sha256(root).hexdigest()[:24]}.local"


def provision_laptop(output, address):
    from head_display.display_certificate import create, openssl_executable

    tls = output / "laptop-tls"
    if not (tls / "display.pem").exists():
        create(address, tls)
    verification = subprocess.run([openssl_executable(), "verify", "-purpose", "sslserver",
                                   "-CAfile", str(tls / "display-root.pem"), str(tls / "display.pem")],
                                  capture_output=True)
    if verification.returncode:
        raise ValueError("Renew the laptop certificate and provision the iPhone again.")
    config = output / "phone-access.json"
    receipt = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
    origin = f"https://{address}:{HTTPS_PORT}/talk"
    saved = receipt.get("laptop_url")
    query = urlsplit(saved).query if saved else "pair=" + secrets.token_urlsafe(24)
    if not re.fullmatch(r"pair=[A-Za-z0-9_-]{32}", query):
        raise ValueError("Invalid laptop pairing information")
    entry = origin + "?" + query
    if entry != saved:
        receipt["laptop_url"] = entry
        save_json(config, receipt)
    return entry


def laptop_display(output, entry):
    from head_display.display_server import serve

    url = urlsplit(entry)
    tls = output / "laptop-tls"
    return serve(None, f"http://127.0.0.1:{COORDINATOR_PORT}",
                 url.hostname, HTTPS_PORT, tls / "display.pem", tls / "display.key",
                 pairing_token=parse_qs(url.query)["pair"][0], native_api=True, native_hostname=laptop_hostname(output),
                 voice_media=f"http://127.0.0.1:{VOICE_PORT}")[0]


def check_laptop(output, entry):
    url = urlsplit(entry)
    trust = ssl.create_default_context(cafile=str(output / "laptop-tls/display-root.pem"))
    trust.check_hostname = False
    leaf = ssl.PEM_cert_to_DER_cert((output / "laptop-tls/display.pem").read_text(encoding="ascii"))
    with closing(HTTPSConnection(url.hostname, url.port, context=trust, timeout=3)) as connection:
        connection.connect()
        if connection.sock.getpeercert(binary_form=True) != leaf:
            raise RuntimeError("The laptop API certificate differs from the provisioned certificate.")
        denied, _, _ = fetch(connection, "/api/state")
        paired, headers, _ = fetch(connection, "/talk?" + url.query)
        cookie = headers.get("Set-Cookie", "").split(";", 1)[0]
        if denied != 403 or paired != 303 or not cookie:
            raise RuntimeError("The laptop face pairing check failed.")
        page, _, _ = fetch(connection, "/talk", cookie=cookie)
        state, _, data = fetch(connection, "/api/state", cookie=cookie)
        if page != 200 or state != 200 or json.loads(data).get("app") != "sonic-instructor":
            raise RuntimeError("The laptop face cannot reach the instructor coordinator.")
    return {"tls_ip_and_pairing": True, "coordinator_http": state, "face_http": page}


@contextmanager
def advertise_laptop(output, address):
    from zeroconf import IPVersion, ServiceInfo, Zeroconf

    host = laptop_hostname(output)
    name = host.removesuffix(".local")
    info = ServiceInfo(SERVICE_TYPE, f"{name}.{SERVICE_TYPE}", addresses=[socket.inet_aton(address)],
                       port=HTTPS_PORT, server=host + ".")
    with closing(Zeroconf(interfaces=[address], ip_version=IPVersion.V4Only)) as discovery:
        discovery.register_service(info)
        try:
            yield
        finally:
            discovery.unregister_service(info)


def maintain_advertisement(output, address):
    from zeroconf import NonUniqueNameException

    retry = 0
    active = False
    with ExitStack() as advertising:
        while laptop_address() == address:
            if not active and time.monotonic() >= retry:
                try:
                    advertising.enter_context(advertise_laptop(output, address))
                    active = True
                except (NonUniqueNameException, OSError, RuntimeError) as error:
                    if retry == 0:
                        print(f"Native phone discovery: {error}", file=sys.stderr, flush=True)
                    retry = time.monotonic() + 15
            time.sleep(2)


@contextmanager
def supervisor_lock(output):
    with (output / "relay.lock").open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        yield True


def supervise(output):
    with supervisor_lock(output) as acquired:
        if not acquired:
            return
        delay = 3
        last_error = None
        while True:
            try:
                address = laptop_address()
                with laptop_display(output, provision_laptop(output, address)) as listener:
                    save_json(output / "native-api-status.json", {"pid": os.getpid(), "host": address})
                    server = threading.Thread(target=listener.serve_forever, daemon=True)
                    server.start()
                    try:
                        maintain_advertisement(output, address)
                    finally:
                        listener.shutdown()
                        server.join()
            except (OSError, ValueError, RuntimeError) as error:
                if str(error) != last_error:
                    print(f"Native phone API: {error}", file=sys.stderr, flush=True)
                    last_error = str(error)
                time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/professor-action/presentation-rehearsal/phone")
    parser.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.supervise:
        supervise(output)
        return
    entry = provision_laptop(output, laptop_address())
    with (output / "supervisor-errors.log").open("ab") as errors:
        subprocess.Popen([sys.executable, "-B", "-m", "professor_action.presentation_phone",
                          "--supervise", "--output", str(output)], cwd=ROOT, stdin=subprocess.DEVNULL,
                         stdout=errors, stderr=errors, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                         start_new_session=os.name != "nt")
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        try:
            check_laptop(output, entry)
            print(f"Native iPhone API available on {urlsplit(entry).netloc}")
            return
        except (OSError, RuntimeError, ValueError):
            time.sleep(.5)
    raise SystemExit(f"The iPhone API is unavailable. See {output / 'supervisor-errors.log'}.")


if __name__ == "__main__":
    main()
