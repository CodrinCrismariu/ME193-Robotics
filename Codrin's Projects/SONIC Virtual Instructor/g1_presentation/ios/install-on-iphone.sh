#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
out=../../runs/professor-action/presentation-rehearsal/phone
mkdir -p -- "$out"
state="$out/usb-install-status.txt"
stage() { printf '%s\n' "$1" > "$state"; }
report_error() {
    local failed_stage
    failed_stage=$(cat "$state")
    stage "Stopped during $failed_stage"
    echo "Installation stopped during $failed_stage."
}
trap report_error ERR
tool_dir="$HOME/.cache/sonic-professor-iphone"
mkdir -p -- "$tool_dir"
version=1.24.0
checksum=dbfd9d7216f077c84c171b688c4173c37c23ca76bf7fd185d1a9ae8a53dab59f
verify_tool() { printf '%s  %s\n' "$checksum" "$1" | sha256sum --status --check; }
if [[ ! -x "$tool_dir/xtool" ]] || ! verify_tool "$tool_dir/xtool"; then
    stage "preparing iPhone signing tool"
    curl -fsSL --retry 2 -o "$tool_dir/xtool.download" "https://github.com/xtool-org/xtool/releases/download/$version/xtool-x86_64.AppImage"
    verify_tool "$tool_dir/xtool.download"
    chmod 700 "$tool_dir/xtool.download"
    mv -- "$tool_dir/xtool.download" "$tool_dir/xtool"
fi
export PATH="$tool_dir:$PATH"
export APPIMAGE_EXTRACT_AND_RUN=1
mapfile -t devices < <(idevice_id -l)
if [[ ${#devices[@]} != 1 ]]; then
    echo "Connect just the presentation iPhone, unlock it, and retry."
    stage "Expected one USB iPhone"; exit 1
fi
phone_id=${devices[0]}
mobile="$HOME/calib/venv/bin/pymobiledevice3"
stage "reading the current iPhone pairing configuration"
if [[ ! -f "$out/laptop-tls/display-root.cer" ]]; then
    echo "Start the classroom rehearsal to generate the iPhone laptop certificate."
    exit 1
fi
laptop_url=
if [[ -f "$out/phone-access.json" ]]; then
    laptop_url=$(python3 - "$out/phone-access.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as config_file:
    url = json.load(config_file).get("laptop_url") or ""
if url and (not isinstance(url, str) or not url.startswith("https://") or "\n" in url or "\r" in url):
    sys.exit("Invalid iPhone laptop pairing configuration")
print(url)
PY
)
fi
stage "building iPhone app"
bash ./build-wsl.sh "$out"
stage "signing for this iPhone and installing over USB"
# The install operation registers this UDID before it requests a profile.
install_app() {
    timeout --kill-after=5s 55s xtool install --usb --udid "$phone_id" "$out/Professor-unsigned.ipa"
}
install_with_usb_bridge() {
    stage "signing an iPhone archive for the USB bridge"
    bash ./build-wsl.sh "$out" --sign
    stage "installing the signed archive over the USB bridge"
    timeout --kill-after=5s 60s "$HOME/calib/venv/bin/python" - "$phone_id" "$out/Professor.ipa" <<'PY'
import sys

from pymobiledevice3.__main__ import main
from pymobiledevice3.services.afc import AfcService

# The Windows Apple Device bridge can reset a connection on large AFC writes.
AfcService.fwrite.__defaults__ = (128 * 1024,)
sys.argv[1:] = ["apps", "install", "--developer", "--udid", *sys.argv[1:]]
main()
PY
}
resume_install() {
    local install_log=$1
    case "${install_log,,}" in
        *"[installing]"*"100%"*) install_with_usb_bridge ;;
        *) printf '%s\n' "$install_log"; report_error; exit 1 ;;
    esac
}
if ! result=$(install_app 2>&1); then
    case "${result,,}" in
        *unauthorized*|*"log in"*|*"logged in"*|*"logged out"*|*"not authenticated"*|*"no credentials"*)
            printf '%s\n' "$result"
            stage "Apple sign-in"
            xtool auth login --mode password
            stage "signing for this iPhone and installing over USB"
            if ! result=$(install_app 2>&1); then
                resume_install "$result"
            fi ;;
        *) resume_install "$result" ;;
    esac
fi
# Personal Team provisioning can prefix the source bundle ID. Launch the ID iOS registered.
bundle=$("$mobile" apps list --udid "$phone_id" | python3 -c '
import json, sys
suffix = "org.sonicinstructor.professor"
matches = [k for k, v in json.load(sys.stdin).items()
           if v.get("CFBundleExecutable") == "Professor" and
           (k == suffix or k.startswith("XTL-") and k.endswith("." + suffix))]
if len(matches) != 1:
    sys.exit("Could not identify a unique installed Professor app")
print(matches[0])')
if [[ -n "$laptop_url" ]]; then
    stage "installed; provisioning the laptop link"
    printf '%s' "$laptop_url" | "$HOME/calib/venv/bin/python" -c '
import asyncio
import sys

from pymobiledevice3.lockdown import create_using_usbmux
from pymobiledevice3.services.house_arrest import HouseArrestService

async def provision(phone_id, bundle, link):
    async with await create_using_usbmux(serial=phone_id, autopair=False) as device:
        async with await HouseArrestService.create(device, bundle) as container:
            await container.makedirs("/Documents")
            await container.set_file_contents("/Documents/.usb-pairing.txt", link)
            await container.rename("/Documents/.usb-pairing.txt", "/Documents/usb-pairing.txt")

asyncio.run(provision(*sys.argv[1:], sys.stdin.buffer.read()))
' "$phone_id" "$bundle" >/dev/null 2>&1
fi
stage "installed; launching"
if PYMOBILEDEVICE3_USERSPACE=1 "$mobile" mounter auto-mount --udid "$phone_id" &&
   PYMOBILEDEVICE3_USERSPACE=1 timeout --kill-after=3s 20s "$mobile" developer core-device launch-application "$bundle" installed-via-usb >/dev/null 2>&1; then
    stage "installed and launched"
    echo "Professor is installed and launched."
else
    stage "installed; open Professor on the iPhone"
    echo "Professor is installed. Open it on the iPhone."
fi
