#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || (${2:-} != "" && ${2:-} != "--sign") ]]; then
    echo "Usage: bash build-wsl.sh OUTPUT_DIRECTORY [--sign]" >&2
    exit 2
fi

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mkdir -p -- "$1"
output_dir=$(cd -- "$1" && pwd)

swiftly_env="$HOME/.local/share/swiftly/env.sh"
if [[ -r "$swiftly_env" ]]; then
    source "$swiftly_env"
fi
export APPIMAGE_EXTRACT_AND_RUN=1

work_dir=$(mktemp -d -p "$HOME" sonic-professor-ios.XXXXXXXX)
trap 'rm -rf -- "$work_dir"' EXIT
cp -- "$source_dir/Package.swift" "$source_dir/xtool.yml" "$work_dir/"
cp -R -- "$source_dir/Professor" "$work_dir/Professor"
rm -f -- "$work_dir/Professor/Resources/display-root.cer"
laptop_ca="$output_dir/laptop-tls/display-root.cer"
if [[ -f "$laptop_ca" ]]; then
    cp -- "$laptop_ca" "$work_dir/Professor/Resources/laptop-root.cer"
    openssl x509 -in "$output_dir/laptop-tls/display.pem" -outform DER \
        -out "$work_dir/Professor/Resources/laptop-leaf.cer"
fi

cd "$work_dir"
# xtool copies the staged plist without resolving Xcode's build variables.
python3 - "$source_dir/Professor.xcodeproj/project.pbxproj" <<'PLIST'
from pathlib import Path
import plistlib
import re
import sys

settings = Path(sys.argv[1]).read_text()
staged = Path("Professor/Info.plist")
info = plistlib.loads(staged.read_bytes())
bundle = re.search(r"(?m)^bundleID:\s*(\S+)\s*$", Path("xtool.yml").read_text())[1]
values = {
    "DEVELOPMENT_LANGUAGE": "en",
    "EXECUTABLE_NAME": "Professor",
    "PRODUCT_BUNDLE_IDENTIFIER": bundle,
    "PRODUCT_NAME": "Professor",
    "PRODUCT_BUNDLE_PACKAGE_TYPE": "APPL",
}
for setting in ("MARKETING_VERSION", "CURRENT_PROJECT_VERSION"):
    values[setting] = re.search(rf"\b{setting}\s*=\s*([^;]+);", settings)[1].strip()
for key, value in info.items():
    if isinstance(value, str) and value.startswith("$(") and value.endswith(")"):
        info[key] = values[value[2:-1]]
info["UIDeviceFamily"] = [1]
staged.write_bytes(plistlib.dumps(info))
PLIST
options=(--configuration release --ipa)
if [[ ${2:-} == "--sign" ]]; then
    options+=(--sign)
    output_name=Professor.ipa
else
    output_name=Professor-unsigned.ipa
fi

xtool dev build "${options[@]}" </dev/null
ipa="xtool/Professor.ipa"
unzip -tq "$ipa"
cp -- "$ipa" "$output_dir/$output_name"
printf '%s\n' "$output_dir/$output_name"
