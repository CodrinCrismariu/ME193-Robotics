#!/bin/sh
# Run in the extracted ~/sonic-instructor directory on the ARM64 Uno Q.
set -eu
cd "$(dirname "$0")"
mkdir -p bin models logs turns
python3 -m venv --without-pip .venv
[ -s bin/pip.pyz ] || curl -fLsS --retry 2 https://bootstrap.pypa.io/pip/pip.pyz -o bin/pip.pyz
.venv/bin/python bin/pip.pyz --python .venv/bin/python install --only-binary=:all: 'paho-mqtt>=2,<3'
if [ ! -x bin/llama-b12847/llama-server ]; then
    curl -fLsS --retry 3 https://github.com/ggml-org/llama.cpp/releases/download/b12847/llama-b12847-bin-ubuntu-arm64.tar.gz -o bin/llama.tar.gz
    echo '600ac75f1ae11e96e139caa05a2b68897d7cf4789ffae9c85237c60b9c088d5e  bin/llama.tar.gz' | sha256sum -c -
    tar -xzf bin/llama.tar.gz -C bin
fi
model=LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf
if [ ! -s "models/$model" ]; then
    curl -fLsS --retry 3 "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF/resolve/8ed288026e23958ad9dfa92d53ed773a8eee7125/$model" -o "models/$model.partial"
    echo "bb741ebb106d543e9de114b843a3d3d73d51c74b5801e69da2abde821a0cb3e1  models/$model.partial" | sha256sum -c -
    mv "models/$model.partial" "models/$model"
fi
board_io="$HOME/.local/share/sonic-board-io"
mkdir -p "$board_io/head_display" "$HOME/.config/systemd/user"
install -m 600 mqtt_service.py "$board_io/"
for module in board_io.py tutor.py tutor_tools.py lessons.json; do
    install -m 600 "head_display/$module" "$board_io/head_display/"
done
touch "$board_io/head_display/__init__.py"
for unit in sonic-instructor.service sonic-professor-face.service; do
    if systemctl --user cat "$unit" >/dev/null 2>&1; then
        systemctl --user disable --now "$unit"
    fi
done
for unit in sonic-instructor-tutor.service sonic-instructor-mqtt.service; do
    install -m 600 "$unit" "$HOME/.config/systemd/user/$unit"
done
systemctl --user daemon-reload
systemctl --user enable --now sonic-instructor-tutor.service sonic-instructor-mqtt.service
arduino-app-cli properties set default "$HOME/ArduinoApps/sonic-instructor"
