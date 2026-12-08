# The Arduino UNO Q board

The UNO Q has two halves: a Linux computer (Qualcomm QRB2210, 4 cores) and an STM32 microcontroller that drives the 12×8 LED matrix. In this project the Linux half runs the **fine-tuned language model** and the **MQTT link**; the microcontroller shows text on the **LED matrix**. Everything else (face, voice, speech recognition, motion, physics) runs on the laptop.

```mermaid
flowchart LR
  subgraph Laptop
    page[Demo page<br/>face + mic] --> svc[live_demo<br/>voice, motion, G1 sim]
  end
  subgraph UNO Q Linux
    tutor[llama-server<br/>chris-v1 LFM2.5 1.2B Q4_0<br/>port 18487]
    io[board_io<br/>MQTT + LED relay]
  end
  subgraph UNO Q MCU
    led[sketch.ino<br/>LED matrix text]
  end
  svc -- SSH tunnel: prompt in, tokens + tool calls out --> tutor
  svc -- SSH tunnel: display / mqtt_ack --> io
  io -- Router Bridge RPC --> led
  io <-- MQTT ME193/q/codrin/cmd --> broker[(public MQTT broker)]
```

## What runs on the board

| Service (systemd user unit) | Command | What it does |
|---|---|---|
| `sonic-instructor-tutor` | `llama-server -m models/…gguf --port 18487 -t 4 -c 2048` | Serves the language model. The fine-tuned `chris-v1-Q4_0.gguf` is selected by a drop-in `sonic-instructor-tutor.service.d/model.conf`; deleting it, `daemon-reload` and restart rolls back to the stock model ([docs/REDESIGN_GOAL.md](../docs/REDESIGN_GOAL.md)). |
| `sonic-instructor-mqtt` | `python -m head_display.board_io` | Relays MQTT commands from the class topic to the laptop tutor and drives the LED matrix for `display(...)` calls. |
| `instructor` (older flow) | `python -m head_display.service --port 8088` | The previous all-on-board instructor (voice + face served from the board). Kept for the G1 presentation; not used by the live demo. |

Unit files: [head_display/sonic-instructor-tutor.service](../head_display/sonic-instructor-tutor.service), [sonic-instructor-mqtt.service](../head_display/sonic-instructor-mqtt.service), [instructor.service](../head_display/instructor.service). Install script: [head_display/setup.sh](../head_display/setup.sh).

## Files here

| Path | What |
|---|---|
| [`sketch/sketch.ino`](sketch/sketch.ino) | Microcontroller sketch: receives text over the Arduino Router Bridge and scrolls it on the LED matrix (≤ 48 characters). Bundled by [`head_display/package.py`](../head_display/package.py) as the App Lab app's sketch. |
| [`sketch/sketch.yaml`](sketch/sketch.yaml) | App Lab build profile (Zephyr platform, ArduinoGraphics 1.1.4). |
| [`snapshots/2026-12-06/board-config.tgz`](snapshots/2026-12-06/) | Backup of the board's service units and relay files before the redesign, for recovery. |

The App Lab Python entry point is [`head_display/bridge_main.py`](../head_display/bridge_main.py) with [`head_display/app.yaml`](../head_display/app.yaml). The first-generation App Lab app (`pack_uno.py`, `uno_q/main.py`) is in [archive/](../archive/README.md).

## How the laptop reaches the board

`python -m professor_action.live_demo` opens an SSH connection to the board (through the Arduino App Lab `deploy` helper in `~/Documents/ArduinoApps/tools`), forwards laptop port 18487 to the tutor, and waits for `/health` ("Uno Q tutor ready"). A second tunnel reaches the MQTT/LED relay. Nothing is copied to the board when the live demo starts; the board keeps its installed copy. See [`professor_action/wave_demo.py`](../professor_action/wave_demo.py) (`maintain_tutor`, `start_laptop_instructor`).

## Building the board bundle

```powershell
python -m head_display.package        # writes the instructor bundle (head_display/, shared modules, sketch, units)
```

The bundle keeps the repository's relative paths (`head_display/…`, `mqtt_service.py`, `clay_portrait/bind_acoustics.py`, …) because the board imports them by those names. That is why those modules stay at the repository root.
