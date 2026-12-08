# Laptop SONIC controller

The iPhone renders its bundled face and plays the professor's voice locally. It sends questions to the laptop coordinator through a paired HTTPS API. The laptop calls the LFM tutor on the Uno Q over an SSH tunnel. The board also owns the LED matrix and the MQTT connection. Pocket TTS, the motion presets, the speaking-motion model and SONIC run on the laptop.

Only the laptop-to-G1 link uses Unitree DDS. The laptop reads HG `rt/lowstate`, runs the 50 Hz SONIC policy using the measured joint positions, velocities, base quaternion and gyro, and writes HG `rt/lowcmd` on domain 0. A separate process republishes the latest target on a nominal 2 ms schedule. In simulation a second process runs MuJoCo and implements the G1 side of those topics. It applies the transmitted motor mode, commanded position and velocity, stiffness, damping and feedforward torque to the 29 simulated motors. The instructor receives the same observations from either destination. A separate loopback feed supplies the simulator camera with MuJoCo’s complete world pose, support state and sole contact forces. The physical G1 observer uses a nominal base position because HG motor feedback lacks world translation.

## Run

Double-click **Start Classroom Rehearsal.cmd** to start the loopback simulator upright and engage SONIC. If a timing watchdog trips or SONIC rejects an out-of-bounds target, the failed writer stays latched. The rehearsal closes the virtual motor endpoints and starts a new supported G1 with fresh feedback. The observer records the fault and interrupted movements end. The tutor and phone keep their sessions. Closely spaced faults introduce an increasing wait on the virtual startup support. An explicit disarm stays in effect until the launcher is reopened. For an unassisted fault test, use the separate Start and Arm commands below. Ethernet sessions always require operator recovery.

From the project directory in Windows PowerShell, select `sim` for loopback or the exact Windows wired adapter name (on this laptop, `Ethernet`). Stop the previous session before switching. Keep the physical G1 supported during mode handoff, arming and shutdown. An unsupported G1 falls when position control is removed.

```powershell
$link = 'sim'
.\G1.ps1 -Interface $link -Action Describe
.\G1.ps1 -Interface $link
.\G1.ps1 -Interface $link -Action Arm
.\G1.ps1 -Action Status
```

Start opens the selected link and pairs the phone relay. Arm waits for valid measured feedback, exactly one state source, a command consumer, a successful read-only Unitree CheckMode reply indicating no existing motion owner, and the supported 29-DoF PR configuration (revision 1.0, mode 5). The writer acquires control only after these checks and starts by holding the measured pose. The 0.8 s transition blends into SONIC. Prepare the physical robot's low-level operating mode using the normal Unitree operator workflow. The program never requests the release of an active vendor motion service. The simulator models initial physical support through the engagement transition. [Unitree model variants](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/README.md)

The live observer shows the interface, current motion owner, heading and command status. The phone keeps its paired address when the G1 interface changes. [Open the laptop observer](http://127.0.0.1:8774/)

### Physical Ethernet standby

For a measurement-only session, run `.\G1.ps1 -Interface Ethernet -Action Observe`. This starts the production policy loop and the browser observer with a DDS state reader. No motor publisher or mode-switcher client is created. To change to a motor-capable session later, stop this observer first. Each session must qualify independently.

On the classroom laptop, the wired port is named `Ethernet`. During the physical check the G1 advertised DDS from `192.168.123.161`. The laptop used `192.168.123.222/24` on Ethernet with no gateway. Wi-Fi continued to carry the phone connection. Recheck the wired IPv4 address after restarting Windows.

From the project directory, the following opens the hardware session in standby and reads its status twice. It can also be used when the session is already running.

```powershell
.\G1.ps1 -Interface Ethernet -Action Start
1..2 | ForEach-Object {
    $g1 = Invoke-RestMethod http://127.0.0.1:8774/rehearsal/status
    $g1.output | Select-Object interface_ip, state, feedback_ready, states_accepted,
        mode_machine, feedback_age_ms, invalid_crc, position_commands, damping_commands
    if ($_ -eq 1) { Start-Sleep -Seconds 2 }
}
```

Before any motor test, look for fresh feedback, an increasing `states_accepted` count and the supported `mode_machine` value of 5. A newly started standby session should show `idle` and zero position and damping packets. If the laptop can ping the G1 but the accepted count stays at zero, check for a **publisher** of the Unitree HG `rt/lowstate` on DDS domain 0. Several robot services subscribe to that topic even when the laptop sees no publisher. Leave the session idle while diagnosing it.

The physical controller also qualifies the 50 Hz SONIC policy on live joint and IMU measurements before motor output. The observer shows progress through 501 consecutive frames spanning 500 intervals (10 seconds). Each 20 ms slot needs an advancing feedback tick, an encoder and decoder result within policy bounds, and completion by the next deadline. Standby targets are discarded. A missed deadline or expired feedback clears progress. The DDS writer checks that qualification is still current at its first position write. Passing the check leaves the robot idle until the operator explicitly arms it.

```powershell
.\G1.ps1 -Action Disarm
.\G1.ps1 -Action Stop
```

On operator disarm, subsequent position output is inhibited until the session restarts. Under fresh ownership the writer sends a damping packet on orderly shutdown or stale feedback/target. Unplugging a cable can prevent that packet from arriving. The operator controls are local to the laptop. Phone tool calls cannot arm the controller. The standard presentation profile offers the left wave, bow and compact speech-driven body language on both interfaces. An existing local Echo-G worker can be selected with the same `-EchoWorker` option in either session.

## Checks on this laptop

The simulator allows up to one SONIC control period of physics backlog. Under heavier host load it records discarded wall time in `dds-mujoco.json`. Use `discarded_wall_seconds` and `simulated_seconds_per_wall_second` when judging real-time performance. The classroom observer shows the most recent virtual fault, even after an automatic reset.

With the rehearsal engaged, run `.\.venv\Scripts\python.exe -m professor_action.g1_rehearsal_check` for a five-minute test. It sends a left-wave request to the Uno tutor and requests live camera frames throughout. It records base tilt, measured wrist height, packet counts and any motor fault in [the rehearsal check](../runs/professor-action/presentation-rehearsal/stale-feedback-recovery-soak.json). The check requires an idle tutor and a loopback G1.

With the physical Uno Q and a two-process loopback G1, the tutor fulfilled “Wave with your left hand.” The measured left wrist cleared its shoulder by about 25 cm. A separate professor-voice clip drove the speaking-motion model, which returned to listening at the end of playback. During the repeat run the simulator received 9,586 position packets and one damping packet. While driven, the base tilt stayed below 7° and pelvis height stayed above 0.73 m. After position control ended, the unsupported simulated G1 fell. The controller averaged 471 command writes/s against its 500/s target. The separate receiver averaged 468/s, with a longest observed inter-arrival of 24.1 ms. These are Windows loopback results. Physical Ethernet jitter, firmware compatibility, support release and the G1's independent stop still require supervised hardware measurements. [Classroom test](../runs/professor-action/presentation-rehearsal/dds-classroom.json) · [Simulator measurements](../runs/professor-action/presentation-rehearsal/dds-classroom-physics.json)

To repeat the feedback-loss test, stop the classroom session and run `.\.venv\Scripts\python.exe -m professor_action.g1_link_check`. This test binds exclusively to loopback. With feedback withheld for 280 ms, the production writer latched after about 52 ms, sent one damping packet, and stayed inhibited when valid measurements resumed. [Outage test](../runs/professor-action/presentation-rehearsal/dds-outage.json)
