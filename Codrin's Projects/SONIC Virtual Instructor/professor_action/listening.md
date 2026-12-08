# Keeping the G1 still while the professor listens

The revised simulator plays both original digital questions and both professor answers on their original clock. One MuJoCo G1 runs continuously for 1,816 control steps. During questions, answer preparation and silent portions of the reply, the co-speech generator stops sampling gestures. A separate trained head decelerates the physical robot. The Uno Q and physical G1 were disconnected for this experiment. [12-second matched comparison](../runs/professor-action/listening-fix/review/quiet-comparison.mp4) · [Uncut 36-second conversation](../runs/professor-action/listening-fix/review/quiet-two-turn.mp4) · [Video verification](../runs/professor-action/listening-fix/review/verification.json)

## What changed

The previous action model sampled body motion even when given a silent frame. A triggered reach could also keep running after the audio stopped. The player now reports the owner's Web Audio schedule, including pause, resume and cancellation. The publisher checks the professor's actual PCM every 20 ms. The action model records quiet blocks in its history using its own stationary token pair. At a speech restart it continues from the last reference sent. Independent motion-only commands still work.

A real Chrome test also found that the browser could report a running device before its output clock advanced. The reservation was 0.62 s ahead at the first voiced probe. The player now waits for output-clock progress, checks every 40 ms and refreshes the heard audio offset during playback. A lost update expires after 360 ms. Both publishers use the confirmed offset to look up the exact motion frame, including when a browser resumes after the original reservation expired. The real browser passed eight probes spanning startup, speech, suspension, resumption, an internal gap and the ending. Separate network tests verified the source frame and its checksum on both publisher paths. [Browser clock receipt](../runs/professor-action/listening-fix/review/playback-clock.json) · [Publisher regression](../head_display/test_playback_clock_publisher.py)

The selected stopping head reads 29 joint positions, 29 joint velocities, gravity, angular velocity and recent SONIC references. It emits four 64-value frames per inference. It targets a standing reference encoded by SONIC, with two ticks of pause confirmation and up to twelve ticks to ease back into voiced motion. Feedback and balance control continue throughout silence. A lost feedback connection uses bounded steps toward standing.

The 23,377-parameter head trained on 4,181 closed-loop packets with 1,124 development packets. The supervision used real speech boundaries from BEAT2 and imposed pauses or endings after Kimodo movements. The development split selected update 200 of 1,400. A fixed, slow change in the SONIC reference matched the learned head closely on the development target. The comparison video measures the whole playback-and-motion fix. It cannot attribute the improvement to the network alone. [Training record](../runs/professor-action/listening-fix/selected-training.json)

## Matched results

The measure below is the 95th-percentile speed of the faster palm surface in the world frame, in m/s. A separate scorer reads the saved WAV files at −45 dBFS, bridging internal gaps shorter than 80 ms. Settled samples begin 480 ms after each quiet interval starts. This separates sustained waving from the physical stopping movement. [Earlier audit](../runs/professor-action/offline-continuation/silence-audit-baseline.json) · [Revised audit](../runs/professor-action/listening-fix/final/audit.json)

| Part of the same conversation | Earlier | Revised |
|---|---:|---:|
| Listening to the questions, settled | 1.473 | 0.030 |
| Waiting for the answer, settled | 1.015 | 0.005 |
| After the replies, settled | 1.158 | 0.084 |
| All settled silence, 13.20 s | 1.333 | 0.044 |
| First 480 ms of silence, 5.36 s combined | 0.663 | 2.418 |
| Ordinary audible speech, 14.58 s | 0.687 | 0.927 |

The G1 kept gesturing during speech. Sustained quiet improved, while the transition itself sometimes became sharper. The largest joint change during the first 480 ms of silence grew from 3.49° to 8.85° in one 20 ms tick. The short settled gaps between phrases also worsened, from 0.011 to 0.128 m/s over 0.42 s of samples. Neither deliberate contact in this particular replay met its original hold criterion. The videos demonstrate the listening change. [Scored turns and model hashes](../runs/professor-action/listening-fix/final/timeline.json)

## Independent checks and model selection

Two BEAT2 speakers and five Kimodo action families were held out, including bows, handshakes and high fives. A longer comparison branched each candidate from the same measured position, velocity and controller state. Of 156 starts, 154 were stable before the branch. The selected stop head had zero falls. A model trained to brake into the measured pose and a variant that subsequently eased toward standing each fell on 15, all in Kimodo. These alternatives reduced initial arm jerk but could catch a stepping robot off balance. [Paired physics results](../runs/professor-action/listening-fix/checkpoint-selection.json)

An independently frozen stress test used a 31.73-second answer, the same answer with 0.64- and 3.20-second inserted gaps, and an abrupt switch from a moving state. The earlier system passed 0 of 3 cases. The revised controller passed the abrupt switch. The two long-answer cases still peaked at about 17.8° in one quiet control tick, above the 8° limit. They also missed individual palm-settling limits. [Protocol](../runs/professor-action/offline-continuation/silence-stress-protocol.json) · [Stress scores](../runs/professor-action/offline-continuation/silence-stress-calibrated-v1.json)

A joint-space brake reduced one held-out shoulder release from 3.65° to 1.98° and left the knee case at 8.76°. Starting the brake 320 ms before a known reply ending shifted an unwanted palm peak into the final spoken words. Holding measured arm positions above canonical legs caused a fall in a development handshake. The next training target is the final **spoken gesture and its release as one movement**. Condition that segment on remaining emphasized words, measured joint velocity and foot support. Score palm travel during the last spoken half-second alongside peak joint change after silence, using new speakers and contact actions. [Joint-space trial](../runs/professor-action/listening-fix/joint-brake-audit.json) · [Early-braking trial](../runs/professor-action/listening-fix/terminal-lead-audit.json) · [Held-arm trial](../runs/professor-action/listening-fix/arm-anchor-audit.json)

Reducing the amplitude of all conversational motion also missed the development criteria. A gain of 0.9 retained at least 85% of wrist travel but improved the median release-jerk measure by only 2%. A gain of 0.8 reduced that measure by 23% while leaving only 43% of wrist travel in one clip. The selected model retains the generated speaking references at full scale. [Speaking-motion calibration](../runs/professor-action/listening-fix/speech-gain-audit.json)

## Reproduction and board update

From the private Tufts motion checkout, the following commands reproduce target collection, the one-GPU fit and the original held-out evaluation. Run the CPU physics stages inside a batch allocation.

```sh
old=checkpoints/professor-action/state-native
out=checkpoints/listening-stop-v1
kinematics-env/bin/python -m professor_action.quiet_rollouts --stage static --old "$old" --out "$out"
kinematics-env/bin/python -m professor_action.quiet_rollouts --stage collect --old "$old" --source ../../data/professor-action --out "$out"
sbatch --wait professor_action/quiet_training.sbatch
kinematics-env/bin/python -m professor_action.quiet_rollouts --stage evaluate --old "$old" --out "$out"
```

On Windows, use the replay command in [the project training notes](offline_training.md). Point `--out` at a new directory and run `python -m professor_action.silence_audit --timeline OUT/timeline.json --trace OUT/trace.npz --out OUT/audit.json` with the project Python. The result records the exact weights and input audio hashes. The selected head is 99,123 bytes, and the four selected runtime files together occupy 101,208 bytes.

A repeat Windows run reproduced all 1,816 body poses after the initial pose, all 1,816 SONIC references, their timestamps and the speaking flags bit for bit. The timeline also reports wall time spent in the encoder, which varies by run.

To repeat the separate digital-audio check in headless Chrome, run `python -m professor_action.browser_clock_check --out OUT/playback-clock.json`. To exercise the two 50 Hz network publishers, run `python -m unittest head_display.test_playback_clock_publisher`.

The [Uno Q listening update](../runs/professor-action/listening-fix/review/instructor-listening.tar.gz) is a verified overlay for the existing professor installation using `tokens-native`. It contains the updated face player, Python playback and motion code, and the selected listening weights. It can be rebuilt with `python -m head_display.package --listening-update instructor-listening.tar.gz`. On the board, extracting the archive in `~/sonic-instructor` and restarting the user service `sonic-instructor` activates it. No board timing or physical-robot trial was possible in this run.
