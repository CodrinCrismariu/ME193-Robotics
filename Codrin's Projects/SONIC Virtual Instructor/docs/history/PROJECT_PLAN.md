# Semester project and personalization plan

The project demo is a virtual office hour. The student can ask a robotics question by MQTT. The UNO Q generates an answer, then a simulated Unitree G1 speaks and uses its hands and torso to explain. It can also demonstrate a requested movement or report a measured value. The working system and its training data are described in the [README](README.md).

## An instructor overlay from a few photographs

The working project has two full-body 3D characters. The realistic head fits one shared identity to photographs using a statistical head model and per-image camera and expression estimates. For the animated character, the local TripoSR network predicts a volumetric field from a frontal clay illustration. A mesh extracted from the field carries the nose, ears, face and swept hair. The model predicts a first set of colors. A second material combines nine illustrated views on that same geometry. The G1 supplies torso, feet, arms and hand movement to both characters. Each is available as a portable Blender GLB. [Inspect the clay model](runs/phrasing-review/options/animated/inspect.html) · [Reconstruct the surface](tripo_clay/README.md) · [Photo fitting](likeness/README.md)

A short capture session would improve the facial profile, ears, hairline and neck. Place the subject under diffuse light, photograph overlapping angles at one lens setting, and collect a relaxed neutral expression separately from speech and smiling. Reserve an angle that the reconstruction never sees. Compare the texture and silhouette around the eye, nose, jaw and ear on that real photograph. Generated angles can guide missing hair appearance, but they supply no measurement of the professor. [Human scanning capture tips](https://agisoft.freshdesk.com/support/solutions/articles/31000149341-full-body-head-scanning-capture-tips)

## Language and gesture training

- **From scratch.** Two causal transformers and a BPE tokenizer were trained on public conversations. Supervised tuning teaches robotics answers and motion descriptions. An additional compact checkpoint learns to give concrete office-hour explanations. Both checkpoints, curated examples, held-out prompts and training scripts are available in the project. Keep this generic baseline for every later comparison. [Language data](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
- **Professor-specific style.** With the professor’s permission, start with their own course explanations, approved public lecture transcripts and a set of answers they intentionally record or write for the demo. Remove messages written by students and identifying details. Pair each answer with the question it actually addresses. Split by lecture or conversation, preserving one entire topic/session for a final test. Fine-tune the generic checkpoint on this small set mixed with the original curriculum. Compare topic accuracy and blind style ratings against the generic checkpoint. The working voice uses a 5.55-second consented interview excerpt as a synthesis reference. Professor-specific language style still needs a separate set of authored teaching material.
- **Optional distillation.** Ask a larger teacher to write alternative answers to course questions and propose an explicit motion caption only where the prompt requires one. Check correctness, then train the small LM on the accepted prompt/reply/caption triples. Reserve human-authored examples for evaluation. The present language model uses supervised tuning of scratch weights.
- **Continuous body language.** Keep the reply text, audio, word times and human motion synchronized. Train the gesture diffusion network on those streams and hold out whole speakers. The deployed system combines ECHO-G full-body G1 references with a human-trained upper-body phrase generator and a model of bilateral motion learned from paired arm trajectories. NVIDIA SONIC tracks the result at 50 Hz. The original scratch waist-and-arms diffusion is a comparison baseline. Add further released recordings, then compare speech-only, word-only and joint conditioning. For instructor-specific mannerisms, use consented video/audio or mocap of the professor explaining several concepts. Evaluate on a different lesson from the same person. [BEAT2 recordings](https://huggingface.co/datasets/haiyangliu0/BEAT2)
- **Explicit skills.** Add new instruction demonstrations from the public Kimodo G1 generator or compatible recordings, inspect kinematics, encode them with SONIC, then test the learned command model in simulation. Keep the speech branch active on unoccupied joints. [Kimodo](https://github.com/nv-tlabs/kimodo) · [SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl)

## Demonstration and next measurements

1. Ask two ordinary questions with the same random seed. Film the generated answer with its own body language. Then ask for a bow while speaking. Play each motion with its matching audio and a different answer’s audio in shuffled order. Ask viewers which pairing fits the words and timing, recording their decisions before revealing the pairing.
2. Compare the two scratch LMs on language accuracy, memory, time to first token and tokens per second on the actual UNO Q. Time MQTT receipt, spoken answer, first simulated movement and final acknowledgement separately. Try a rare paraphrase and an unsupported concept to document a failure.
3. Connect an external IMU, calibrate its gyro bias and identify its mounting axes. Publish the physical sensor’s yaw with a source and timestamp. Keep the simulator yaw as a separate measurement. Test the matrix command on the MCU and confirm the acknowledgement follows visible output.
4. Add a signed or private command channel before enabling physical actuation on a real humanoid. Measure tracking and balance against the simulated result in an appropriate supervised robot setup. The current demo operates the G1 in simulation.

## Stop-action films for the writeup

| Film | Shots to capture |
| --- | --- |
| System, 1 minute, no narration | 0–10 s move a paper MQTT message to the UNO Q. 10–20 s reveal generated reply tokens. 20–30 s position the words over a speech waveform. 30–42 s replace noisy action cards with cleaner trajectories. 42–53 s show the robot, avatar and measured yaw. 53–60 s deliver the acknowledgement and show the status topic. |
| Transformer, about 2 min 45 s, student narration | 0–25 s cut “Explain yaw” into tokens and lay out embeddings. 25–50 s place position cards. 50–90 s color-code queries, keys and values and move attention weights between past tokens. 90–115 s act out a weighted sum, residual addition and feed-forward block. 115–145 s demonstrate the causal mask and the next-token probability distribution. 145–165 s append the chosen token and repeat, ending with the generated reply going into the gesture model. |

Record the second film’s voice-over in the student’s own voice. The clips included in this repository demonstrate the running system. They provide footage for the writeup and the viewer comparison.

## Reflection questions

- When the same answer and random seed are replayed, which measured trajectories repeat? Which changes when only the word meanings change?
- Where does the explicit bow appear in the measured torso angle, and how much room remains for a speaking gesture?
- How much accuracy did the larger LM buy on unseen prompts per additional megabyte of memory? Does that tradeoff change when latency is measured on the board?
- Which judgments require people to watch the gesture and hear the answer? Which can be answered from telemetry alone?
- How much of the perceived likeness comes from the face, voice, wording, timing or body language? How could one component be changed at a time?

The local project is under Codrin’s Projects. The parent repository’s existing ignore rules exclude that directory. The project archive contains the source, checkpoints and demonstration for handoff. The course fork is [Codrin’s ME193-Robotics repository](https://github.com/CodrinCrismariu/ME193-Robotics).

