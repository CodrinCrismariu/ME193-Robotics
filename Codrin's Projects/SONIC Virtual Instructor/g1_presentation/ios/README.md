# Professor on iPhone

The native app captures a question with Apple Speech on the iPhone, shows its live transcript and sends the final text through the laptop's HTTPS API to the tutor on the physical Uno Q. Tap **Talk**, ask a question, then pause or tap **Finish question**. The app waits for that turn to finish before enabling the next question. **Type** uses the same tutor and playback path.

The native app renders the bundled professor face on the iPhone and animates its mouth from the reply's timing. The Uno Q runs the LFM2.5-1.2B tutor. The laptop synthesizes the selected Pocket voice and runs the SONIC controller in MuJoCo. The phone plays the voice and reports its playback clock. The live laptop speech-motion model is the project's compact model. The separate Echo-G comparison uses a previously generated reference.

## Run the rehearsal

1. On the project laptop, open **Start Classroom Rehearsal.cmd**. The read-only simulator is at [the local observer](http://127.0.0.1:8774/).
2. Put the iPhone on Wi-Fi with access to the project laptop. The USB installer gives Professor the private laptop pairing link. Professor saves it in the iPhone Keychain and reconnects automatically when opened.
3. Allow Local Network access if iOS asks. Tap **Talk** when the tutor is ready. The first native speech session may need to install Apple’s English language assets. A typed question works independently of that download.
4. For the review, ask **“In two sentences, explain why a robot uses feedback control.”** In a separate turn ask **“Wave with your left hand.”** Watch the motion source switch in the laptop observer. Only the laptop simulator executes the selected movements.

The native app validates HTTPS with the bundled laptop certificates. If the saved address stops responding, it looks up that same laptop's local network hostname and reconnects with the saved pairing. Keep the private pairing link, IPA with the likeness, and signed build materials off public repositories.

## Build on this laptop

The Uno Q starts the tutor and MQTT services at power-on. Arduino App Lab starts the instructor's matrix bridge. The iPhone renders its bundled model, and the laptop provides the private API, voice and motion. If the certificates are renewed, install the app again so it can authenticate the new certificate.

Start the classroom rehearsal first so it can generate the current laptop pairing link and public certificate. Connect and unlock the iPhone, then open **Install on iPhone.cmd** on the laptop. It uses the existing Weee Sports VR Swift toolchain in WSL, builds the app, and passes the connected iPhone's identifier to xtool for signing and installation. If the Apple session has expired, the installer opens a private sign-in prompt. The installer copies the laptop pairing link into Professor's private storage over USB. When the installer asks you to open Professor, unlock the iPhone and tap the app to complete pairing.

For a build without device installation, run `bash build-wsl.sh ../runs/professor-action/presentation-rehearsal/phone` from this directory in WSL. The app targets iOS 26 and later.

## What the native benchmark measures

Launch the installed app with the positional argument `verify-talk-audio` to test the Talk button’s audio pipeline without opening the microphone. Once the tutor is ready and Talk is enabled, a muted 48 kHz mixer feeds the bundled question through the same audio tap, converter, silence detector and streaming recognizer twice. The app saves both transcripts, elapsed times, and word-match results in its private `Documents/talk-audio-check.json`. The fixture does not submit a tutor request.

Launch the development app with `--benchmark-asr` to transcribe the included 4.989-second digital feedback-control question twice. It writes setup time, time to first result, full-file decode time, and both transcripts to the app’s private `Documents/native-asr.json`. It leaves the microphone closed. File decoding measures the Apple speech model on the phone. Live conversation latency also includes end-of-speech detection, the Uno reply, voice synthesis, and phone playback.
