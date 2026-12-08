import AVFoundation
import Combine
import Foundation
import Speech

private struct InputProblem: LocalizedError {
    let message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

// The audio engine calls this tap serially. Buffers yielded to Speech are newly
// allocated because the hardware owns and reuses the input tap's memory.
private final class InputTap: @unchecked Sendable {
    let converter: AVAudioConverter
    let format: AVAudioFormat
    let continuation: AsyncStream<AnalyzerInput>.Continuation
    let end: @Sendable () -> Void
    let failure: @Sendable (String) -> Void
    private var voicedSeconds = 0.0
    private var quietSeconds = 0.0
    private var totalSeconds = 0.0
    private var lastVoicedAt: ContinuousClock.Instant?
    private var ended = false

    init(from: AVAudioFormat, to: AVAudioFormat, stream: AsyncStream<AnalyzerInput>.Continuation,
         end: @escaping @Sendable () -> Void, failure: @escaping @Sendable (String) -> Void) throws {
        guard let converter = AVAudioConverter(from: from, to: to) else {
            throw InputProblem("This microphone format could not be converted.")
        }
        self.converter = converter
        self.format = to
        self.continuation = stream
        self.end = end
        self.failure = failure
    }

    nonisolated func install(on node: AVAudioNode, format: AVAudioFormat) {
        // AVAudioEngine delivers the first buffer on RealtimeMessenger's queue.
        // Only the end/failure handlers cross back to the UI actor.
        node.installTap(onBus: 0, bufferSize: 1024, format: format) { @Sendable [self] buffer, _ in
            append(buffer)
        }
    }

    func append(_ input: AVAudioPCMBuffer) {
        guard !ended, input.frameLength > 0 else { return }
        let seconds = Double(input.frameLength) / input.format.sampleRate
        let n = AVAudioFrameCount(ceil(seconds * format.sampleRate)) + 32
        guard let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: n) else { return }
        var supplied = false
        var conversionError: NSError?
        let status = converter.convert(to: output, error: &conversionError) { _, flag in
            if supplied { flag.pointee = .noDataNow; return nil }
            supplied = true
            flag.pointee = .haveData
            return input
        }
        if status == .error {
            ended = true
            failure(conversionError?.localizedDescription ?? "Audio conversion failed.")
            return
        }
        if output.frameLength > 0 {
            if case .dropped = continuation.yield(AnalyzerInput(buffer: output)) {
                ended = true
                failure("Speech capture fell behind. Try again.")
                return
            }
        }
        totalSeconds += seconds
        if let samples = input.floatChannelData?[0] {
            var sum: Float = 0
            for i in 0..<Int(input.frameLength) { sum += samples[i] * samples[i] }
            if sum / Float(input.frameLength) > 0.000025 {
                voicedSeconds += seconds
                quietSeconds = 0
                lastVoicedAt = .now
            } else {
                quietSeconds += seconds
            }
        }
        // The engine can deliver buffered callbacks in a burst after a route starts.
        // Confirm the pause on both clocks before closing a live question.
        let sustainedPause = quietSeconds >= 1.05 && lastVoicedAt.map {
            $0.duration(to: .now) >= .milliseconds(1050)
        } == true
        if (voicedSeconds >= 0.12 && sustainedPause) || totalSeconds >= 30 {
            ended = true
            end()
        }
    }
}

@MainActor
final class SpeechInput: ObservableObject {
    enum Phase { case idle, preparing, listening, finishing }
    @Published private(set) var phase = Phase.idle
    @Published private(set) var transcript = ""
    @Published private(set) var message = ""

    private var engine: AVAudioEngine?
    private var tappedNode: AVAudioNode?
    private var analyzer: SpeechAnalyzer?
    private var input: AsyncStream<AnalyzerInput>.Continuation?
    private var results: Task<Void, Error>?
    private var version = UUID()
    private var onUtterance: ((String) -> Void)?

    // The USB rehearsal uses the same Apple model on a known digital question.
    // This path never opens the microphone or issues a movement or speech call.
    func benchmarkFile(_ url: URL) async throws -> [String: Any] {
        guard phase == .idle else { throw InputProblem("Another speech session is active.") }
        phase = .preparing
        message = "Checking on-device transcription…"
        defer { phase = .idle }
        let started = ProcessInfo.processInfo.systemUptime
        guard SpeechTranscriber.isAvailable,
              let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: "en-US"))
        else { throw InputProblem("This phone has no English on-device speech transcriber.") }
        let transcriber = SpeechTranscriber(locale: locale, transcriptionOptions: [],
                                             reportingOptions: [.volatileResults], attributeOptions: [])
        if let install = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            try await install.downloadAndInstall()
        }
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let file = try AVAudioFile(forReading: url)
        let ready = ProcessInfo.processInfo.systemUptime
        try await analyzer.start(inputAudioFile: file, finishAfterFile: true)
        var parts: [String] = []
        var first: Double?
        for try await result in transcriber.results {
            let part = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
            if !part.isEmpty && first == nil { first = ProcessInfo.processInfo.systemUptime-ready }
            if result.isFinal && !part.isEmpty { parts.append(part) }
        }
        let answer = parts.joined(separator: " ")
        guard !answer.isEmpty else { throw InputProblem("Apple Speech returned no final words.") }
        message = "Transcription check finished."
        return ["source": "bundled digital question", "transcript": answer,
                "audio_seconds": Double(file.length)/file.processingFormat.sampleRate,
                "assets_and_setup_seconds": ready-started, "first_result_seconds": first ?? 0,
                "file_decode_seconds": ProcessInfo.processInfo.systemUptime-ready]
    }

    func begin(replaying fixture: URL? = nil, onUtterance: @escaping (String) -> Void) async {
        guard phase == .idle else { return }
        let id = UUID()
        version = id
        self.onUtterance = onUtterance
        phase = .preparing
        transcript = ""
        message = "Preparing on-device speech…"
        do {
            if fixture == nil {
                guard await AVAudioApplication.requestRecordPermission() else {
                    throw InputProblem("Allow microphone access in Settings, or type your question.")
                }
            }
            guard id == version else { return }
            guard SpeechTranscriber.isAvailable,
                  let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: "en-US")) else {
                throw InputProblem("English on-device transcription is unavailable. You can type a question.")
            }
            let transcriber = SpeechTranscriber(locale: locale, transcriptionOptions: [],
                                                 reportingOptions: [.volatileResults], attributeOptions: [])
            if let install = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                guard id == version else { return }
                message = "Downloading Apple’s English speech model…"
                try await install.downloadAndInstall()
            }
            guard id == version else { return }
            let session = AVAudioSession.sharedInstance()
            if fixture == nil {
                try session.setCategory(.playAndRecord, mode: .default, options: [.defaultToSpeaker])
            } else {
                try session.setCategory(.playback)
            }
            try session.setActive(true)
            let engine = AVAudioEngine()
            let node: AVAudioNode
            var player: AVAudioPlayerNode?
            var replay: AVAudioPCMBuffer?
            if let fixture {
                // Drive the real audio callback and endpoint detector silently,
                // with a 48 kHz mixer providing the microphone's usual format.
                let file = try AVAudioFile(forReading: fixture)
                guard let samples = AVAudioPCMBuffer(pcmFormat: file.processingFormat,
                                                     frameCapacity: AVAudioFrameCount(file.length)) else {
                    throw InputProblem("Could not load the digital question.")
                }
                try file.read(into: samples)
                let source = AVAudioPlayerNode()
                let mixer = AVAudioMixerNode()
                guard let busFormat = AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1) else {
                    throw InputProblem("Could not create the digital test format.")
                }
                engine.attach(source)
                engine.attach(mixer)
                engine.connect(source, to: mixer, format: file.processingFormat)
                engine.connect(mixer, to: engine.mainMixerNode, format: busFormat)
                engine.mainMixerNode.outputVolume = 0
                node = mixer
                player = source
                replay = samples
            } else {
                node = engine.inputNode
            }
            let hardware = node.outputFormat(forBus: 0)
            guard hardware.sampleRate > 0, hardware.channelCount > 0,
                  let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber],
                                                                              considering: hardware) else {
                throw InputProblem("No compatible microphone is available.")
            }
            guard id == version else { return }
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            try await analyzer.prepareToAnalyze(in: format)
            guard id == version else { return }
            let (sequence, continuation) = AsyncStream<AnalyzerInput>.makeStream(bufferingPolicy: .bufferingOldest(128))
            let tap = try InputTap(from: hardware, to: format, stream: continuation, end: { [weak self] in
                Task { @MainActor in if self?.version == id { await self?.finish() } }
            }, failure: { [weak self] error in
                Task { @MainActor in if self?.version == id { self?.cancel(message: error) } }
            })
            self.analyzer = analyzer
            input = continuation
            results = Task {
                var committed = ""
                for try await result in transcriber.results {
                    guard id == version else { return }
                    let part = String(result.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                    let whole = [committed, part].filter { !$0.isEmpty }.joined(separator: " ")
                    if result.isFinal { committed = whole }
                    transcript = whole
                }
            }
            try await analyzer.start(inputSequence: sequence)
            guard id == version else { return }
            tap.install(on: node, format: hardware)
            tappedNode = node
            self.engine = engine
            engine.prepare()
            try engine.start()
            phase = .listening
            message = "Listening"
            if let player, let replay {
                player.scheduleBuffer(replay, at: nil, options: [], completionHandler: nil)
                player.play()
            }
        } catch {
            if id == version { cancel(message: error.localizedDescription) }
        }
    }

    private func stopInput() {
        engine?.stop()
        tappedNode?.removeTap(onBus: 0)
        tappedNode = nil
        engine = nil
        input?.finish()
        input = nil
    }

    func checkTalkCallback(_ fixture: URL) async throws -> [String: Any] {
        let start = ProcessInfo.processInfo.systemUptime
        var recognized: String?
        await begin(replaying: fixture) { recognized = $0 }
        while phase != .idle && ProcessInfo.processInfo.systemUptime - start < 25 {
            try await Task.sleep(for: .milliseconds(100))
        }
        guard let recognized, !recognized.isEmpty else {
            let error = message
            cancel()
            throw InputProblem("Digital Talk check did not finish: " + error)
        }
        let words = recognized.lowercased().split { !$0.isLetter && !$0.isNumber }
        let expected = "in 2 sentences explain why a robot uses feedback control".split(separator: " ")
        return ["transcript": recognized, "seconds": ProcessInfo.processInfo.systemUptime - start,
                "recognized_final_words": words.suffix(2).elementsEqual(expected.suffix(2)),
                "matched_all_words": words == expected,
                "input": "silent audio engine mixer", "microphone_opened": false]
    }

    func finish() async {
        guard phase == .listening, let analyzer else { return }
        let id = version
        phase = .finishing
        message = "Finishing transcript…"
        stopInput()
        do {
            try await analyzer.finalizeAndFinishThroughEndOfInput()
            try await results?.value
            guard id == version else { return }
            let text = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
            let completion = onUtterance
            reset()
            if text.isEmpty { message = "No speech recognized. Try again." }
            else if text.count > 640 { message = "The Uno accepts up to 640 characters per question." }
            else { message = ""; completion?(text) }
        } catch {
            if id == version { cancel(message: error.localizedDescription) }
        }
    }

    private func reset() {
        version = UUID()
        results?.cancel()
        results = nil
        analyzer = nil
        onUtterance = nil
        phase = .idle
    }

    func cancel(message: String = "") {
        stopInput()
        if let analyzer { Task { await analyzer.cancelAndFinishNow() } }
        reset()
        self.message = message
    }
}
