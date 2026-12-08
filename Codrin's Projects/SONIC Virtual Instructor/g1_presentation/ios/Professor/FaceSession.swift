import AVFoundation
import Combine
import CryptoKit
import Foundation
import Security

private enum FaceError: LocalizedError {
    case invalidLink, missingCertificate, notReady, invalidQuestion, invalidMedia, audioOutput
    case response(Int)

    var errorDescription: String? {
        switch self {
        case .invalidLink: return "Use the private HTTPS pairing link from the laptop."
        case .missingCertificate: return "This app is missing the laptop's public pairing certificate."
        case .notReady: return "Wait for the professor to be ready."
        case .invalidQuestion: return "Enter a question between 1 and 640 characters."
        case .invalidMedia: return "The professor reply audio or face timing was invalid."
        case .audioOutput: return "The iPhone could not play the professor's reply."
        case .response(403): return "The laptop denied pairing. Check the saved pairing link."
        case .response: return "The laptop could not complete the request."
        }
    }
}

private final class LaptopTrust: NSObject, URLSessionDelegate, URLSessionTaskDelegate, @unchecked Sendable {
    let host: String
    let port: Int
    let root: SecCertificate
    let leaf: Data?

    init(host: String, port: Int, root: SecCertificate, leaf: Data?) {
        self.host = host
        self.port = port
        self.root = root
        self.leaf = leaf
    }

    func urlSession(_ session: URLSession, didReceive challenge: URLAuthenticationChallenge,
                    completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        let space = challenge.protectionSpace
        guard space.authenticationMethod == NSURLAuthenticationMethodServerTrust,
              space.protocol == "https", space.host == host, space.port == port,
              let trust = space.serverTrust,
              SecTrustSetPolicies(trust, SecPolicyCreateSSL(true, leaf == nil ? host as CFString : nil)) == errSecSuccess,
              SecTrustSetAnchorCertificates(trust, [root] as CFArray) == errSecSuccess,
              SecTrustSetAnchorCertificatesOnly(trust, true) == errSecSuccess,
              SecTrustEvaluateWithError(trust, nil),
              leaf == nil || (SecTrustCopyCertificateChain(trust) as? [SecCertificate])?.first
                  .map({ SecCertificateCopyData($0) as Data }) == leaf else {
            completionHandler(.cancelAuthenticationChallenge, nil)
            return
        }
        completionHandler(.useCredential, URLCredential(trust: trust))
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

@MainActor
private final class LaptopConnection {
    private struct Route {
        let session: URLSession
        let origin: URLComponents
    }

    private let routes: [Route]
    private var active = 0
    private let token: String

    init(host: String, port: Int, token: String) throws {
        #if SWIFT_PACKAGE
        let resources = Bundle.module
        #else
        let resources = Bundle.main
        #endif
        guard let url = resources.url(forResource: "laptop-root", withExtension: "cer"),
              let bytes = try? Data(contentsOf: url),
              let root = SecCertificateCreateWithData(nil, bytes as CFData) else { throw FaceError.missingCertificate }
        self.token = token
        let leaf = resources.url(forResource: "laptop-leaf", withExtension: "cer")
            .flatMap { try? Data(contentsOf: $0) }
        let hostname = SHA256.hash(data: bytes).prefix(12).map { String(format: "%02x", $0) }.joined()
        let hosts = leaf == nil ? [host] : [host, "sonic-professor-\(hostname).local"]

        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpShouldSetCookies = false
        configuration.httpCookieStorage = nil
        configuration.urlCredentialStorage = nil
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.timeoutIntervalForRequest = 6
        configuration.timeoutIntervalForResource = 15
        routes = hosts.map { host in
            var address = URLComponents()
            address.scheme = "https"
            address.host = host
            address.port = port
            let trust = LaptopTrust(host: host, port: port, root: root, leaf: leaf)
            return Route(session: URLSession(configuration: configuration, delegate: trust, delegateQueue: nil),
                         origin: address)
        }
    }

    func close() { routes.forEach { $0.session.invalidateAndCancel() } }

    func request(_ path: String, query: [URLQueryItem] = [], body: Data? = nil) async throws -> Data {
        try await request(routes[active], path, query: query, body: body)
    }

    func state(player: String) async throws -> Data {
        let query = [URLQueryItem(name: "player", value: player)]
        do {
            return try await request("/api/state", query: query)
        } catch let error as URLError where routes.count == 2 {
            try Task.checkCancellation()
            let other = 1 - active
            do {
                let data = try await request(routes[other], "/api/state", query: query)
                active = other
                return data
            } catch is URLError {
                throw error
            }
        }
    }

    private func request(_ route: Route, _ path: String, query: [URLQueryItem], body: Data? = nil) async throws -> Data {
        var address = route.origin
        address.path = path
        address.queryItems = query.isEmpty ? nil : query
        guard let url = address.url else { throw FaceError.invalidLink }
        var request = URLRequest(url: url)
        // The existing laptop pairing cookie is the link token. Send it only to the pinned origin.
        request.setValue("instructor-display=\(token)", forHTTPHeaderField: "Cookie")
        if let body {
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = body
        }
        let (data, response) = try await route.session.data(for: request)
        guard let response = response as? HTTPURLResponse, response.url == url else {
            throw URLError(.badServerResponse)
        }
        guard (200..<300).contains(response.statusCode) else { throw FaceError.response(response.statusCode) }
        return data
    }

    func post<Response: Decodable>(_ path: String, _ fields: [String: Any]) async throws -> Response {
        let body = try JSONSerialization.data(withJSONObject: fields)
        return try JSONDecoder().decode(Response.self, from: await request(path, body: body))
    }
}

private struct FaceTimeline: Decodable, Sendable {
    let fps: Double
    let seconds: Double
    let weights: [[Float]]
    let sourceSHA256: String?

    enum CodingKeys: String, CodingKey { case fps, seconds, weights, sourceSHA256 = "source_sha256" }

    func matches(_ audio: Data) -> Bool {
        guard (1...120).contains(fps), seconds > 0, seconds.isFinite, !weights.isEmpty,
              weights.count <= 72_000, weights.allSatisfy({ $0.count == 9 && $0.allSatisfy(\.isFinite) }) else { return false }
        guard let sourceSHA256 else { return true }
        let checksum = SHA256.hash(data: audio).map { String(format: "%02x", $0) }.joined()
        return checksum == sourceSHA256
    }

    func sample(at time: Double) -> [Float] {
        let frame = min(Double(weights.count - 1), max(0, time * fps))
        let left = Int(frame)
        let right = min(left + 1, weights.count - 1)
        let mix = Float(frame - Double(left))
        return zip(weights[left], weights[right]).map { start, end in start + (end - start) * mix }
    }
}

@MainActor
final class FaceSession: NSObject, ObservableObject, AVAudioPlayerDelegate {
    @Published private(set) var status = "Enter the private laptop pairing link."
    @Published private(set) var canSpeak = false
    let portraitReady = true
    @Published private(set) var mouthWeights = Array(repeating: Float.zero, count: 9)

    enum Endpoint: String, CaseIterable, Identifiable {
        case laptop
        var id: Self { self }
        var title: String { "Laptop" }
    }

    struct Pairing {
        fileprivate let host: String
        fileprivate let port: Int
        fileprivate let token: String

        init(_ link: String, endpoint: Endpoint) throws {
            let address = try Self.pairingAddress(link)
            guard address.scheme == "https", let host = address.host,
                  address.percentEncodedHost == host, let port = address.port, port == 8091,
                  address.user == nil, address.password == nil, address.fragment == nil,
                  ["/", "/talk"].contains(address.percentEncodedPath), Self.isPrivateIPv4(host),
                  let items = address.queryItems, items.count == 1, items[0].name == "pair",
                  let token = items[0].value, token.utf8.count == 32,
                  token.allSatisfy({ Self.tokenAlphabet.contains($0) }) else { throw FaceError.invalidLink }
            self.host = host
            self.port = port
            self.token = token
        }

        private static let tokenAlphabet = Set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")

        private static func pairingAddress(_ link: String) throws -> URLComponents {
            guard let address = URLComponents(string: link.trimmingCharacters(in: .whitespacesAndNewlines)) else {
                throw FaceError.invalidLink
            }
            guard address.scheme == "sonic-professor" else { return address }
            guard address.host == "pair", address.percentEncodedPath.isEmpty, address.port == nil,
                  address.user == nil, address.password == nil, address.fragment == nil,
                  let items = address.queryItems, items.count == 1, items[0].name == "url",
                  let url = items[0].value, let pairing = URLComponents(string: url) else { throw FaceError.invalidLink }
            return pairing
        }

        private static func isPrivateIPv4(_ host: String) -> Bool {
            let parts = host.split(separator: ".", omittingEmptySubsequences: false)
            let octets = parts.compactMap { Int($0) }
            guard octets.count == 4, parts.count == 4, octets.allSatisfy({ (0...255).contains($0) }),
                  octets.map({ String($0) }).joined(separator: ".") == host else { return false }
            return octets[0] == 10 || (octets[0] == 172 && (16...31).contains(octets[1]))
                || (octets[0] == 192 && octets[1] == 168)
        }
    }

    private struct InstructorState: Decodable {
        struct Stream: Decodable {
            let id: String
            let ready: Int
            let ended: Int
            let complete: Bool
            let buffered: Bool
            let owned: Bool
            let responsive_budget: Double?
            let display_clips: [Int]?
            let display_prepared: [Int]?
        }
        struct Result: Decodable { let id: String; let state: String }
        let app: String
        let state: String
        let queued: Int
        let current: String?
        let tutor_ready: Bool?
        let stream: Stream?
        let last: Result?
    }

    private struct Media: Sendable {
        let audio: Data
        let face: FaceTimeline
        let displayVoice: Bool
    }
    private struct AssetLoad {
        let displayVoice: Bool
        let preloaded: Bool
        let task: Task<Media, Error>
    }
    private struct Reservation: Decodable { let play: Bool; let start_in: Double?; let activity: Bool? }
    private struct Acknowledgement: Decodable { let ok: Bool }
    private struct AcceptedQuestion: Decodable { let id: String }

    private final class Clip {
        let part: Int
        let player: AVAudioPlayer
        let face: FaceTimeline
        let start: TimeInterval
        let rtt: TimeInterval
        let activity: Bool
        var reporting = false
        var lastReport: TimeInterval = 0
        var lastOffset: TimeInterval = 0
        var lastAdvance: TimeInterval = 0

        init(part: Int, player: AVAudioPlayer, face: FaceTimeline, start: TimeInterval,
             rtt: TimeInterval, activity: Bool) {
            self.part = part
            self.player = player
            self.face = face
            self.start = start
            self.rtt = rtt
            self.activity = activity
        }
    }

    private let playerID = UUID().uuidString.lowercased()
    private var connection: LaptopConnection?
    private var connectionID = UUID()
    private var foreground = true
    private var pollTask: Task<Void, Never>?
    private var clockTask: Task<Void, Never>?
    private var sending = false
    private var questionID: String?
    private var acceptedAt: TimeInterval = 0
    private var questionNotice: String?
    private var streamID: String?
    private var nextPart = 0
    private var firstReady: TimeInterval?
    private var mediaLoads: [Int: AssetLoad] = [:]
    private var clips: [Clip] = []
    private var completed: Set<Int> = []
    private var revision: Double = 0

    func connect(_ pairings: [Pairing]) {
        pausePolling()
        connection?.close()
        connection = nil
        questionID = nil
        questionNotice = nil
        sending = false
        guard let pairing = pairings.first else {
            status = "Enter the private laptop pairing link."
            return
        }
        do {
            connection = try LaptopConnection(host: pairing.host, port: pairing.port, token: pairing.token)
            startPolling()
        } catch { status = error.localizedDescription }
    }

    func setForeground(_ foreground: Bool) {
        guard self.foreground != foreground else { return }
        self.foreground = foreground
        if foreground { startPolling() }
        else { pausePolling() }
    }

    private func pausePolling() {
        connectionID = UUID()
        pollTask?.cancel()
        pollTask = nil
        sending = false
        canSpeak = false
        resetPlayback()
    }

    private func startPolling() {
        guard foreground, let connection else { return }
        let id = connectionID
        status = "Connecting to the laptop…"
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, self.connectionID == id else { return }
                await self.refresh(connection, id: id)
                try? await Task.sleep(for: .milliseconds(140))
            }
        }
    }

    func submit(_ question: String) async throws {
        let prompt = question.trimmingCharacters(in: .whitespacesAndNewlines)
        guard (1...640).contains(prompt.unicodeScalars.count) else { throw FaceError.invalidQuestion }
        guard canSpeak, let connection else { throw FaceError.notReady }
        let id = connectionID
        sending = true
        canSpeak = false
        questionNotice = nil
        status = "Sending your question…"
        do {
            let accepted: AcceptedQuestion = try await connection.post("/api/cmd", [
                "prompt": prompt, "voice": "professor", "tutor": "full"
            ])
            guard connectionID == id else { throw CancellationError() }
            guard Self.validTurnID(accepted.id) else { throw URLError(.cannotParseResponse) }
            sending = false
            questionID = accepted.id
            acceptedAt = ProcessInfo.processInfo.systemUptime
            status = "The professor is preparing a reply…"
        } catch {
            guard connectionID == id else { throw CancellationError() }
            sending = false
            if case FaceError.response(let code) = error, (400..<500).contains(code) {
                questionNotice = error.localizedDescription
                throw error
            }
            questionNotice = "Question acceptance is unknown. Check for a reply before sending again."
            status = questionNotice ?? status
            throw CancellationError()
        }
    }

    private func refresh(_ connection: LaptopConnection, id: UUID) async {
        do {
            let data = try await connection.state(player: playerID)
            let state = try JSONDecoder().decode(InstructorState.self, from: data)
            guard connectionID == id, !Task.isCancelled else { return }
            guard state.app == "sonic-instructor" else { throw URLError(.cannotParseResponse) }
            updateStatus(state)
            if let stream = state.stream {
                try await sync(stream, connection: connection, id: id)
            } else if streamID != nil {
                resetPlayback()
            }
        } catch {
            guard connectionID == id, !Task.isCancelled else { return }
            canSpeak = false
            if let problem = error as? FaceError { status = problem.localizedDescription }
            else { status = "Waiting for the laptop. Reconnecting…" }
        }
    }

    private func updateStatus(_ state: InstructorState) {
        if let questionID, let last = state.last, questionID == last.id {
            self.questionID = nil
            if last.state == "error" || last.state == "cancelled" {
                questionNotice = "The professor could not finish the reply."
            }
        }
        let idle = state.state == "idle" && state.queued == 0 && state.current == nil && state.stream == nil
        if idle, questionID != nil, ProcessInfo.processInfo.systemUptime - acceptedAt > 3 {
            questionID = nil
            questionNotice = "The laptop no longer has that reply. Ask the question again."
        }
        canSpeak = idle && state.tutor_ready == true && !sending && questionID == nil
        if sending { status = "Sending your question…" }
        else if state.state == "speaking", !clips.isEmpty { status = "The professor is speaking…" }
        else if !idle || questionID != nil { status = "The professor is preparing a reply…" }
        else if canSpeak { status = questionNotice ?? "Ready. Ask a question." }
        else { status = "Waiting for the Uno Q tutor…" }
    }

    private static func validTurnID(_ id: String) -> Bool {
        id.utf8.count == 32 && id.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    private func resetPlayback(turn: String? = nil, next: Int = 0) {
        clockTask?.cancel()
        clockTask = nil
        for clip in clips {
            if clip.reporting { report(clip, playing: false, offset: clip.lastOffset) }
            clip.player.stop()
        }
        clips.removeAll()
        completed.removeAll()
        for load in mediaLoads.values { load.task.cancel() }
        mediaLoads.removeAll()
        mouthWeights = Array(repeating: .zero, count: 9)
        streamID = turn
        nextPart = next
        firstReady = nil
    }

    private func prefetch(_ stream: InstructorState.Stream, connection: LaptopConnection) {
        for part in nextPart..<(nextPart + 3) where part <= 9_999 {
            let prepared = stream.display_prepared?.contains(part) == true
            guard part < stream.ready || prepared else { continue }
            let useDisplay = prepared || stream.display_clips?.contains(part) == true
            if let load = mediaLoads[part], load.displayVoice == useDisplay { continue }
            mediaLoads[part]?.task.cancel()
            let path = "/turn/\(stream.id)/\(part)/"
            let query = useDisplay ? [URLQueryItem(name: "source", value: "display")] : []
            let task = Task {
                async let audio = connection.request(path + "voice.wav", query: query)
                async let face = connection.request(path + "face.json", query: query)
                let samples = try await audio
                let timeline = try JSONDecoder().decode(FaceTimeline.self, from: await face)
                guard timeline.matches(samples) else { throw FaceError.invalidMedia }
                return Media(audio: samples, face: timeline, displayVoice: useDisplay)
            }
            mediaLoads[part] = AssetLoad(displayVoice: useDisplay, preloaded: part >= stream.ready, task: task)
        }
    }

    private func sync(_ stream: InstructorState.Stream, connection: LaptopConnection, id: UUID) async throws {
        guard Self.validTurnID(stream.id), (-1..<10_000).contains(stream.ended), (0...10_000).contains(stream.ready)
        else { throw URLError(.cannotParseResponse) }
        if streamID != stream.id { resetPlayback(turn: stream.id, next: stream.ended + 1) }
        if stream.owned {
            if !clips.isEmpty { resetPlayback(turn: stream.id, next: stream.ended + 1) }
            return
        }
        let firstUnheard = stream.ended + 1
        completed = completed.filter { $0 >= firstUnheard }
        var expected = firstUnheard
        while completed.contains(expected) {
            let ack: Acknowledgement = try await connection.post("/api/ended", [
                "turn": stream.id, "part": expected, "player": playerID
            ])
            guard id == connectionID, !Task.isCancelled else { return }
            guard ack.ok else { break }
            completed.remove(expected)
            expected += 1
        }
        nextPart = max(nextPart, expected)
        guard nextPart < stream.ready else {
            prefetch(stream, connection: connection)
            return
        }
        prefetch(stream, connection: connection)
        let now = ProcessInfo.processInfo.systemUptime
        if firstReady == nil { firstReady = now }
        let budget = stream.responsive_budget ?? 1
        if stream.buffered && !stream.complete && stream.ready < 2 && now - (firstReady ?? now) < budget { return }
        if let last = clips.last, last.start + last.player.duration - last.player.deviceCurrentTime > 0.52 { return }
        let part = nextPart
        guard let load = mediaLoads[part] else { return }
        let media: Media
        do { media = try await load.task.value }
        catch {
            if id == connectionID { mediaLoads.removeValue(forKey: part) }
            if load.preloaded, case FaceError.response(404) = error { return }
            throw error
        }
        guard id == connectionID, !Task.isCancelled else { return }
        try await schedule(media, part: part, turn: stream.id, connection: connection, id: id)
    }

    private func schedule(_ media: Media, part: Int, turn: String, connection: LaptopConnection, id: UUID) async throws {
        let audioSession = AVAudioSession.sharedInstance()
        if clips.isEmpty {
            try audioSession.setCategory(.playback, mode: .spokenAudio)
            try audioSession.setActive(true)
        }
        let audio = try AVAudioPlayer(data: media.audio)
        guard abs(audio.duration - media.face.seconds) < 0.1, audio.prepareToPlay() else { throw FaceError.invalidMedia }
        let previousEnd = clips.last.map { $0.start + $0.player.duration }
        let lead = max(media.displayVoice ? 0.045 : 0.1, (previousEnd ?? audio.deviceCurrentTime) - audio.deviceCurrentTime)
        let sent = ProcessInfo.processInfo.systemUptime
        let ack: Reservation = try await connection.post("/api/play", [
            "turn": turn, "player": playerID, "part": part, "lead": lead,
            "activity": true, "clockHeartbeat": true
        ])
        guard id == connectionID, !Task.isCancelled, ack.play, let serverDelay = ack.start_in else { return }
        let rtt = ProcessInfo.processInfo.systemUptime - sent
        let outputLatency = audioSession.outputLatency + audioSession.ioBufferDuration
        let clock = audio.deviceCurrentTime
        let start = max(clock + 0.01, previousEnd ?? 0, clock + serverDelay - rtt / 2 - outputLatency)
        audio.delegate = self
        guard audio.play(atTime: start) else { throw FaceError.audioOutput }
        clips.append(Clip(part: part, player: audio, face: media.face, start: start, rtt: rtt, activity: ack.activity == true))
        mediaLoads.removeValue(forKey: part)
        nextPart += 1
        startClock()
    }

    private func startClock() {
        guard clockTask == nil else { return }
        clockTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                self.tick()
                try? await Task.sleep(for: .milliseconds(33))
            }
        }
    }

    private func tick() {
        let session = AVAudioSession.sharedInstance()
        let latency = session.outputLatency + session.ioBufferDuration
        let now = ProcessInfo.processInfo.systemUptime
        var movedFace = false
        for clip in clips {
            let offset = max(0, clip.player.currentTime - latency)
            if offset > clip.lastOffset + 0.0001 {
                clip.lastOffset = offset
                clip.lastAdvance = now
            }
            let playing = clip.player.isPlaying && offset > 0 && now - clip.lastAdvance < 0.105
            if playing {
                mouthWeights = clip.face.sample(at: offset)
                movedFace = true
            }
            if playing != clip.reporting || (playing && now - clip.lastReport >= 0.14) {
                report(clip, playing: playing, offset: offset)
            }
        }
        if !movedFace, mouthWeights.contains(where: { $0 != 0 }) { mouthWeights = Array(repeating: .zero, count: 9) }
    }

    private func report(_ clip: Clip, playing: Bool, offset: Double) {
        guard clip.activity, let connection, let streamID else { return }
        clip.reporting = playing
        clip.lastReport = ProcessInfo.processInfo.systemUptime
        revision = max(revision + 0.001, Date().timeIntervalSince1970 * 1000)
        let body: [String: Any] = [
            "turn": streamID, "part": clip.part, "player": playerID, "revision": revision,
            "playing": playing, "clockHeartbeat": true, "delay": 0,
            "offset": min(clip.player.duration, offset), "rtt": min(0.3, clip.rtt)
        ]
        guard let payload = try? JSONSerialization.data(withJSONObject: body) else { return }
        Task { _ = try? await connection.request("/api/playback", body: payload) }
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let identity = ObjectIdentifier(player)
        Task { @MainActor [weak self] in self?.finished(identity, success: flag) }
    }

    nonisolated func audioPlayerDecodeErrorDidOccur(_ player: AVAudioPlayer, error: (any Error)?) {
        let identity = ObjectIdentifier(player)
        Task { @MainActor [weak self] in self?.finished(identity, success: false) }
    }

    private func finished(_ identity: ObjectIdentifier, success: Bool) {
        guard let index = clips.firstIndex(where: { ObjectIdentifier($0.player) == identity }) else { return }
        let clip = clips.remove(at: index)
        report(clip, playing: false, offset: success ? clip.player.duration : clip.lastOffset)
        if success { completed.insert(clip.part) }
        else {
            resetPlayback(turn: streamID, next: clip.part)
            status = FaceError.audioOutput.localizedDescription
        }
        if clips.isEmpty {
            clockTask?.cancel()
            clockTask = nil
            mouthWeights = Array(repeating: .zero, count: 9)
        }
    }
}
