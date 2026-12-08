import Security
import SwiftUI
import VisionKit

@main
struct ProfessorApp: App {
    var body: some Scene { WindowGroup { ProfessorView() } }
}

@MainActor
private enum PairingKey {
    private static let query: [String: Any] = [
        kSecClass as String: kSecClassGenericPassword,
        kSecAttrService as String: "Professor board pairing",
        kSecAttrAccount as String: "laptop"
    ]

    static func load() -> String? {
        var q = query
        q[kSecReturnData as String] = true
        var result: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &result) == errSecSuccess,
              let bytes = result as? Data else { return nil }
        return String(data: bytes, encoding: .utf8)
    }
    static func save(_ value: String) {
        let data = Data(value.utf8)
        if SecItemUpdate(query as CFDictionary, [kSecValueData as String:data] as CFDictionary) == errSecItemNotFound {
            var q = query
            q[kSecValueData as String] = data
            q[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
            SecItemAdd(q as CFDictionary, nil)
        }
    }
}

private struct PairingScanner: UIViewControllerRepresentable {
    let found: (String) -> Void
    func makeCoordinator() -> Coordinator { Coordinator(found) }
    func makeUIViewController(context: Context) -> DataScannerViewController {
        let scanner = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.qr])],
                                                recognizesMultipleItems: false)
        scanner.delegate = context.coordinator
        return scanner
    }
    func updateUIViewController(_ scanner: DataScannerViewController, context: Context) {
        if !scanner.isScanning { try? scanner.startScanning() }
    }
    static func dismantleUIViewController(_ scanner: DataScannerViewController, coordinator: Coordinator) {
        scanner.stopScanning()
    }
    final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        let found: (String) -> Void
        var delivered = false
        init(_ found: @escaping (String) -> Void) { self.found = found }
        func dataScanner(_ scanner: DataScannerViewController, didAdd addedItems: [RecognizedItem],
                         allItems: [RecognizedItem]) {
            for item in addedItems where !delivered {
                if case .barcode(let code) = item, let value = code.payloadStringValue {
                    delivered = true
                    scanner.stopScanning()
                    found(value)
                }
            }
        }
    }
}

@MainActor
private struct ProfessorView: View {
    private static let portrait: UIImage? = {
        #if SWIFT_PACKAGE
        let assets = Bundle.module
        #else
        let assets = Bundle.main
        #endif
        guard let url = assets.url(forResource: "portrait", withExtension: "png") else { return nil }
        return UIImage(contentsOfFile: url.path)
    }()
    @StateObject private var face = FaceSession()
    @StateObject private var speech = SpeechInput()
    @Environment(\.scenePhase) private var scenePhase
    @State private var link = ""
    @State private var question = ""
    @State private var feedback = ""
    @State private var paired = false
    @State private var setup = false
    @State private var scan = false
    @State private var typing = false
    @State private var sending = false
    @State private var restored = false

    var body: some View {
        VStack(spacing: 10) {
            HStack {
                Text("Virtual Professor").font(.headline)
                Spacer()
                Button("Pairing", systemImage: "network") { setup = true }
                    .disabled(sending || speech.phase != .idle)
            }.padding(.horizontal)
            ZStack {
                Color(red: 0.09, green: 0.15, blue: 0.15)
                if let portrait = Self.portrait {
                    Image(uiImage: portrait).resizable().scaledToFit().accessibilityLabel("Professor portrait")
                }
                NativeProfessorFace(articulation: { face.mouthWeights }, paused: scenePhase != .active)
                if !paired {
                    VStack {
                        Spacer()
                        Button("Connect to professor", systemImage: "qrcode.viewfinder") { setup = true }
                            .buttonStyle(.borderedProminent).padding()
                    }
                }
            }.clipShape(RoundedRectangle(cornerRadius: 16))
            Text(visibleStatus)
                .font(.subheadline).multilineTextAlignment(.center).accessibilityLabel("Status")
            if speech.phase != .idle && !speech.transcript.isEmpty {
                Text(speech.transcript).font(.callout).lineLimit(3)
            }
            HStack {
                Button(speech.phase == .listening ? "Finish question" : "Talk",
                       systemImage: speech.phase == .listening ? "stop.circle" : "mic.fill") {
                    if speech.phase == .listening { Task { await speech.finish() } }
                    else {
                        feedback = ""
                        Task { await speech.begin { text in submit(text) } }
                    }
                }
                .buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(sending || !(speech.phase == .listening || (face.canSpeak && speech.phase == .idle)))
                Button("Type", systemImage: "keyboard") { typing = true }
                    .buttonStyle(.bordered).disabled(!face.canSpeak || sending || speech.phase != .idle)
            }
        }
        .padding().preferredColorScheme(.dark).tint(.mint)
        .task {
            if !restored {
                restored = true
                let arguments = ProcessInfo.processInfo.arguments
                restorePairings(arguments: arguments)
                if arguments.contains("--benchmark-asr") { await benchmark() }
                if arguments.contains("verify-talk-audio") { await benchmark(talk: true) }
            }
        }
        .onOpenURL { url in
            guard speech.phase == .idle && !sending else { return }
            restored = true
            connect(url.absoluteString)
        }
        .onChange(of: scenePhase) { _, phase in
            face.setForeground(phase != .background)
            if phase == .active, restored, speech.phase == .idle, !sending,
               let provisioned = takeUSBPairing() {
                connect(provisioned)
            } else if phase == .background || (phase == .inactive && speech.phase == .listening) {
                if speech.phase != .idle { speech.cancel(message: "Microphone paused.") }
            }
        }
        .onChange(of: face.canSpeak) { _, ready in
            if !ready && speech.phase != .idle { speech.cancel() }
        }
        .sheet(isPresented: $setup) {
            NavigationStack {
                Form {
                    Section("Professor laptop") {
                        TextField("Private HTTPS pairing link", text: $link)
                            .keyboardType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
                        Button("Connect") { connect(link) }.disabled(link.isEmpty)
                        if DataScannerViewController.isSupported {
                            Button("Scan pairing QR", systemImage: "qrcode.viewfinder") { scan = true }
                        }
                    }
                    if !feedback.isEmpty { Text(feedback).font(.callout) }
                }
                .navigationTitle("Pair professor laptop")
                .toolbar { Button("Done") { setup = false } }
                .sheet(isPresented: $scan) {
                    ZStack(alignment: .bottom) {
                        PairingScanner { value in
                            link = value
                            scan = false
                            connect(value)
                        }
                        Button("Close scanner") { scan = false }.buttonStyle(.borderedProminent).padding()
                    }
                }
            }
        }
        .sheet(isPresented: $typing) {
            NavigationStack {
                Form {
                    TextField("Question for the professor", text: $question, axis: .vertical)
                    Button("Send") { let text = question; typing = false; submit(text) }
                        .disabled(!face.canSpeak || sending || question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || question.count > 640)
                }
                .navigationTitle("Ask a question").toolbar { Button("Close") { typing = false } }
            }
        }
    }

    private var visibleStatus: String {
        if speech.phase != .idle && !speech.message.isEmpty { return speech.message }
        if paired && !face.canSpeak { return face.status }
        if !feedback.isEmpty { return feedback }
        return speech.message.isEmpty ? face.status : speech.message
    }

    private func restorePairings(arguments: [String]) {
        let provisioned = takeUSBPairing()
        let launched = arguments.firstIndex(of: "--pair-laptop").flatMap { index in
            arguments.dropFirst(index + 1).first
        }
        for value in [provisioned, launched, PairingKey.load()].compactMap({ $0 }) {
            if (try? FaceSession.Pairing(value, endpoint: .laptop)) != nil {
                connect(value)
                return
            }
        }
    }

    private func takeUSBPairing() -> String? {
        let files = FileManager.default
        guard let documents = files.urls(for: .documentDirectory, in: .userDomainMask).first else { return nil }
        let url = documents.appendingPathComponent("usb-pairing.txt")
        guard let file = try? FileHandle(forReadingFrom: url) else { return nil }
        defer {
            try? file.close()
            try? files.removeItem(at: url)
        }
        guard let data = try? file.read(upToCount: 2049), data.count <= 2048 else { return nil }
        return String(data: data, encoding: .utf8)
    }

    private func connect(_ value: String) {
        do {
            let pairing = try FaceSession.Pairing(value, endpoint: .laptop)
            PairingKey.save(value)
            face.connect([pairing])
            paired = true
            feedback = ""
            link = ""
            setup = false
        } catch { feedback = error.localizedDescription }
    }

    private func benchmark(talk: Bool = false) async {
        #if SWIFT_PACKAGE
        let assets = Bundle.module
        #else
        let assets = Bundle.main
        #endif
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let receipt = documents.appendingPathComponent(talk ? "talk-audio-check.json" : "native-asr.json")
        var report: [String: Any] = ["os": UIDevice.current.systemVersion,
                                     "date": ISO8601DateFormatter().string(from: Date())]
        func save() {
            if let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted,.sortedKeys]) {
                try? data.write(to: receipt, options: .atomic)
            }
        }
        report["state"] = "running"
        save()
        do {
            if talk {
                // A user can only tap Talk after the face has connected to the
                // tutor. Exercise that same startup sequence after a cold launch.
                let deadline = ContinuousClock.now.advanced(by: .seconds(20))
                while !face.canSpeak {
                    guard ContinuousClock.now < deadline else {
                        throw NSError(domain: "TalkReplay", code: 1, userInfo: [
                            NSLocalizedDescriptionKey: "Talk did not become available: " + face.status
                        ])
                    }
                    try await Task.sleep(for: .milliseconds(100))
                }
            }
            guard let wav = assets.url(forResource: "feedback-question", withExtension: "wav") else {
                throw CocoaError(.fileNoSuchFile)
            }
            report["first"] = talk ? try await speech.checkTalkCallback(wav) : try await speech.benchmarkFile(wav)
            save()
            report["warm"] = talk ? try await speech.checkTalkCallback(wav) : try await speech.benchmarkFile(wav)
            report["state"] = "finished"
        } catch {
            report["error"] = error.localizedDescription
            report["state"] = "error"
        }
        save()
    }

    private func submit(_ text: String) {
        guard face.canSpeak, !sending else { feedback = "Wait for the current reply to finish."; return }
        sending = true
        feedback = ""
        Task {
            defer { sending = false }
            do { try await face.submit(text); question = "" }
            catch is CancellationError { question = text }
            catch { question = text; feedback = error.localizedDescription }
        }
    }
}
