import Foundation
import os
import SceneKit
import SwiftUI

@MainActor
struct NativeProfessorFace: UIViewRepresentable {
    let articulation: () -> [Float]
    let paused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> SCNView {
        let view = SCNView()
        view.backgroundColor = .clear
        view.isOpaque = false
        view.preferredFramesPerSecond = 30
        view.antialiasingMode = .multisampling4X
        view.isAccessibilityElement = true
        view.accessibilityLabel = "Animated professor"
        context.coordinator.attach(view)
        return view
    }

    func updateUIView(_ view: SCNView, context: Context) {
        let coordinator = context.coordinator
        coordinator.articulation = articulation
        coordinator.reduceMotion = reduceMotion
        coordinator.displayLink?.isPaused = paused
        view.isPlaying = !paused
    }

    static func dismantleUIView(_ view: SCNView, coordinator: Coordinator) {
        coordinator.displayLink?.invalidate()
    }

    @MainActor
    final class Coordinator: NSObject {
        var articulation: () -> [Float] = { [] }
        var reduceMotion = false
        var displayLink: CADisplayLink?
        private weak var view: SCNView?
        private var portrait: PortraitScene?
        private var nextBlink = 0.0
        private var aspect = 0.0

        func attach(_ view: SCNView) {
            do {
                let portrait = try PortraitScene()
                self.view = view
                self.portrait = portrait
                view.scene = portrait.scene
                view.pointOfView = portrait.camera
                let link = CADisplayLink(target: self, selector: #selector(draw(_:)))
                link.preferredFrameRateRange = CAFrameRateRange(minimum: 24, maximum: 30, preferred: 30)
                link.add(to: .main, forMode: .common)
                displayLink = link
                Logger(subsystem: "org.sonicinstructor.professor", category: "face")
                    .info("Loaded native professor face")
            } catch {
                // The static bundled portrait stays visible if the 3D asset cannot be read.
                Logger(subsystem: "org.sonicinstructor.professor", category: "face")
                    .error("Could not load the native professor face")
            }
        }

        @objc private func draw(_ link: CADisplayLink) {
            guard let portrait, let view, view.bounds.width > 0, view.bounds.height > 0 else { return }
            let newAspect = Double(view.bounds.width / view.bounds.height)
            if newAspect != aspect {
                aspect = newAspect
                portrait.fit(aspect: newAspect)
            }

            let time = link.targetTimestamp
            let weights = articulation()
            let poseTime = reduceMotion ? 0 : time
            let motion: Float = reduceMotion ? 0 : 1
            let yaw = motion * 0.019 * sin(Float(poseTime * 0.59 + 0.4))
            let pitch = motion * 0.010 * sin(Float(poseTime * 0.78))
            let roll = motion * (0.011 * sin(Float(poseTime * 0.47)) - yaw * 0.085)
            let rise = motion * (weights.isEmpty ? 0.0022 : 0.0011) * sin(Float(poseTime * 1.41))
            let eyeYaw = motion * 0.013 * sin(Float(poseTime * 0.41 + 0.9)) - yaw
            let eyePitch = motion * 0.008 * sin(Float(poseTime * 0.98)) - pitch
            if time > nextBlink + 0.205 { nextBlink = time + Double.random(in: 2.8...5.9) }
            let age = time - nextBlink
            let blink = motion * smoothstep(age / 0.055) * (1 - smoothstep((age - 0.080) / 0.125))

            SCNTransaction.begin()
            SCNTransaction.disableActions = true
            portrait.pose(pitch: pitch, yaw: yaw, roll: roll, rise: rise, eyePitch: eyePitch, eyeYaw: eyeYaw)
            portrait.morph(weights, blink: blink)
            SCNTransaction.commit()
        }

        private func smoothstep(_ fraction: Double) -> Float {
            let value = Float(min(1, max(0, fraction)))
            return value * value * (3 - 2 * value)
        }
    }
}

@MainActor
private final class PortraitScene {
    let scene = SCNScene()
    let camera = SCNNode()
    private let pivot = SCNNode()
    private let neck: SIMD3<Float>
    private let size: SIMD3<Float>
    private let morphers: [SCNMorpher]
    private let eyes: [SCNNode]

    init() throws {
        #if SWIFT_PACKAGE
        let bundle = Bundle.module
        #else
        let bundle = Bundle.main
        #endif
        guard let url = bundle.url(forResource: "professor", withExtension: "glb") else {
            throw PortraitAsset.Failure.invalidModel
        }

        let asset = try PortraitAsset(url)
        let model = SCNNode()
        var morphers: [SCNMorpher] = []
        var eyes: [SCNNode] = []
        var minimum = SIMD3<Float>(repeating: .infinity)
        var maximum = SIMD3<Float>(repeating: -.infinity)
        for object in asset.document.nodes {
            guard let mesh = object.mesh else { continue }
            let node = try asset.makeNode(mesh: mesh)
            if let offset = object.translation, offset.count == 3 {
                node.simdPosition = SIMD3(offset[0], offset[1], offset[2])
            }
            let (lower, upper) = try asset.neutralBounds(mesh: mesh)
            minimum = simd_min(minimum, lower + node.simdPosition)
            maximum = simd_max(maximum, upper + node.simdPosition)
            if let morpher = node.morpher { morphers.append(morpher) }
            if object.name?.hasPrefix("eyeball_") == true { eyes.append(node) }
            model.addChildNode(node)
        }
        guard !morphers.isEmpty, !eyes.isEmpty else { throw PortraitAsset.Failure.invalidModel }
        self.morphers = morphers
        self.eyes = eyes

        size = maximum - minimum
        let center = (minimum + maximum) / 2
        neck = SIMD3(center.x, minimum.y + size.y * 0.21, center.z)
        pivot.simdPivot = matrix_identity_float4x4
        pivot.simdPosition = neck
        model.simdPosition = -neck
        pivot.addChildNode(model)
        scene.rootNode.addChildNode(pivot)

        scene.background.contents = UIColor(red: 32 / 255, green: 51 / 255, blue: 50 / 255, alpha: 1)
        let lens = SCNCamera()
        lens.usesOrthographicProjection = true
        lens.zNear = 0.005
        lens.zFar = 12
        lens.projectionDirection = .vertical
        camera.camera = lens
        let focus = center + SIMD3(0, size.y * 0.087, 0)
        camera.simdPosition = focus + SIMD3(0, 0.008, 2.5)
        camera.simdLook(at: focus)
        scene.rootNode.addChildNode(camera)
        fit(aspect: 0.75)
    }

    func fit(aspect: Double) {
        let span = max(Double(size.y) * 0.82 * 1.09, Double(size.x) * 1.1 / aspect)
        // SceneKit's vertical scale is the distance from the center to the frame edge.
        camera.camera?.orthographicScale = span / 2
    }

    func pose(pitch: Float, yaw: Float, roll: Float, rise: Float, eyePitch: Float, eyeYaw: Float) {
        pivot.simdEulerAngles = SIMD3(pitch, yaw, roll)
        pivot.simdPosition.y = neck.y + rise
        for eye in eyes { eye.simdEulerAngles = SIMD3(eyePitch, eyeYaw, 0) }
    }

    func morph(_ weights: [Float], blink: Float) {
        for morpher in morphers {
            for index in 0..<9 {
                let value = index < weights.count ? weights[index] : 0
                morpher.setWeight(CGFloat(value.isFinite ? value : 0), forTargetAt: index)
            }
            morpher.setWeight(CGFloat(blink), forTargetAt: 9)
        }
    }

}

// Reads the embedded buffer and triangle primitives of the bundled professor GLB.
@MainActor
private struct PortraitAsset {
    enum Failure: Error { case invalidModel }

    struct Document: Decodable {
        struct Node: Decodable {
            let name: String?
            let mesh: Int?
            let translation: [Float]?
        }

        struct Primitive: Decodable {
            let attributes: [String: Int]
            let targets: [[String: Int]]?
            let indices: Int
            let material: Int
        }

        struct Mesh: Decodable { let primitives: [Primitive] }
        struct Image: Decodable { let bufferView: Int }
        struct Texture: Decodable { let source: Int }
        struct TextureReference: Decodable { let index: Int }

        struct Material: Decodable {
            struct Surface: Decodable {
                let baseColorTexture: TextureReference
            }
            let pbrMetallicRoughness: Surface
        }

        struct Accessor: Decodable {
            let bufferView: Int
            let byteOffset: Int?
            let componentType: Int
            let count: Int
            let type: String
            let min: [Float]?
            let max: [Float]?
        }

        struct BufferView: Decodable {
            let byteOffset: Int?
            let byteLength: Int
            let byteStride: Int?
        }

        let nodes: [Node]
        let meshes: [Mesh]
        let images: [Image]
        let textures: [Texture]
        let materials: [Material]
        let accessors: [Accessor]
        let bufferViews: [BufferView]
    }

    let document: Document
    private let binary: Data

    init(_ url: URL) throws {
        let file = try Data(contentsOf: url, options: .mappedIfSafe)
        func header(_ offset: Int) -> Int {
            Int(file.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) })
        }
        guard file.count >= 28, header(0) == 0x46546c67, header(4) == 2, header(8) == file.count,
              header(16) == 0x4e4f534a else { throw Failure.invalidModel }
        let jsonEnd = 20 + header(12)
        guard jsonEnd <= file.count - 8, header(jsonEnd + 4) == 0x004e4942,
              header(jsonEnd) == file.count - (jsonEnd + 8) else { throw Failure.invalidModel }
        document = try JSONDecoder().decode(Document.self, from: file.subdata(in: 20..<jsonEnd))
        binary = file.subdata(in: (jsonEnd + 8)..<file.count)
    }

    func neutralBounds(mesh: Int) throws -> (SIMD3<Float>, SIMD3<Float>) {
        guard let primitive = document.meshes.at(mesh)?.primitives.first,
              let position = primitive.attributes["POSITION"],
              let accessor = document.accessors.at(position),
              let lower = accessor.min, lower.count == 3,
              let upper = accessor.max, upper.count == 3 else { throw Failure.invalidModel }
        return (SIMD3(lower[0], lower[1], lower[2]), SIMD3(upper[0], upper[1], upper[2]))
    }

    func makeNode(mesh: Int) throws -> SCNNode {
        guard let mesh = document.meshes.at(mesh), mesh.primitives.count == 1,
              let primitive = mesh.primitives.first,
              let material = document.materials.at(primitive.material),
              let index = document.accessors.at(primitive.indices),
              index.type == "SCALAR", index.componentType == 5123, index.count.isMultiple(of: 3),
              let indexView = document.bufferViews.at(index.bufferView), indexView.byteStride == nil
        else { throw Failure.invalidModel }

        let indexData = try data(in: indexView, offset: index.byteOffset ?? 0, length: index.count * 2)
        let element = SCNGeometryElement(data: indexData, primitiveType: .triangles,
                                         primitiveCount: index.count / 3, bytesPerIndex: 2)
        var sources = try self.sources(primitive.attributes)
        sources.append(try source(primitive.attributes["TEXCOORD_0"], semantic: .texcoord, components: 2))
        let geometry = SCNGeometry(sources: sources, elements: [element])
        geometry.materials = [try makeMaterial(material)]
        let node = SCNNode(geometry: geometry)
        if let targets = primitive.targets {
            guard targets.count == 10 else { throw Failure.invalidModel }
            let morpher = SCNMorpher()
            morpher.calculationMode = .additive
            morpher.targets = try targets.map { SCNGeometry(sources: try self.sources($0), elements: [element]) }
            node.morpher = morpher
        }
        return node
    }

    private func sources(_ attributes: [String: Int]) throws -> [SCNGeometrySource] {
        try [
            source(attributes["POSITION"], semantic: .vertex, components: 3),
            source(attributes["NORMAL"], semantic: .normal, components: 3)
        ]
    }

    private func source(_ number: Int?, semantic: SCNGeometrySource.Semantic, components: Int) throws -> SCNGeometrySource {
        guard let number, let accessor = document.accessors.at(number),
              let view = document.bufferViews.at(accessor.bufferView), accessor.componentType == 5126,
              accessor.type == "VEC\(components)", accessor.count > 0 else { throw Failure.invalidModel }
        let stride = view.byteStride ?? (components * 4)
        let length = (accessor.count - 1) * stride + components * 4
        return SCNGeometrySource(data: try data(in: view, offset: accessor.byteOffset ?? 0, length: length),
                                 semantic: semantic, vectorCount: accessor.count, usesFloatComponents: true,
                                 componentsPerVector: components, bytesPerComponent: 4, dataOffset: 0, dataStride: stride)
    }

    private func makeMaterial(_ source: Document.Material) throws -> SCNMaterial {
        let material = SCNMaterial()
        // The phone textures already include the browser portrait's lighting and color grading.
        material.lightingModel = .constant
        material.diffuse.contents = try image(source.pbrMetallicRoughness.baseColorTexture)
        return material
    }

    private func image(_ reference: Document.TextureReference) throws -> UIImage {
        guard let texture = document.textures.at(reference.index),
              let image = document.images.at(texture.source),
              let view = document.bufferViews.at(image.bufferView),
              let decoded = UIImage(data: try data(in: view, offset: 0, length: view.byteLength))
        else { throw Failure.invalidModel }
        return decoded
    }

    private func data(in view: Document.BufferView, offset: Int, length: Int) throws -> Data {
        let start = (view.byteOffset ?? 0) + offset
        guard start >= 0, offset >= 0, length >= 0, length <= view.byteLength - offset,
              length <= binary.count - start else { throw Failure.invalidModel }
        return binary.subdata(in: start..<(start + length))
    }
}

private extension Array {
    func at(_ index: Int) -> Element? { indices.contains(index) ? self[index] : nil }
}
