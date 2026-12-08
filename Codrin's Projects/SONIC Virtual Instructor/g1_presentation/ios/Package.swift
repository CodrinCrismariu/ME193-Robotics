// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "Professor",
    platforms: [.iOS(.v26)],
    products: [.library(name: "Professor", targets: ["Professor"])],
    targets: [
        .target(name: "Professor", path: "Professor", exclude: ["Info.plist"], resources: [.process("Resources")])
    ]
)
