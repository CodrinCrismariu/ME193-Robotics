// Keep Niantic's decoder, extension handling and coordinate transforms on both sides.
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#include "load-spz.h"

namespace fs = std::filesystem;

int main(int argc, char **argv) {
    if (argc != 4 || (std::string(argv[1]) != "decode" && std::string(argv[1]) != "encode")) {
        std::cerr << "Usage: instructor_splats decode input.spz new.ply | encode input.ply new.spz\n";
        return 2;
    }

    const bool decode = std::string(argv[1]) == "decode";
    const fs::path input(argv[2]), output(argv[3]);
    fs::path temporary;
    try {
        if (!fs::is_regular_file(input) || fs::exists(output))
            throw std::runtime_error("Supply an existing input and a new output filename.");
        spz::UnpackOptions unpack;
        unpack.to = spz::CoordinateSystem::RUB;
        unpack.customAttributes = std::nullopt;
        auto cloud = decode ? spz::loadSpz(input.string(), unpack)
                            : spz::loadSplatFromPly(input.string(), unpack);
        if (cloud.numPoints <= 0)
            throw std::runtime_error("Niantic decoded no Gaussians. Check the source and reader diagnostics.");

        spz::PackOptions pack;
        pack.from = spz::CoordinateSystem::RUB;
        pack.version = 4;
        auto sequence = std::chrono::steady_clock::now().time_since_epoch().count();
        temporary = output.string() + ".partial-" + std::to_string(sequence);
        const bool saved = decode ? spz::saveSplatToPly(cloud, pack, temporary.string())
                                  : spz::saveSpz(cloud, pack, temporary.string());
        if (!saved || !fs::is_regular_file(temporary) || fs::file_size(temporary) == 0)
            throw std::runtime_error("Writing the converted file failed.");
        fs::rename(temporary, output);
        std::cout << cloud.numPoints << " Gaussians, SH degree " << cloud.shDegree
                  << ", antialiased=" << cloud.antialiased << ", decoded extension records="
                  << cloud.extensions.size() << ", " << (decode ? "PLY coordinates=RDF" : "SPZ version=4") << "\n";
    } catch (const std::exception& error) {
        if (!temporary.empty()) {
            std::error_code cleanup_error;
            fs::remove(temporary, cleanup_error);
        }
        std::cerr << error.what() << "\n";
        return 1;
    }
}
