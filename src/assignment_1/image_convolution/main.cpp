/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include <exception>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include "argparse/argparse.hpp"
#include "common/Logger.h"

#include "GaussianFilter.h"
#include "Graphics.h"
#include "Image.h"
#include "Kernels.h"

int main(int argc, char *argv[]) {
    // Set up the CLI parser by defining arguments, defaults, and help texts.
    argparse::ArgumentParser parser("convolution");
    parser.add_argument("-i", "--input").default_value("input.bmp").help("Path to an input image");
    parser.add_argument("-t", "--threshold").default_value(0.25f).help("Chrome keying sensitivity").scan<'g', float>();
    parser.add_argument("-w", "--width").default_value(5u).help("Width of gaussian filter").scan<'u', unsigned int>();
    parser.add_argument("-h", "--height").default_value(5u).help("Height of gaussian filter").scan<'u', unsigned int>();
    parser.add_argument("-r", "--repeats")
        .default_value(100u)
        .help("Number of repeats to measure performance")
        .scan<'u', unsigned>();
    parser.add_argument("-m", "--mode")
        .default_value("default")
        .choices("default", "simd", "asm")
        .help("Select a Compute Kernel (Allowed options: default, simd, asm)");
    parser.add_description("This project demonstrates two commonly used multimedia algorithms: "
                           "chroma-keying and 2D convolution. Although both implementations are naive, "
                           "the focus of the project is on performance engineering. "
                           "Specifically, the use of SIMD extensions to accelerate runtime.\n"
                           "The program targets the x86 architecture with AVX2 support "
                           "and utilizes both intrinsics and OpenMP.");

    // Safely parse the input and print the most important status.
    try {
        parser.parse_args(argc, argv);
        LOG_INFO("Selected Parameters:");
        LOG_INFO("Input image: {}", parser.get<std::string>("input"));
        LOG_INFO("Chrome-keying threshold: {}", parser.get<float>("threshold"));
        LOG_INFO("Kernel width: {}", parser.get<unsigned int>("width"));
        LOG_INFO("Kernel height: {}", parser.get<unsigned int>("height"));
        LOG_INFO("Num repeats: {}", parser.get<unsigned int>("repeats"));
        LOG_INFO("Mode: {}", parser.get<std::string>("mode"));
    } catch (const std::exception &err) {
        LOG_ERROR(err.what());
        std::cerr << parser << std::endl;
        return -1;
    }

    try {
        // Create Filter
        const GaussianFilter filter{parser.get<unsigned int>("width"), parser.get<unsigned int>("height")};

        // Load Image and show (if compiled)
        ImageRGB image =
            ImageRGB::fromBMP(parser.get<std::string>("input"), filter.get_half_width(), filter.get_half_height());
        Graphics *graphics = Graphics::init_graphics(argc, argv);
        graphics->display_window(image);
        ImageRGB output(image);

        // Execute Kernel
        const auto mode = parser.get<std::string>("mode");
        conv::KERNEL_REGISTRY.at(mode)(image, filter, output, parser.get<unsigned int>("repeats"));

        // Show output (if compiled)
        graphics->display_window(output);
        graphics->finish_graphics();
    } catch (const std::exception &e) {
        LOG_ERROR(e.what());
        return -1;
    }
    return 0;
}
