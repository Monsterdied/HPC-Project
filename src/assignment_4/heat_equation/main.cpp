/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <array>
#include <chrono>
#include "SYCL/sycl.hpp"
#include "argparse/argparse.hpp"
#include "common/AlignedAllocator.h"
#include "common/ContainerUtility.h"
#include "common/Logger.h"

#include "benchmark/benchmark.h"

#include "Definitions.h"
#include "Strategies.h"

void printTemperatureData(const std::unique_ptr<hpc::heat::Strategy> &heatSimulation) {
    const auto [avg, min, max, mean] = heatSimulation->getTemperatureData();
    LOG_INFO("Average value:   {}", avg);
    LOG_INFO("Min value:       {}", min);
    LOG_INFO("Max value:       {}", max);
    LOG_INFO("Mean deviation:  {}", mean);
}

int main(const int argc, const char *argv[]) {
    using namespace hpc::heat;
    // Set up argparse for command line argument parsing
    argparse::ArgumentParser parser("heat");
    parser.add_description("This program computes the diffusion of heat within a 2-Dimensions homogeneous material "
                           "defined by its thermal diffusivity");

    // Define the expected arguments
    parser.add_argument("cells").scan<'u', unsigned int>().help("Number of cells");
    parser.add_argument("-m", "--mode")
        .choices("open-mp", "sycl-naive", "sycl-optimized", "sycl-optimized-float")
        .default_value("open-mp")
        .help("Chose the Computation Backend. Either the OpenMP base version or a naive/ optimized SYCL Kernel");
    parser.add_argument("-p", "--print").flag().help("Prints the computed solution to VTK files");
    parser.add_group("Advanced options");
    parser.add_argument("--t_end").scan<'g', double>().default_value(DEFAULT_T_END).help("End time of the simulation");
    parser.add_argument("--plot_dt").scan<'g', double>().default_value(DEFAULT_DT).help("Time interval for plotting");
    parser.add_argument("--diffusivity").scan<'g', double>().default_value(DEFAULT_DIFFUSIVITY).help("Thermal diffusivity of the material");
    parser.add_argument("--domain_size")
        .nargs(2)
        .scan<'g', double>()
        .help("Domain size in the x and y dimensions")
        .default_value(std::vector{DEFAULT_DOMAIN_SIZE[0], DEFAULT_DOMAIN_SIZE[1]});
    parser.add_argument("--domain_offset")
        .nargs(2)
        .scan<'g', double>()
        .help("Domain offset in the x and y dimensions")
        .default_value(std::vector{DEFAULT_DOMAIN_OFFSET[0], DEFAULT_DOMAIN_OFFSET[1]});

    try {
        // Parse the command line arguments
        parser.parse_args(argc, argv);
        const unsigned int cells = parser.get<unsigned int>("cells");
        const MODE mode = parse_mode(parser.get<std::string>("mode"));
        const double tEnd = parser.get<double>("t_end");
        const double plotDt = parser.get<double>("plot_dt");
        const double diffusivity = parser.get<double>("diffusivity");
        const auto domain_size_vec = parser.get<std::vector<double>>("domain_size");
        const std::array<double, 2> domainSize = {domain_size_vec[0], domain_size_vec[1]};
        const auto domain_offset_vec = parser.get<std::vector<double>>("domain_offset");
        const std::array<double, 2> domainOffset = {domain_offset_vec[0], domain_offset_vec[1]};
        const bool printVtk = parser.get<bool>("print");

        const sycl::queue queue{sycl::default_selector{}};

        // Log input parameters
        LOG_INFO("INPUT PARAMETERS");
        LOG_INFO("Number of Cells: {}", cells);
        LOG_INFO("Compute Mode:    {}", to_string(mode));
        LOG_INFO("SYCL Device:     {}", queue.get_device().get_info<sycl::info::device::name>().c_str());
        LOG_INFO("End Time:        {}", tEnd);
        LOG_INFO("Plot Delta Time: {}", plotDt);
        LOG_INFO("Diffusivity:     {}", diffusivity);
        LOG_INFO("Domain Size:     {}", hpc::common::to_string(domainSize));
        LOG_INFO("Domain Offset:   {}", hpc::common::to_string(domainOffset));
        LOG_INFO("Print VTK Files: {}", printVtk ? "YES" : "NO");

        const auto heatSimulation =
            make_strategy(mode, cells, domainSize, domainOffset, diffusivity, tEnd, plotDt, printVtk);
        heatSimulation->initialize();

        LOG_INFO("Initial Temperature Data");
        printTemperatureData(heatSimulation);

        const double executionTime = heatSimulation->run();
        LOG_INFO("Total execution time {}", executionTime);

        LOG_INFO("Final Temperature Data");
        printTemperatureData(heatSimulation);
    } catch (const std::exception &e) {
        LOG_ERROR("{}", e.what());
        std::cerr << parser << std::endl;
        return -1;
    }
    return 0;
}

// template <class StrategyType>
// void benchmarkHeat(benchmark::State &state){
//     const size_t size = state.range(0);
//     const sycl::queue queue{sycl::default_selector{}};
//
//     // std::unique_ptr<StrategyType> heatSimulation{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
//     std::unique_ptr<StrategyType> heatSimulation = std::make_unique<StrategyType>(
//             size, std::array<double, 2>{1.0, 1.0}, std::array<double, 2>{-0.5, -0.5}, 0.1, 1.0, 0.1, false);
//
//     for (auto _ : state) {
//         heatSimulation->initialize();
//         const auto start = std::chrono::high_resolution_clock::now();
//
//         heatSimulation->run();
//
//         const auto end = std::chrono::high_resolution_clock::now();
//         const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
//         state.SetIterationTime(elapsed_seconds.count());
//     }
// }
//
// BENCHMARK(benchmarkHeat<hpc::heat::OpenMPStrategy>)
//     ->Name("Heat-OpenMP")
//     ->Unit(benchmark::kMillisecond)
//     ->RangeMultiplier(2)
//     ->Range(2, 256);
//
// // BENCHMARK(benchmarkHeat<hpc::heat::NaivSYCLStrategy>)
// //     ->Name("Heat-Sycl-Naive")
// //     ->Unit(benchmark::kMillisecond)
// //     ->RangeMultiplier(2)
// //     ->Range(2, 128);
//
// BENCHMARK(benchmarkHeat<hpc::heat::OptimizedSYCLStrategy>)
//     ->Name("Heat-Sycl-Optimized")
//     ->Unit(benchmark::kMillisecond)
//     ->RangeMultiplier(2)
//     ->Range(2, 256);
