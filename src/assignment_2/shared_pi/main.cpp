/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <cmath>
#include "HPCMath.h"
#include "benchmark/benchmark.h"

/**
 * @brief Benchmark function for measuring the performance of parallel computation of π (pi).
 *
 * This benchmark runs the hpc::parallel::pi() function multiple times and measures its
 * performance using the Google Benchmark library.
 * This is an OpenMP manual reduction of a numerical integration.
 * For sufficient workload, it should be faster than the serial implementation.
 */
void benchmark_HPC_Parallel_Critical(benchmark::State &state) {
    const int precision = state.range(0);
    hpc::n = precision;
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::parallel::atanCritical);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Parallel_Critical)
  ->Name("Pi-ParallelCritical")
  ->RangeMultiplier(10)
  ->Range(1e2, 1e10);

/**
 * @brief Benchmark function for measuring the performance of parallel computation of π (pi).
 *
 * This benchmark runs the hpc::parallel::pi() function multiple times and measures its
 * performance using the Google Benchmark library.
 * This is an OpenMP reduction of a numerical integration.
 * For sufficient workload, it should be faster than the serial implementation.
 */
void benchmark_HPC_Parallel_Reduction(benchmark::State &state) {
    const int precision = state.range(0);
    hpc::n = precision;
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::parallel::atanReduction);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Parallel_Reduction)
  ->Name("Pi-ParallelReduction")
  ->RangeMultiplier(10)
  ->Range(1e2, 1e10);

/**
 * @brief Benchmark function for measuring the performance of serial computation of π (pi).
 *
 * This benchmark runs the hpc::serial::pi() function multiple times and measures its
 * performance using the Google Benchmark library.
 * This is a serial numerical integration. It should be the slowest.
 */
void benchmark_HPC_Serial(benchmark::State &state) {
    const int precision = state.range(0);
    hpc::n = precision;
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::serial::atan);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Serial)
  ->Name("Pi-Serial")
  ->RangeMultiplier(10)
  ->Range(1e2, 1e10);

/**
 * @brief Benchmark function for measuring the performance of standard library computation of π (pi).
 *
 * This benchmark runs the computation std::atan(1.0) * 4.0 multiple times and measures its
 * performance using the Google Benchmark library.
 *
 * @note The standard library does not require numerical integration. Should be by orders of several magnitudes faster
 * than the above two implementations.
 */
// void benchmark_Cstd(benchmark::State &state) {
//     const auto atan = [](const double x) { return std::atan(x); };
//     for (auto _ : state) {
//         double pi = hpc::pi(atan);
//         benchmark::DoNotOptimize(pi);
//     }
// }
// BENCHMARK(benchmark_Cstd);
