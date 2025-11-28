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
#include <iostream>
#include <stdint.h>
#include <cmath>

/**
 * @brief Benchmark function for measuring the performance of parallel computation of π (pi).
 *
 * This benchmark runs the hpc::parallel::pi() function multiple times and measures its
 * performance using the Google Benchmark library.
 * This is an OpenMP manual reduction of a numerical integration.
 * For sufficient workload, it should be faster than the serial implementation.
 */
void benchmark_HPC_Parallel_Critical(benchmark::State &state) {
    const int64_t precision = state.range(0);
    hpc::n = std::pow(10, precision);
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::parallel::atanCritical);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Parallel_Critical)
  ->Name("Pi-ParallelCritical")
  ->DenseRange(2,11,1);

void benchmark_HPC_Parallel_Critical_Doubling(benchmark::State &state) {
    const int64_t precision = state.range(0);
    hpc::n = precision * 1e9;
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::parallel::atanCritical);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Parallel_Critical_Doubling)
  ->Name("Pi-ParallelCriticalDoubling")
  ->DenseRange(4,64,4);

/**
 * @brief Benchmark function for measuring the performance of parallel computation of π (pi).
 *
 * This benchmark runs the hpc::parallel::pi() function multiple times and measures its
 * performance using the Google Benchmark library.
 * This is an OpenMP reduction of a numerical integration.
 * For sufficient workload, it should be faster than the serial implementation.
 */
void benchmark_HPC_Parallel_Reduction(benchmark::State &state) {
    const int64_t precision = state.range(0);
    hpc::n = std::pow(10, precision);
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::parallel::atanReduction);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Parallel_Reduction)
  ->Name("Pi-ParallelReduction")
  ->DenseRange(2,11,1);

void benchmark_HPC_Parallel_Reduction_Doubling(benchmark::State &state) {
    const int64_t precision = state.range(0);
    hpc::n = precision * 1e9;
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::parallel::atanReduction);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Parallel_Reduction_Doubling)
  ->Name("Pi-ParallelReductionDoubling")
  ->DenseRange(4,64,4);

/**
 * @brief Benchmark function for measuring the performance of serial computation of π (pi).
 *
 * This benchmark runs the hpc::serial::pi() function multiple times and measures its
 * performance using the Google Benchmark library.
 * This is a serial numerical integration. It should be the slowest.
 */
void benchmark_HPC_Serial(benchmark::State &state) {
    const int64_t precision = state.range(0);
    hpc::n = std::pow(10, precision);
    for (auto _ : state) {
        auto pi = hpc::pi(hpc::serial::atan);
        benchmark::DoNotOptimize(pi);
    }
}
BENCHMARK(benchmark_HPC_Serial)
  ->Name("Pi-Serial")
  ->DenseRange(2,10,1);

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
