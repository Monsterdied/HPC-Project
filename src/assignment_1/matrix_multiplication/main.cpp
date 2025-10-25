/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <chrono>
#include "benchmark/benchmark.h"

#include "AVXMatrixMultiplication.h"
#include "common/MatrixMultiplication.h"
#include <likwid.h>

/**
 * @brief Benchmarks matrix multiplication for a given MatrixMultiplicationType.
 *
 * This function template benchmarks matrix multiplication by measuring the
 * time it takes to perform the operation on matrices of different sizes.
 *
 * @tparam MatrixMultiplicationType The type of matrix multiplication to benchmark.
 * @param state The benchmarking state, which includes information about the current
 *              range of values being tested. Required by Google Benchmark.
 */
template <class MatrixMultiplicationType>
void benchmarkMatMul(benchmark::State &state) {
    constexpr static unsigned int SEED = 42;
    const int size = state.range(0);
    MatrixMultiplicationType matMul{size, SEED};
    LIKWID_MARKER_INIT;
    LIKWID_MARKER_THREADINIT;
    LIKWID_MARKER_REGISTER("MatMul");

    for (auto _ : state) {
        const auto start = std::chrono::high_resolution_clock::now();
        LIKWID_MARKER_START("MatMul");
        auto result = matMul();
        benchmark::DoNotOptimize(result);
        LIKWID_MARKER_STOP("MatMul");

        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        // This time is actually only used if you set -->UseManualTime() on the benchmark
        state.SetIterationTime(elapsed_seconds.count());
    }
    LIKWID_MARKER_CLOSE;
    state.SetComplexityN(static_cast<long long>(size));
}

/**
 * @brief Registers the benchmark for standard matrix multiplication using double precision.
 *
 * Benchmarks a non-SIMD matrix multiplication with double precision floating-point numbers
 * and various matrix sizes ranging from 16 to 1024, increasing by a multiplier of 2.
 */
BENCHMARK(benchmarkMatMul<MatrixMultiplication<double>>)
    ->Name("MatMul-Double")
    ->RangeMultiplier(2)
    ->Range(16, 1024)
    ->Complexity();

/**
 * @brief Registers the benchmark for SIMD-optimized matrix multiplication using double precision.
 *
 * Benchmarks a SIMD-optimized matrix multiplication with double precision floating-point numbers
 * and various matrix sizes ranging from 16 to 1024, increasing by a multiplier of 2.
 *
 * @note Minimal allowed size: 8 --> 8x4 matrix (as 8x4 minimally required by the SIMD Double Kernel)
 */
BENCHMARK(benchmarkMatMul<AVXMatrixMultiplication<double>>)
    ->Name("AVXMatMul-Double")
    ->RangeMultiplier(2)
    ->Range(16, 1024)
    ->Complexity();

/**
 * @brief Registers the benchmark for SIMD-optimized matrix multiplication using double precision.
 *
 * Benchmarks a SIMD-optimized matrix multiplication with double precision floating-point numbers
 * and various matrix sizes ranging from 16 to 1024, increasing by a multiplier of 2.
 *
 * @note Minimal allowed size: 16 --> 16x8 matrix (as 8x8 minimally required by the SIMD Float Kernel)
 */
BENCHMARK(benchmarkMatMul<AVXMatrixMultiplication<float>>)
    ->Name("AVXMatMul-Float")
    ->RangeMultiplier(2)
    ->Range(16, 1024)
    ->Complexity();
