/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <chrono>
#include <memory>

#include "benchmark/benchmark.h"

#include "OMPLoopAVXMatrixMultiplication.h"
#include "OMPMatrixMultiplication.h"
#include "OMPTaskAVXMatrixMultiplication.h"
#include "common/MatrixMultiplication.h"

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
    const size_t size = state.range(0);
    std::unique_ptr<MatrixMultiplicationType> matMul{nullptr};
    if constexpr (std::is_same_v<MatrixMultiplicationType, MatrixMultiplication<double>> ||
                  std::is_same_v<MatrixMultiplicationType, OMPMatrixMultiplication>) {
        matMul = std::make_unique<MatrixMultiplicationType>(size, SEED);
    } else {
        // TODO: Adapt these parameters according to your machine (TRY OUT! - There is no single solution)
        matMul = std::make_unique<MatrixMultiplicationType>(size, 688, 192, size, state.range(1), state.range(2), SEED);
    }

    for (auto _ : state) {
        const auto start = std::chrono::high_resolution_clock::now();

        auto result = (*matMul)();
        benchmark::DoNotOptimize(result);

        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        // This time is actually only used if you set -->UseManualTime() on the benchmark
        state.SetIterationTime(elapsed_seconds.count());
    }
    state.SetComplexityN(static_cast<long long>(size));
}

/**
 * Benchmarks a non-SIMD OpenMP matrix multiplication with double precision floating-point numbers
 * and a matrix size of 4096x4096
 * @note This takes a lot longer!
 */
BENCHMARK(benchmarkMatMul<OMPMatrixMultiplication>)
    ->Name("OMP-MatMul-Double")
    ->Iterations(10)
    ->Unit(benchmark::kMillisecond)
    ->Arg(4096)
    ->Complexity();

/**
 * Registers the benchmark for SIMD-optimized OpenMP loop matrix multiplication using double precision
 * and a matrix size of 4096x4096
 *
 * @note Adapt the concrete instance parameters above to YOUR machine!
 */
BENCHMARK(benchmarkMatMul<OMPLoopAVXMatrixMultiplication>)
    ->Name("OMP-Loop-AVX-MatMul-Double")
    ->Iterations(15)
    ->Unit(benchmark::kMillisecond)
    ->Args({4096, 56/1, 1})
    ->Args({4096, 56/2, 2})
    ->Args({4096, 56/4, 4})
    ->Args({4096, 56/7, 7})
    ->Args({4096, 56/8, 8})
    ->Args({4096, 56/14, 14})
    ->Args({4096, 56/28, 28})
    ->Args({4096*2, 56/1, 1})
    ->Args({4096*2, 56/2, 2})
    ->Args({4096*2, 56/4, 4})
    ->Args({4096*2, 56/7, 7})
    ->Args({4096*2, 56/8, 8})
    ->Args({4096*2, 56/14, 14})
    ->Args({4096*2, 56/28, 28})
    ->Args({4096*4, 56/1, 1})
    ->Args({4096*4, 56/2, 2})
    ->Args({4096*4, 56/4, 4})
    ->Args({4096*4, 56/7, 7})
    ->Args({4096*4, 56/8, 8})
    ->Args({4096*4, 56/14, 14})
    ->Args({4096*4, 56/28, 28})
    ->Args({4096*8, 56/1, 1})
    ->Args({4096*8, 56/2, 2})
    ->Args({4096*8, 56/4, 4})
    ->Args({4096*8, 56/7, 7})
    ->Args({4096*8, 56/8, 8})
    ->Args({4096*8, 56/14, 14})
    ->Args({4096*8, 56/28, 28})
    ->Complexity();

/**
 * Registers the benchmark for SIMD-optimized OpenMP loop matrix multiplication using double precision
 * and a matrix size of 4096x4096
 *
 * @note Adapt the concrete instance parameters above to YOUR machine!
 */
BENCHMARK(benchmarkMatMul<OMPTaskAVXMatrixMultiplication>)
    ->Name("OMP-Task-AVX-MatMul-Double")
    ->Iterations(15)
    ->Unit(benchmark::kMillisecond)
    ->ArgsProduct({
        { 4096, 4096*2, 4096*4, 4096*8 }, // Matrix sizes

        {64},
        
        // List 3 (for state.range(2)): CUTOFF_SIZE
        // Generates: {16, 32, 64}
        {2}
    })
    ->Complexity();
