/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <chrono>
#include <memory>

#include "SYCLGEMMMatrixMultiplication.h"
#include "SYCLGEPPMatrixMultiplication.h"
#include "SYCLGEBPMatrixMultiplication.h"
#include "benchmark/benchmark.h"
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
    matMul = std::make_unique<MatrixMultiplicationType>(size, SEED);

    for (auto _ : state) {
        const auto start = std::chrono::high_resolution_clock::now();

        //auto result = (*matMul)();
        //benchmark::DoNotOptimize(result);
        matMul->compute_only();

        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        state.SetIterationTime(elapsed_seconds.count());
    }

    double flops = 2.0 * size * size * size;

    state.counters["GFLOPS"] = benchmark::Counter(flops / 1.0e9, benchmark::Counter::kIsIterationInvariantRate);

    state.SetComplexityN(static_cast<long long>(size));
}

/*BENCHMARK(benchmarkMatMul<MatrixMultiplication<double>>)
    ->Name("MatMul-Classic")
    ->Iterations(10)
    ->Unit(benchmark::kMillisecond)
    ->Arg(1024)
    ->Complexity();*/

BENCHMARK(benchmarkMatMul<SYCLGEMMMatrixMultiplication>)
    ->Name("MatMul-SYCL-GEMM")
    ->Iterations(10)
    ->Unit(benchmark::kMillisecond)
    ->RangeMultiplier(2)
    ->Range(128, 4096 * 4)
    ->Complexity();

BENCHMARK(benchmarkMatMul<SYCLGEPPMatrixMultiplication>)
    ->Name("MatMul-SYCL-GEPP")
    ->Iterations(10)
    ->Unit(benchmark::kMillisecond)
    -->RangeMultiplier(2)
    ->Range(128, 4096 * 4)
    ->Complexity();

BENCHMARK(benchmarkMatMul<SYCLGEBPMatrixMultiplication>)
    ->Name("MatMul-SYCL-GEBP")
    ->Iterations(10)
    ->Unit(benchmark::kMillisecond)
    -->RangeMultiplier(2)
    ->Range(128, 4096 * 4)
    ->Complexity();