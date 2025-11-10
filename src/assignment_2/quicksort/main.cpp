/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 17.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <optional>
#include <random>
#include <vector>
#include "Quicksort.h"
#include "benchmark/benchmark.h"
#include "common/ContainerUtility.h"
#include "common/Logger.h"

/**
 * @brief Benchmark function for quicksort.
 *
 * This function benchmarks the performance of quicksort on a vector of random doubles.
 * It measures and reports the time taken to sort the vector. It can benchmark both
 * parallel and sequential versions of quicksort based on the Parallel template parameter.
 *
 * @tparam Parallel A boolean template parameter to select the version of quicksort.
 *                  - true: Use the parallel version of quicksort.
 *                  - false: Use the sequential version of quicksort.
 * @param state The benchmark state object, used for controlling and recording the benchmarking process.
 */
template <bool Parallel>
void benchmarkQuicksort(benchmark::State &state) {
    constexpr static unsigned int SEED = 42;
    const size_t size = state.range(0);

    for (auto _ : state) {
        // Initialize the vector with random double values for each run
        // We do not measure the timing of this operation
        auto values = hpc::common::generateUniformVector<std::vector<double>>(size, SEED);
        // Perform sorting based on the template parameter
        if constexpr (Parallel) {
            hpc::quicksort(values, 1000);
        } else {
            hpc::quicksort(values, std::nullopt);
        }
        benchmark::DoNotOptimize(values);
    }
    state.SetComplexityN(static_cast<long long>(size));
}

/**
 * @brief Register the parallel quicksort benchmark.
 *
 * This benchmark measures the performance of the parallel version of quicksort.
 * The size of the vector to be sorted ranges from 10 to 1e8, increasing by a factor of 10.
 * The time complexity is expected to be O(N log N)
 * (This way, Google Benchmark does not try to figure out the complexity)
 */
BENCHMARK(benchmarkQuicksort<true>)
    ->Name("QuickSort-Parallel")
    ->RangeMultiplier(1000)
    ->Range(10, 1e8)
    ->Complexity()
    ->Complexity(benchmark::oNLogN);

/**
 * @brief Register the sequential quicksort benchmark.
 *
 * This benchmark measures the performance of the sequential version of quicksort.
 * The size of the vector to be sorted ranges from 10 to 1e8, increasing by a factor of 10.
 * The time complexity is expected to be O(N log N).
 * (This way, Google Benchmark does not try to figure out the complexity)
 */
BENCHMARK(benchmarkQuicksort<false>)
    ->Name("QuickSort-Sequential")
    ->RangeMultiplier(10)
    ->Range(10, 1e8)
    ->Complexity(benchmark::oNLogN);