/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 01.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "PowerIteration.h"
#include "SYCLPowerIteration.h"
#include "benchmark/benchmark.h"

template <PowerIterationType PowerIteration>
void benchmarkPowerIteration(benchmark::State &state) {
    constexpr static unsigned int SEED = 42;
    constexpr static size_t MAX_ITERATIONS = 1000;
    const size_t size = state.range(0);

    for (auto _ : state) {
        PowerIteration algorithm{size, SEED};
        const auto start = std::chrono::high_resolution_clock::now();

        auto result = algorithm(MAX_ITERATIONS);
        benchmark::DoNotOptimize(result);

        const auto end = std::chrono::high_resolution_clock::now();
        const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        state.SetIterationTime(elapsed_seconds.count());
    }
    state.SetComplexityN(static_cast<long long>(size));
}

BENCHMARK(benchmarkPowerIteration<PowerIteration>)
    ->Name("PowerIteration-Classic")
    ->RangeMultiplier(2)
    ->Range(16, 2048)
    ->Complexity();

BENCHMARK(benchmarkPowerIteration<SYCLPowerIteration>)
    ->Name("SYCLPowerIteration-Classic")
    ->RangeMultiplier(2)
    ->Range(16, 2048)
    ->Complexity();