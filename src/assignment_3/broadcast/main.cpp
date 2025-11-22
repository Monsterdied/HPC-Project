/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <numeric>
#include "AbstractBroadcast.h"
#include "LinearBroadcast.h"
#include "TreeBroadcast.h"
#include "MPIBroadcast.h"
#include "ONBroadcast.h"
#include "common/Logger.h"
#include "mpi.h"

/**
 * @brief Benchmarks a broadcast algorithm over a number of repetitions.
 *
 * The function initializes a vector of data and measures the time taken to
 * broadcast this data across the MPI processes over a number of repetitions.
 *
 * @tparam Broadcast The type of broadcast algorithm (must inherit from AbstractBroadcast).
 * @param repetitions The number of times to repeat the broadcast operation.
 * @param rank The rank of the current MPI process.
 * @return The average time taken for the broadcast operation.
 */
template <BroadcastType Broadcast>
double benchmarkBroadcast(int repetitions, int rank) {
    constexpr size_t size{1024 * 1024 * 16};
    std::vector<double> data(size, 0.0);
    std::vector<double> measurements{};
    measurements.reserve(repetitions);
    if (rank == 0) {
        std::iota(data.begin(), data.end(), 0.0);
    }

    for (int i = 0; i < repetitions; ++i) {
        Broadcast broadcast{};
        MPI_Barrier(MPI_COMM_WORLD);
        const double timeStart = MPI_Wtime();
        broadcast.execute(data);
        MPI_Barrier(MPI_COMM_WORLD);
        const double elapsedTime = MPI_Wtime() - timeStart;
        measurements.push_back(elapsedTime);
    }
    return std::accumulate(measurements.begin(), measurements.end(), 0.0) / repetitions;
}

/**
 * @brief Main function to benchmark Linear and Tree broadcast algorithms.
 *
 * Initializes MPI, determines the rank and size of the communicator, and benchmarks
 * the LinearBroadcast and TreeBroadcast algorithms. Logs the average time taken for
 * each broadcast method.
 *
 * @param argc The number of command-line arguments.
 * @param argv The command-line arguments.
 * @return Return code (0 for success).
 */
int main(int argc, char *argv[]) {
    constexpr int REPETITIONS{10};
    MPI_Init(&argc, &argv);
    int rank;
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    const double linearBcast = benchmarkBroadcast<LinearBroadcast>(REPETITIONS, rank);
    if (rank == 0) {
        LOG_INFO("Broadcasting with Linear Broadcast,\tAverage Time {0:.8f}\t[s]", linearBcast);
    }

    const double treeBcast = benchmarkBroadcast<TreeBroadcast>(REPETITIONS, rank);
    if (rank == 0) {
        LOG_INFO("Broadcasting with Tree Broadcast,\tAverage Time {0:.8f}\t[s]", treeBcast);
    }

    const double onBcast = benchmarkBroadcast<ONBroadcast>(REPETITIONS, rank);
    if (rank == 0) {
        LOG_INFO("Broadcasting with ON Broadcast,\tAverage Time {0:.8f}\t[s]", onBcast);
    }

    const double mpiBcast = benchmarkBroadcast<MPIBroadcast>(REPETITIONS, rank);
    if (rank == 0) {
        LOG_INFO("Broadcasting with MPI Broadcast,\tAverage Time {0:.8f}\t[s]", mpiBcast);
    }

    MPI_Finalize();
    return 0;
}
