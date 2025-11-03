/**
 * @file main.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <iostream>
#include <mpi.h>
#include <omp.h>
#include <sched.h>
#include "common/Logger.h"

// TODO: Whats the MPI/ OpenMP environment configuration as specified by Task 1

int status{0};
#define LOG_MPI_ERROR                                                                                                  \
    if (status != MPI_SUCCESS) {                                                                                       \
        LOG_ERROR("MPI Error {}", status);                                                                             \
    }

int main(int argc, char *argv[]) {
    int status{0};
    int rank{-1};
    int size{-1};

    status = MPI_Init(&argc, &argv);
    LOG_MPI_ERROR;
    status = MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    LOG_MPI_ERROR;
    status = MPI_Comm_size(MPI_COMM_WORLD, &size);
    LOG_MPI_ERROR;

    int left = -1;
    if (rank > 0) {
        status = MPI_Recv(&left, 1, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        LOG_MPI_ERROR;
    }

    unsigned flag = 0;
#pragma omp parallel
    {
        int thread_id = omp_get_thread_num();
        while (thread_id != flag) {
#pragma omp flush(flag)
        }
#ifdef __linux__
        LOG_INFO("rank={}; thread={} ; cpu id={}", rank, thread_id, sched_getcpu());
#else
        LOG_WARN("rank={}; thread={}, cpu id could not be retrieved!", rank, thread_id);
#endif
        flag += 1;
    }

    if (rank < (size - 1)) {
        status = MPI_Send(&rank, 1, MPI_INT, rank + 1, 0, MPI_COMM_WORLD);
        LOG_MPI_ERROR;
    }

    status = MPI_Finalize();
    LOG_MPI_ERROR;
    return 0;
}
