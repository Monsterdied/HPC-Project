/**
 * @file MPITestMain.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 24.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "gtest/gtest.h"
#include "mpi.h"

int main(int argc, char *argv[]) {
    int result{0};

    testing::InitGoogleTest(&argc, argv);
    MPI_Init(&argc, &argv);
    result = RUN_ALL_TESTS();
    MPI_Finalize();

    return result;
}