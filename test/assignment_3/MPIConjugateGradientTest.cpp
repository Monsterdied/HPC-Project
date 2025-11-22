/**
 * @file MPIConjugateGradientTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "assignment_3/conjugate_gradient/MPIConjugateGradient.h"
#include "assignment_3/conjugate_gradient/ConjugateGradient.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using ::testing::DoubleNear;
using ::testing::Pointwise;

/**
 * @brief Test case to compare the grids of ConjugateGradient and MPIConjugateGradient implementations.
 *
 * This test initializes both solvers with identical parameters, runs both solvers,
 * and then compares their resulting grids to ensure that they produce similar results.
 */
TEST(ConjugateGradientComparisonTest, CompareGrids) {
    // Define parameters for the test.
    constexpr double meshWidth = 0.125;   ///< Width of the mesh.
    constexpr size_t maxIterations = 100; ///< Maximum number of iterations.
    constexpr double epsilon = 1e-4;      ///< Convergence criteria.

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); ///< Gets the rank of the current MPI process.
    MPI_Comm_size(MPI_COMM_WORLD, &size); ///< Gets the total number of MPI processes.

    // Create instances of both solvers.
    ConjugateGradient sequentialSolver(meshWidth, maxIterations, epsilon); ///< Sequential ConjugateGradient solver.
    MPIConjugateGradient mpiSolver(meshWidth, maxIterations, epsilon, 3, 3);     ///< Parallel MPIConjugateGradient solver.

    if (rank == 0) {
        sequentialSolver.initialize();
        // Prior to running, ensure the initial grids are similar on rank 0.
        ASSERT_THAT(sequentialSolver.getGrid(), Pointwise(DoubleNear(1e-5), mpiSolver.getGrid()));
        // Run the sequential solver on rank 0.
        sequentialSolver.run();
    }

    // Run the MPI solver on all ranks.
    mpiSolver.run();

    if (rank == 0) {
        // After running, compare the final grids on rank 0.
        ASSERT_THAT(sequentialSolver.getGrid(), Pointwise(DoubleNear(1e-5), mpiSolver.getGrid()));
    }
}
