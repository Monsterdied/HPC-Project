/**
 * @file MPIConjugateGradient.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <array>
#include "ConjugateGradient.h"
#include "mpi.h"

/**
 * @class MPIConjugateGradient
 * @brief Solves a linear system using the Conjugate Gradient method with MPI parallelization.
 */
class MPIConjugateGradient final : public ConjugateGradient {

public:
    MPIConjugateGradient(const double meshWidth, const size_t maxIterations, const double epsilon, const int ranks_y, const int ranks_x);
    using ConjugateGradient::ConjugateGradient;

    vector_type getGrid() const override;

    double run() override;

protected:
    /**
     * @brief Solves the linear system using the Conjugate Gradient method and aggregates the results across MPI
     * processes.
     */
    void solve() override;

private:
    MPI_Comm _vcomm;
    int _coords[2];
    int _xPatchLength;
    int _yPatchLength;
    int _ranks_x;
    int _ranks_y;

    vector_type _globalGrid;

    void exchange_boundaries(vector_type &grid);
    vector_type init_local_grid() const;
};