/**
 * @file MPIConjugateGradient.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "MPIConjugateGradient.h"

MPIConjugateGradient::MPIConjugateGradient(const double meshWidth, const size_t maxIterations, const double epsilon, const int ndims, const int dims)
    : _meshWidth{meshWidth},
      _maxIterations{maxIterations},
      _epsilon{epsilon},
      _gridPoints1D{static_cast<std::size_t>(1.0 / meshWidth) + 1},
      _grid{this->init_grid()},
      _b(_gridPoints1D * _gridPoints1D, 0.0),
      _rank{0},
      _size{0} {
    MPI_Comm_size(MPI_COMM_WORLD, &_size);

    int dim_array[ndims] = {dims};
    int periods[ndims] = {false};
    MPI_Cart_create(MPI_COMM_WORLD, ndims, dim_array, periods, false, &_vcomm);
    MPI_Comm_rank(_vcomm, &_rank);
    MPI_Cart_coords(_vcomm, _rank, ndims, _coords);

    _yPatchStart = _coords[0] * (_gridPoints1D / dims);
    _yPatchEnd = (_coords[0] + 1) * (_gridPoints1D / dims);
    _xPatchStart = _coords[1] * (_gridPoints1D / dims);
    _xPatchEnd = (_coords[1] + 1) * (_gridPoints1D / dims);
    _yInnerStart = std::max(_yPatchStart, 1); 
    _yInnerEnd = std::min(_yPatchEnd, _gridPoints1D - 1);
    _xInnerStart = std::max(_xPatchStart, 1);
    _xInnerEnd = std::min(_xPatchEnd, _gridPoints1D - 1);
    
    if (_rank == 0) {
        LOG_DEBUG("Grid points per dimension: {}", _gridPoints1D);
        LOG_DEBUG("Process grid: {}x{}", dims[0], dims[1]);
    }
}

void MPIConjugateGradient::solve() {
    if (_rank == 0) {
        LOG_TRACE("Starting grid:\n {}", hpc::common::to_string(_grid, _gridPoints1D));
        LOG_TRACE("Starting b: {}", hpc::common::to_string(_b));
    }

    const double epsilon2 = _epsilon * _epsilon;

    vector_type q(_grid);
    vector_type r(_grid);
    vector_type d(_grid);
    const vector_type b_save(_b);

    double delta_0 = 0.0;
    double delta_old = 0.0;
    double delta_new = 0.0;
    double beta = 0.0;
    double a = 0.0;
    double residuum = 0.0;

    product(d, _grid);
    scaleAdd(_b, d, -1.0);
    copy(r, _b);
    copy(d, r);

    delta_new = dotProduct(r, r);
    delta_0 = delta_new * epsilon2;
    residuum = (delta_0 / epsilon2);

    if (_rank == 0) {
        LOG_INFO("Starting norm of residuum:     {}", delta_0 / epsilon2);
        LOG_INFO("Target norm:                   {}", delta_0);
    }

    size_t i = 0;
    for (; i < _maxIterations && (delta_new > delta_0); ++i) {
        product(q, d);
        a = delta_new / dotProduct(d, q);

        scaleAdd(_grid, d, a);

        if (i % 50 == 0) {
            copy(_b, b_save);
            product(q, _grid);
            scaleAdd(_b, q, -1.0);
            copy(r, _b);
        } else {
            scaleAdd(r, q, -a);
        }

        delta_old = delta_new;
        delta_new = dotProduct(r, r);
        beta = delta_new / delta_old;

        scale(d, beta);
        scaleAdd(d, r, 1.0);

        residuum = delta_new;
        if (_rank == 0) {
            LOG_DEBUG("Iteration: {}, Delta: {}", i, delta_new);
        }
    }

    if (_rank == 0) {
        LOG_TRACE("Final Grid:\n: {}", hpc::common::to_string(_grid, _gridPoints1D));
        LOG_TRACE("Final b:       {}", hpc::common::to_string(_b));
        LOG_INFO("Number of iterations:          {} (max. {} )", i, _maxIterations);
        LOG_INFO("Final norm of residuum:        {}", delta_new);
    }
}
