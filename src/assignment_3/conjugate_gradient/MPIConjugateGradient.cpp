/**
 * @file MPIConjugateGradient.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "MPIConjugateGradient.h"

MPIConjugateGradient::MPIConjugateGradient(const double meshWidth, const size_t maxIterations, const double epsilon, const int ranks_y, const int ranks_x)
    : ConjugateGradient{meshWidth, maxIterations, epsilon}, _ranks_x{ranks_x}, _ranks_y{ranks_y} {
    MPI_Comm_size(MPI_COMM_WORLD, &_size);

    int dim_array[2] = {ranks_y, ranks_x};
    int periods[2] = {false, false};
    
    MPI_Cart_create(MPI_COMM_WORLD, 2, dim_array, periods, false, &_vcomm);
    MPI_Comm_rank(_vcomm, &_rank);
    MPI_Cart_coords(_vcomm, _rank, 2, _coords);

    _yPatchLength = _gridPoints1D / _ranks_y;
    _xPatchLength = _gridPoints1D / _ranks_x;

    _yPatchStart = _coords[0] * _yPatchLength;
    _yPatchEnd = (_coords[0] + 1) * _yPatchLength;
    _xPatchStart = _coords[1] * _xPatchLength;
    _xPatchEnd = (_coords[1] + 1) * _xPatchLength;
    
    _yInnerStart = std::max(_yPatchStart, 1UL); 
    _yInnerEnd = std::min(_yPatchEnd, _gridPoints1D - 1);
    _xInnerStart = std::max(_xPatchStart, 1UL);
    _xInnerEnd = std::min(_xPatchEnd, _gridPoints1D - 1);
    //_yInnerStart = _yPatchStart + 1;
    //_yInnerEnd = _yPatchEnd - 1;
    //_xInnerStart = _xPatchStart + 1;
    //_xInnerEnd = _xPatchEnd - 1;

    _localGridPoints1D = _xPatchLength + 2;

    _yLocalPatchStart = 1;
    _yLocalPatchEnd   = _yPatchLength + 1;
    _xLocalPatchStart = 1;
    _xLocalPatchEnd   = _xPatchLength + 1;

    _xLocalInnerStart = (_xPatchStart == 0) ? 2 : 1;
    _xLocalInnerEnd   = (_xPatchEnd == _gridPoints1D) ? _xPatchLength : _xPatchLength + 1;

    _yLocalInnerStart = (_yPatchStart == 0) ? 2 : 1;
    _yLocalInnerEnd   = (_yPatchEnd == _gridPoints1D) ? _yPatchLength : _yPatchLength + 1;
    
    if (_rank == 0) {
        LOG_DEBUG("Grid points per dimension: {}", _gridPoints1D);
        LOG_DEBUG("Process grid (YxX): {}x{}", ranks_y, ranks_x); 
    }
}

void MPIConjugateGradient::exchange_boundaries(vector_type &grid) {
    int north, south, east, west;
    MPI_Cart_shift(_vcomm, 0, 1, &north, &south);
    MPI_Cart_shift(_vcomm, 1, 1, &west, &east);

    MPI_Request requests[8];
    int req_count = 0;

    MPI_Datatype columnType;
    MPI_Type_vector(_yPatchLength, 1, _localGridPoints1D, MPI_DOUBLE, &columnType);
    MPI_Type_commit(&columnType);

    //if (north != MPI_PROC_NULL) {
        MPI_Irecv(
            &grid[(_yLocalPatchStart - 1) * _localGridPoints1D + _xLocalPatchStart],
            _xPatchLength, MPI_DOUBLE, north, 0, _vcomm, &requests[req_count++]);
    //}
    //if (south != MPI_PROC_NULL) {
        MPI_Irecv(
            &grid[_yLocalPatchEnd * _localGridPoints1D + _xLocalPatchStart],
            _xPatchLength, MPI_DOUBLE, south, 1, _vcomm, &requests[req_count++]);
    //}
    //if (west != MPI_PROC_NULL) {
        MPI_Irecv(
            &grid[_yLocalPatchStart * _localGridPoints1D + (_xLocalPatchStart - 1)],
            1, columnType, west, 2, _vcomm, &requests[req_count++]);
    //}
    //if (east != MPI_PROC_NULL) {
        MPI_Irecv(
            &grid[_yLocalPatchStart * _localGridPoints1D + _xLocalPatchEnd],
            1, columnType, east, 3, _vcomm, &requests[req_count++]);
    //}

    //if (north != MPI_PROC_NULL) {
        MPI_Isend(
            &grid[_yLocalPatchStart * _localGridPoints1D + _xLocalPatchStart],
            _xPatchLength, MPI_DOUBLE, north, 1, _vcomm, &requests[req_count++]);
    //}
    //if (south != MPI_PROC_NULL) {
        MPI_Isend(
            &grid[(_yLocalPatchEnd - 1) * _localGridPoints1D + _xLocalPatchStart],
            _xPatchLength, MPI_DOUBLE, south, 0, _vcomm, &requests[req_count++]);
    //}
    //if (west != MPI_PROC_NULL) {
        MPI_Isend(
            &grid[_yLocalPatchStart * _localGridPoints1D + _xLocalPatchStart],
            1, columnType, west, 3, _vcomm, &requests[req_count++]);
    //}
    //if (east != MPI_PROC_NULL) {
        MPI_Isend(
            &grid[_yLocalPatchStart * _localGridPoints1D + (_xLocalPatchEnd - 1)],
            1, columnType, east, 2, _vcomm, &requests[req_count++]);
    //}

    MPI_Waitall(req_count, requests, MPI_STATUSES_IGNORE);

    MPI_Type_free(&columnType);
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
    double delta_local = 0.0;
    double beta = 0.0;
    double a = 0.0;
    double a_local = 0.0;
    double residuum = 0.0;

    exchange_boundaries(_grid);
    product(d, _grid);
    scaleAdd(_b, d, -1.0);
    copy(r, _b);
    copy(d, r);

    delta_local = dotProduct(r, r);
    MPI_Allreduce(&delta_local, &delta_new, 1, MPI_DOUBLE, MPI_SUM, _vcomm);
    delta_0 = delta_new * epsilon2;
    residuum = (delta_0 / epsilon2);

    if (_rank == 0) {
        LOG_INFO("Starting norm of residuum:     {}", delta_0 / epsilon2);
        LOG_INFO("Target norm:                   {}", delta_0);
    }

    size_t i = 0;
    for (; i < _maxIterations && (delta_new > delta_0); ++i) {
        exchange_boundaries(d);
        product(q, d);
        a_local = dotProduct(d, q);
        MPI_Allreduce(&a_local, &a, 1, MPI_DOUBLE, MPI_SUM, _vcomm);
        a = delta_new / a;

        scaleAdd(_grid, d, a);

        if (i % 50 == 0) {
            copy(_b, b_save);
            exchange_boundaries(_grid);
            product(q, _grid);
            scaleAdd(_b, q, -1.0);
            copy(r, _b);
        } else {
            scaleAdd(r, q, -a);
        }

        delta_old = delta_new;
        delta_local = dotProduct(r, r);
        MPI_Allreduce(&delta_local, &delta_new, 1, MPI_DOUBLE, MPI_SUM, _vcomm);
        beta = delta_new / delta_old;

        scale(d, beta);
        scaleAdd(d, r, 1.0);

        residuum = delta_new;
        if (_rank == 0) {
            LOG_DEBUG("Iteration: {}, Delta: {}", i, delta_new);
        }
    }

    //gather everything in rank 0
    MPI_Datatype patchType;
    MPI_Type_vector(_yPatchLength, _xPatchLength, _gridPoints1D, MPI_DOUBLE, &patchType);
    MPI_Type_commit(&patchType);

    if (_rank != 0) {
        MPI_Send(
            &_grid[_yPatchStart * _gridPoints1D + _xPatchStart],
            1,
            patchType,
            0,
            0,
            _vcomm);
    } else {
        MPI_Request requests[_size - 1];
        int req_count = 0;

        for (int r_y = 0; r_y < _ranks_y; ++r_y) {
            for (int r_x = 0; r_x < _ranks_x; ++r_x) {
                
                if (r_y == 0 && r_x == 0) continue;

                int source_rank;
                int source_coords[2] = {r_y, r_x};
                MPI_Cart_rank(_vcomm, source_coords, &source_rank);
                
                int yStart = r_y * _yPatchLength;
                int xStart = r_x * _xPatchLength;

                MPI_Irecv(
                    &_grid[yStart * _gridPoints1D + xStart],
                    1,
                    patchType,
                    source_rank,
                    0,
                    _vcomm,
                    &requests[req_count++]);
            }
        }
        MPI_Waitall(req_count, requests, MPI_STATUSES_IGNORE);
    }

    MPI_Type_free(&patchType);

    if (_rank == 0) {
        LOG_TRACE("Final Grid:\n: {}", hpc::common::to_string(_grid, _gridPoints1D));
        LOG_TRACE("Final b:       {}", hpc::common::to_string(_b));
        LOG_INFO("Number of iterations:          {} (max. {} )", i, _maxIterations);
        LOG_INFO("Final norm of residuum:        {}", delta_new);
    }
}
