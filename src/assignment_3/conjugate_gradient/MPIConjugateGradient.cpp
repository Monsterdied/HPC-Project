/**
 * @file MPIConjugateGradient.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "MPIConjugateGradient.h"
#ifdef SCOREP_USER_ENABLE
    #include <scorep/SCOREP_User.h>
#endif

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

        _globalGrid = init_grid();
    }

    _grid = init_local_grid();
    _b = vector_type((_xPatchLength + 2) * (_yPatchLength + 2), 0.0);
}

ConjugateGradient::vector_type MPIConjugateGradient::init_local_grid() const {
    // 1. Allocate the local grid with ghost layers
    // Size = (Height + 2) * (Width + 2)
    const size_t total_local_points = (_yPatchLength + 2) * (_xPatchLength + 2);
    vector_type grid(total_local_points, 0.0);

    // 2. Define boundary loops
    // We iterate through the "Owned" columns/rows indices (1 to Length)
    
    // --- Top Boundary (Global Y = 0) ---
    if (_coords[0] == 0) { // If we are the top-most rank
        const size_t row_idx = 1; // First owned row
        for (size_t x = 1; x <= _xPatchLength; x++) {
            grid[row_idx * _localGridPoints1D + x] = 0.0;
        }
    }

    // --- Bottom Boundary (Global Y = N-1) ---
    if (_coords[0] == _ranks_y - 1) { // If we are the bottom-most rank
        const size_t row_idx = _yPatchLength; // Last owned row
        for (size_t x = 1; x <= _xPatchLength; x++) {
            // Calculate Global X coordinate to match the math: f(x) = x*h
            double global_x = static_cast<double>(_xPatchStart + (x - 1)) * _meshWidth;
            grid[row_idx * _localGridPoints1D + x] = global_x * global_x;
        }
    }

    // --- Left Boundary (Global X = 0) ---
    if (_coords[1] == 0) { // If we are the left-most rank
        const size_t col_idx = 1; // First owned column
        for (size_t y = 1; y <= _yPatchLength; y++) {
            grid[y * _localGridPoints1D + col_idx] = 0.0;
        }
    }

    // --- Right Boundary (Global X = N-1) ---
    if (_coords[1] == _ranks_x - 1) { // If we are the right-most rank
        const size_t col_idx = _xPatchLength; // Last owned column
        for (size_t y = 1; y <= _yPatchLength; y++) {
            // Calculate Global Y coordinate
            double global_y = static_cast<double>(_yPatchStart + (y - 1)) * _meshWidth;
            grid[y * _localGridPoints1D + col_idx] = global_y * global_y;
        }
    }

    return grid;
}

void MPIConjugateGradient::exchange_boundaries(vector_type &grid) {
    #ifdef SCOREP_USER_ENABLE
        SCOREP_USER_REGION_DEFINE( halo_handle )
        SCOREP_USER_REGION_BEGIN( halo_handle, "Halo_Exchange", SCOREP_USER_REGION_TYPE_COMMON )
    #endif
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
    #ifdef SCOREP_USER_ENABLE
        SCOREP_USER_REGION_END( halo_handle )
    #endif
}

void MPIConjugateGradient::solve() {
    #ifdef SCOREP_USER_ENABLE
        SCOREP_USER_REGION_DEFINE( iter_handle )
        SCOREP_USER_REGION_DEFINE( calc_handle )
        SCOREP_USER_REGION_DEFINE( reduce_handle )
    #endif
    if (_rank == 0) {
        //LOG_TRACE("Starting grid:\n {}", hpc::common::to_string(_grid, _gridPoints1D));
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
        // Start measuring the individual iteration
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_BEGIN( iter_handle, "CG_Iteration", SCOREP_USER_REGION_TYPE_COMMON )
        #endif
        exchange_boundaries(d);
         // This helps checking if some ranks are slower at math (Load Imbalance)
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_BEGIN( calc_handle, "SpMV_Product", SCOREP_USER_REGION_TYPE_COMMON )
        #endif
        product(q, d);
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_END( calc_handle )
        #endif
        // This shows how long ranks wait for the slowest rank to finish computation
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_BEGIN( reduce_handle, "Global_Reduction", SCOREP_USER_REGION_TYPE_COMMON )
        #endif
        a_local = dotProduct(d, q);
        MPI_Allreduce(&a_local, &a, 1, MPI_DOUBLE, MPI_SUM, _vcomm);
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_END( reduce_handle )
        #endif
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
                // Another reduction block here
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_BEGIN( reduce_handle, "Global_Reduction", SCOREP_USER_REGION_TYPE_COMMON )
        #endif
        delta_local = dotProduct(r, r);
        MPI_Allreduce(&delta_local, &delta_new, 1, MPI_DOUBLE, MPI_SUM, _vcomm);
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_END( reduce_handle )
        #endif
        beta = delta_new / delta_old;

        scale(d, beta);
        scaleAdd(d, r, 1.0);

        residuum = delta_new;
        if (_rank == 0) {
            LOG_DEBUG("Iteration: {}, Delta: {}", i, delta_new);
        }
        #ifdef SCOREP_USER_ENABLE
            SCOREP_USER_REGION_END( iter_handle )
        #endif
    }

    //gather everything in rank 0
    MPI_Datatype localPatchType;
    MPI_Type_vector(_yPatchLength, _xPatchLength, _localGridPoints1D, MPI_DOUBLE, &localPatchType);
    MPI_Type_commit(&localPatchType);

    // Type for RECEIVING into the Global Grid (stride = global width)
    MPI_Datatype globalPatchType;
    MPI_Type_vector(_yPatchLength, _xPatchLength, _gridPoints1D, MPI_DOUBLE, &globalPatchType);
    MPI_Type_commit(&globalPatchType);

    // 2. Perform Communication
    if (_rank != 0) {
        // Send from the first OWNED cell (1, 1) skipping the top-left ghost
        MPI_Send(
            &_grid[1 * _localGridPoints1D + 1],
            1,
            localPatchType,
            0,
            0,
            _vcomm);
    } else {
        // Rank 0: Copy own local data to global grid manually
        // We have to copy row by row because strides differ
        for(size_t i = 0; i < _yPatchLength; ++i) {
            // Src: _grid (local), start at (1,1), row i
            // Dest: _globalGrid, start at (0,0), row i
             std::copy_n(
                &_grid[(i + 1) * _localGridPoints1D + 1], // Src
                _xPatchLength,                            // Count
                &_globalGrid[i * _gridPoints1D]           // Dest
            );
        }

        // Rank 0: Receive from others
        MPI_Request requests[_size - 1];
        int req_count = 0;

        for (int r_y = 0; r_y < _ranks_y; ++r_y) {
            for (int r_x = 0; r_x < _ranks_x; ++r_x) {
                if (r_y == 0 && r_x == 0) continue; // Skip self

                int source_rank;
                int source_coords[2] = {r_y, r_x};
                MPI_Cart_rank(_vcomm, source_coords, &source_rank);
                
                // Calculate offset in Global Grid
                int yStart = r_y * _yPatchLength;
                int xStart = r_x * _xPatchLength;

                MPI_Irecv(
                    &_globalGrid[yStart * _gridPoints1D + xStart],
                    1,
                    globalPatchType, // Use the GLOBAL stride type here
                    source_rank,
                    0,
                    _vcomm,
                    &requests[req_count++]);
            }
        }
        MPI_Waitall(req_count, requests, MPI_STATUSES_IGNORE);
        
        // 3. Final Output (Optional)
        //LOG_TRACE("Final Global Grid:\n: {}", hpc::common::to_string(_globalGrid, _gridPoints1D));
    }

    MPI_Type_free(&localPatchType);
    MPI_Type_free(&globalPatchType);

    if (_rank == 0) {
        //LOG_TRACE("Final Grid:\n: {}", hpc::common::to_string(_grid, _gridPoints1D));
        //LOG_TRACE("Final b:       {}", hpc::common::to_string(_b));
        LOG_INFO("Number of iterations:          {} (max. {} )", i, _maxIterations);
        LOG_INFO("Final norm of residuum:        {}", delta_new);
    }
}

ConjugateGradient::vector_type MPIConjugateGradient::getGrid() const { return _globalGrid; }

double MPIConjugateGradient::run() {
    if (_rank == 0) {
        LOG_TRACE("Matrix:\n {}", hpc::common::to_string(_globalGrid, _gridPoints1D));
        writeData(_globalGrid, "initial_condition.dat");
        //writeData(_b, "b.dat");
    }

    const auto start = std::chrono::high_resolution_clock::now();
    this->solve();
    const auto end = std::chrono::high_resolution_clock::now();

    const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);

    if (_rank == 0) {
        writeData(_globalGrid, "solution.dat");
        LOG_TRACE("Final Grid:\n {}", hpc::common::to_string(_globalGrid, _gridPoints1D));
    }
    return elapsed_seconds.count();
}