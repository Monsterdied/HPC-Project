/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

MatrixMultiplication<double, 32>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

void SYCLGEMMMatrixMultiplication::gemm() {
    sycl::queue q;

    size_t size_a = _m * _k;
    size_t size_b = _k * _n;
    size_t size_c = _m * _n;

    const size_t TILE_SIZE = 16;

    double* d_A = sycl::malloc_device<double>(size_a, q);
    double* d_B = sycl::malloc_device<double>(size_b, q);
    double* d_C = sycl::malloc_device<double>(size_c, q);

    q.memcpy(d_A, _inputA.data(), size_a * sizeof(double)).wait();
    q.memcpy(d_B, _inputB.data(), size_b * sizeof(double)).wait();

    int m = _m;
    int n = _n;
    int k = _k;

    sycl::range<2> global_size(n, m); 
    sycl::range<2> local_size(TILE_SIZE, TILE_SIZE);

    q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<double, 1> tileA(sycl::range<1>(TILE_SIZE * TILE_SIZE), cgh);
        sycl::local_accessor<double, 1> tileB(sycl::range<1>(TILE_SIZE * TILE_SIZE), cgh);

        cgh.parallel_for(sycl::nd_range<2>(global_size, local_size), [=](sycl::nd_item<2> item) {
            size_t global_col = item.get_global_id(0);
            size_t global_row = item.get_global_id(1);
            size_t local_col = item.get_local_id(0);
            size_t local_row = item.get_local_id(1);

            double sum = 0.0;

            for (size_t tile = 0; tile < k; tile += TILE_SIZE) {
                size_t tiled_col = tile + local_col;
                size_t tiled_row = tile + local_row;

                tileA[local_row + TILE_SIZE * local_col] = d_A[global_row + tiled_col * m];
                tileB[local_row + TILE_SIZE * local_col] = d_B[tiled_row + global_col * k];

                item.barrier(sycl::access::fence_space::local_space);

                for (size_t l = 0; l < TILE_SIZE; ++l) {
                    double valA = tileA[local_row + l * TILE_SIZE];
                    double valB = tileB[l + local_col * TILE_SIZE];
                    sum += valA * valB;
                }

                item.barrier(sycl::access::fence_space::local_space);
            }

            d_C[global_row + global_col * m] = sum;
        });
    }).wait();

    q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    sycl::free(d_A, q);
    sycl::free(d_B, q);
    sycl::free(d_C, q);
}