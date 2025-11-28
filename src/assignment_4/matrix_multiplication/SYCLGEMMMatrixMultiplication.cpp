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

    const size_t BM = 64;
    const size_t BN = 64;
    const size_t BK = 8;
    const size_t TM = 8;

    double* d_A = sycl::malloc_device<double>(size_a, q);
    double* d_B = sycl::malloc_device<double>(size_b, q);
    double* d_C = sycl::malloc_device<double>(size_c, q);

    q.memcpy(d_A, _inputA.data(), size_a * sizeof(double)).wait();
    q.memcpy(d_B, _inputB.data(), size_b * sizeof(double)).wait();

    int m = _m;
    int n = _n;
    int k = _k;

    sycl::range local_size(BN, BM / TM);
    sycl::range global_size(n, m / TM);

    q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<double, 1> tileA(sycl::range<1>(BM * BK), cgh);
        sycl::local_accessor<double, 1> tileB(sycl::range<1>(BK * BN), cgh);

        cgh.parallel_for(sycl::nd_range<2>(global_size, local_size), [=](sycl::nd_item<2> item) {
            size_t global_col = item.get_group(0) * BN;
            size_t global_row = item.get_group(1) * BM;
            size_t local_col = item.get_local_id(0);
            size_t local_row = item.get_local_id(1);

            const int tid = local_row * BN + local_col;

            //double sum = 0.0;
            double thread_results[TM] = {0.0};

            for (size_t tile = 0; tile < k; tile += BK) {
                //size_t tiled_col = tile + local_col;
                //size_t tiled_row = tile + local_row;

                int innerRowA = tid % BM;
                int innerColA = tid / BM;
                int innerRowB = tid % BK;
                int innerColB = tid / BK;

                tileA[innerRowA + innerColA* BM] = d_A[(global_row + innerRowA) + (tile + innerColA) * m];
                tileB[innerRowB + innerColB* BK] = d_B[(tile + innerRowB) + (global_col + innerColB) * k];

                item.barrier(sycl::access::fence_space::local_space);

                for (size_t l = 0; l < BK; ++l) {
                    double valB = tileB[l + local_col * BK];

                    for (size_t t = 0; t < TM; ++t) {
                        double valA = tileA[(local_row * TM + t) + l * BM];
                        thread_results[t] += valA * valB;
                    }
                }

                item.barrier(sycl::access::fence_space::local_space);
            }

            for (int wb = 0; wb < TM; ++wb) {
                int wb_row = global_row + local_row * TM + wb;
                int wb_col = global_col + local_col;
                
                d_C[wb_row + wb_col * m] = thread_results[wb];
            }
        });
    }).wait();

    q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    sycl::free(d_A, q);
    sycl::free(d_B, q);
    sycl::free(d_C, q);
}