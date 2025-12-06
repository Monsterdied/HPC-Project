/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

constexpr int BLOCK_SIZE = 16;
constexpr int TM = 8;

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

SYCLGEMMMatrixMultiplication::SYCLGEMMMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    _d_A = sycl::malloc_device<float>(_m * _k, _q);
    _d_B = sycl::malloc_device<float>(_k * _n, _q);
    _d_C = sycl::malloc_device<float>(_m * _n, _q);

    _q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float));
    _q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float));
    _q.memset(_d_C, 0, _m * _n * sizeof(float));
    _q.wait();
}

void SYCLGEMMMatrixMultiplication::gemm() {
    float* d_A = _d_A;
    float* d_B = _d_B;
    float* d_C = _d_C;

    int m = _m; 
    int n = _n;
    int k = _k;

    sycl::range<2> local_range(BLOCK_SIZE, BLOCK_SIZE);
    sycl::range<2> global_range(n, m / TM);
    sycl::nd_range<2> kernel_range(global_range, local_range);

    _q.submit([&](sycl::handler& h) {

        //sycl::local_accessor<float, 1> As(sycl::range<1>(BLOCK_SIZE * BLOCK_SIZE), h);
        //sycl::local_accessor<float, 1> Bs(sycl::range<1>(BLOCK_SIZE * BLOCK_SIZE), h);

        h.parallel_for(kernel_range, [=](sycl::nd_item<2> item) {
            int j = item.get_global_id(0);
            int i = item.get_global_id(1) * TM;
            int loc_j = item.get_local_id(0); 
            int loc_i = item.get_local_id(1);

            float threadResults[TM] = {0.0f};

            for (int bkIdx = 0; bkIdx < k; ++bkIdx) {
                float bVal = d_B[bkIdx + j * k];

                #pragma unroll
                for (int resIdx = 0; resIdx < TM; ++resIdx) {
                    float aVal = d_A[(i + resIdx) + bkIdx * m];
                    threadResults[resIdx] += aVal * bVal;
                }
            }

            #pragma unroll
            for (int wb = 0; wb < TM; ++wb) {
                d_C[j * m + (i + wb)] = threadResults[wb];
            }
        });
    }).wait();

    //_q.memcpy(_outputC.data(), d_C, m * n * sizeof(float)).wait();
}