/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int NUM_THREADS = (BM * BN) / TM;

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

SYCLGEMMMatrixMultiplication::SYCLGEMMMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    _d_A = sycl::malloc_device<float>(_m * _k, _q);
    _d_B = sycl::malloc_device<float>(_k * _n, _q);
    //_d_C = _outputC.data(); //was allocated with malloc_shared
    _d_C = sycl::malloc_device<float>(_m * _n, _q);

    _q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float)).wait();
    _q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float)).wait();
    _q.memset(_d_C, 0, _m * _n * sizeof(float)).wait();
    //_q.prefetch(_d_C, _m * _n * sizeof(float)).wait();
}

void SYCLGEMMMatrixMultiplication::gemm() {
    float* d_A = _d_A;
    float* d_B = _d_B;
    float* d_C = _d_C;

    int m = _m;
    int n = _n;
    int k = _k;

    auto local_range = sycl::range<2>(NUM_THREADS, 1);
    auto global_range = sycl::range<2>(NUM_THREADS * n/BN, m/BM);

    _q.submit([&](sycl::handler& h) {

        sycl::local_accessor<float, 2> A_tile(sycl::range<2>(BM, BK), h);
        sycl::local_accessor<float, 2> B_tile(sycl::range<2>(BK, BN), h);

        h.parallel_for(sycl::nd_range<2>(global_range, local_range), [=](sycl::nd_item<2> item) {
            int tid = item.get_local_id(0);
            int gx = item.get_group(0);
            int gy = item.get_global_id(1);

            float threadResults[TM] = {0.0f};

            int tcol = tid % BN;
            int trow = (tid / BN) * TM;

            int blockRow = gy * BM;
            int blockCol = gx * BN;

            //const float* A_ptr = d_A + (tx * m + row);
            //const float* B_ptr = d_B + (col * k + ty);

            float sum = 0.0f;

            for (int tileIdx = 0; tileIdx < k; tileIdx += BK) {

                A_tile[tid % BM][tid / BM] = d_A[(tileIdx + tid / BM) * m + blockRow + tid % BM];
                B_tile[tid % BK][tid / BK] = d_B[(blockCol + tid / BK) * k + tileIdx + tid % BK];
                item.barrier(sycl::access::fence_space::local_space);

                #pragma unroll
                for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    float B_value = B_tile[dotIdx][tcol];

                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        threadResults[i] += A_tile[trow + i][dotIdx] * B_tile[dotIdx][tcol];
                    }
                }
                
                item.barrier(sycl::access::fence_space::local_space);
            }

            #pragma unroll
            for (int wbIdx = 0; wbIdx < TM; ++wbIdx) {
                int cur_row = blockRow + trow + wbIdx;
                int cur_col = blockCol + tcol;

                d_C[cur_col * m + cur_row] = threadResults[wbIdx]; 
            }
        });
    }).wait();

    //_q.memcpy(_outputC.data(), d_C, m * n * sizeof(float)).wait();
}