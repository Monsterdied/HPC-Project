/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

SYCLGEMMMatrixMultiplication::SYCLGEMMMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    _d_A = sycl::malloc_device<float>(_m * _k, _q);
    _d_B = sycl::malloc_device<float>(_k * _n, _q);
    _d_C = _outputC.data(); //was allocated with malloc_shared
    //_d_C = sycl::malloc_device<float>(_m * _n, q);

    _q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float)).wait();
    _q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float)).wait();
    //q.memset(_d_C, 0, _m * _n * sizeof(float)).wait();
    _q.prefetch(_d_C, _m * _n * sizeof(float)).wait();
}

void SYCLGEMMMatrixMultiplication::gemm() {
    float* d_A = _d_A;
    float* d_B = _d_B;
    float* d_C = _d_C;

    int m = _m;
    int n = _n;
    int k = _k;

    _q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<2>(n, m), [=](sycl::id<2> idx) {
            int col = idx[0];
            int row = idx[1];

            if (row < m && col < n) {
                float sum = 0.0f;
                for (int l = 0; l < k; ++l) {
                    sum += d_A[l * m + row] * d_B[col * k + l];
                }
                d_C[col * m + row] = sum;
            }
        });
    });

    _q.memcpy(_outputC.data(), d_C, m * n * sizeof(float)).wait();
}