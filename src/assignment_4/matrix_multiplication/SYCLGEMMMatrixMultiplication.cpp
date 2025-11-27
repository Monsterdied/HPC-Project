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
    _q.memcpy(_outputC.data(), _d_C, _m * _n * sizeof(float)).wait();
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

SYCLGEMMMatrixMultiplication::~SYCLGEMMMatrixMultiplication() {
    sycl::free(_d_A, _q);
    sycl::free(_d_B, _q);
    sycl::free(_d_C, _q);
}

void SYCLGEMMMatrixMultiplication::compute_only() {
    gemm();
}

void SYCLGEMMMatrixMultiplication::gemm() {
    float* d_A = _d_A;
    float* d_B = _d_B;
    float* d_C = _d_C;

    int m = _m; 
    int n = _n;
    int k = _k;

    sycl::range<2> global_range(n, m);

    _q.submit([&](sycl::handler& h) {
        h.parallel_for(global_range, [=](sycl::id<2> idx) {
            int col = idx[0];
            int row = idx[1];

            float sum = 0.0f;
            for (int i = 0; i < k; ++i) {
                sum += d_A[i * m + row] * d_B[col * k + i];
            }

            d_C[col * m + row] = sum;
        });
    }).wait();
}