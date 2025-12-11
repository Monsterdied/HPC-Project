/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEPPMatrixMultiplication.h"

MatrixMultiplication<double, 32, USMAllocator<double>>::vector_type SYCLGEPPMatrixMultiplication::operator()() {
    gemm(_inputA.data(), _inputB.data());
    return _outputC;
}

SYCLGEPPMatrixMultiplication::SYCLGEPPMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    _d_A = sycl::malloc_device<float>(_m * _k, _q);
    _d_B = sycl::malloc_device<float>(_k * _n, _q);
    _d_C = sycl::malloc_device<float>(_m * _n, _q);

    _q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float));
    _q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float));
    _q.memset(_d_C, 0, _m * _n * sizeof(float));
    _q.wait();
}

void SYCLGEPPMatrixMultiplication::gemm(const double *A, const double *B) {
    for (int k = 0; k < _s; k += _panelSize) {
        gepp(A + k * _s, B + k);
    }
}
