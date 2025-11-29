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

void SYCLGEPPMatrixMultiplication::gemm(const double *A, const double *B) {
    for (int k = 0; k < _s; k += _panelSize) {
        gepp(A + k * _s, B + k);
    }
}

void SYCLGEPPMatrixMultiplication::gepp(const double *A, const double *B) {
    // TODO: Implement the GEPP using SYCL
    throw std::runtime_error("TODO: Your task :)");
}