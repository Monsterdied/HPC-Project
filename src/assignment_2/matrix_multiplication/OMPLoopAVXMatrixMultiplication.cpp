/**
 * @file OMPLoopAVXMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "OMPLoopAVXMatrixMultiplication.h"

MatrixMultiplication<double, 32>::vector_type OMPLoopAVXMatrixMultiplication::operator()() {
    gemm(_inputA.data(), _inputB.data());
    return _outputC;
}

void OMPLoopAVXMatrixMultiplication::gemm(const double *A, const double *B) {
    // TODO: Implement
    throw std::runtime_error("TODO: Your task :)");
}
void OMPLoopAVXMatrixMultiplication::gepp(const double *A, const double *B) {
    // TODO: Implement
    throw std::runtime_error("TODO: Your task :)");
}

void OMPLoopAVXMatrixMultiplication::packA(const double *A, size_t aPackIndex) {
    // TODO: Implement
    throw std::runtime_error("TODO: Your task :)");
}

void OMPLoopAVXMatrixMultiplication::gebb(const double *A, const double *B, double *C) {
    // TODO: Implement, Use your SIMD Solution from Assignment 1 here/ the reference solution
    throw std::runtime_error("TODO: Your task :)");
}