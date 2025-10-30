/**
 * @file OMPTaskAVXMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "OMPTaskAVXMatrixMultiplication.h"

MatrixMultiplication<double, 32>::vector_type OMPTaskAVXMatrixMultiplication::operator()() {
    gemm(_inputA.data(), _inputB.data());
    return _outputC;
}

void OMPTaskAVXMatrixMultiplication::gemm(const double *A, const double *B) {
    // TODO: Implement
    throw std::runtime_error("TODO: Your task :)");
}
void OMPTaskAVXMatrixMultiplication::gepp(const double *A, const double *B) {
    // TODO: Implement
    throw std::runtime_error("TODO: Your task :)");
}

void OMPTaskAVXMatrixMultiplication::packA(const double *A, size_t aPackIndex) {
    // TODO: Implement
    throw std::runtime_error("TODO: Your task :)");
}

void OMPTaskAVXMatrixMultiplication::gebb(const double *A, const double *B, double *C) {
    // TODO: Implement, Use your SIMD Solution from Assignment 1 here/ the reference solution
    throw std::runtime_error("TODO: Your task :)");
}
