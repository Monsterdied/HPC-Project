/**
 * @file AVXMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * The Double SIMD MatrixMultiplication is based on the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "AVXMatrixMultiplication.h"

template <>
MatrixMultiplication<double, 32>::vector_type AVXMatrixMultiplication<double>::operator()() {
    // TODO: Implement the Kernel using SIMD Intrinsics for Doubles
    throw std::runtime_error("TODO: Your task :)");
    return this->_outputC;
}

template <>
MatrixMultiplication<float, 32>::vector_type AVXMatrixMultiplication<float>::operator()() {
    // TODO: Implement the Kernel using SIMD Intrinsics for Floats (Optional)
    throw std::runtime_error("TODO: Your task :)");
    return this->_outputC;
}