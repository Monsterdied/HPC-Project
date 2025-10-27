/**
 * @file OMPMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "OMPMatrixMultiplication.h"

MatrixMultiplication<double>::vector_type OMPMatrixMultiplication::operator()() {
#pragma omp parallel for collapse(2) default(none) shared(_inputA, _inputB, _outputC)
    for (size_t n = 0; n < _n; ++n) {
        for (size_t m = 0; m < _m; ++m) {
            for (size_t k = 0; k < _k; ++k) {
                _outputC[n * _m + m] += _inputA[k * _m + m] * _inputB[n * _k + k];
            }
        }
    }
    return _outputC;
}
