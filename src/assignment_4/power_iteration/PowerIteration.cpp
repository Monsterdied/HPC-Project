/**
 * @file PowerIteration.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 01.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "PowerIteration.h"

PowerIteration::PowerIteration(const size_t n, const unsigned long seed)
    : _matrix{hpc::common::generateSPDMatrix<aligned_vector<double, ALIGNMENT>>(n)},
      _x{hpc::common::generateUniformVector<aligned_vector<double, ALIGNMENT>>(n, seed)},
      _c(n, 0.0) {}

double PowerIteration::operator()(const size_t maxIterations) {
    double eigenvalue{0.0};
    double previousEigenvalue{0.0};
    double norm{0.0};
    for (size_t i = 0; i < maxIterations; ++i) {
        norm = computeFrobeniusNorm();
        matrixVectorMultiply();
        eigenvalue = rayleighQuotient();
        _x = _c;
        std::ranges::transform(_x, _x.begin(), [norm](const double x) { return x / norm; });
        if (std::abs(eigenvalue - previousEigenvalue) <= EPSILON) {
            break;
        }
        previousEigenvalue = eigenvalue;
    }
    return eigenvalue;
}

const aligned_vector<double, PowerIteration::ALIGNMENT> &PowerIteration::getMatrix() const { return _matrix; }

const aligned_vector<double, PowerIteration::ALIGNMENT> &PowerIteration::getX() const { return _x; }

void PowerIteration::matrixVectorMultiply() {
    std::ranges::fill(_c, 0.0);
    const size_t n = static_cast<size_t>(std::sqrt(_matrix.size()));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            _c[j] += _matrix[j * n + i] * _x[i];
        }
    }
}

double PowerIteration::computeFrobeniusNorm() const {
    const double val = std::inner_product(_x.cbegin(), _x.cend(), _x.cbegin(), 0.0);
    return std::sqrt(val);
}

double PowerIteration::rayleighQuotient() const {
    const double xDotAx = std::inner_product(_x.cbegin(), _x.cend(), _c.cbegin(), 0.0);
    const double xDotX = std::inner_product(_x.cbegin(), _x.cend(), _x.cbegin(), 0.0);
    return xDotAx / xDotX;
}