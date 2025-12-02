/**
 * @file ConjugateGradient.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "ConjugateGradient.h"

ConjugateGradient::ConjugateGradient(const double meshWidth, const size_t maxIterations, const double epsilon)
    : _meshWidth{meshWidth},
      _maxIterations{maxIterations},
      _epsilon{epsilon},
      _gridPoints1D{static_cast<std::size_t>(1.0 / meshWidth) + 1},
      //_grid{this->init_grid()},
      //_b(_gridPoints1D * _gridPoints1D, 0.0),
      _yPatchStart{0},
      _yPatchEnd{_gridPoints1D},
      _xPatchStart{0},
      _xPatchEnd{_gridPoints1D},
      _yInnerStart{_yPatchStart + 1},
      _yInnerEnd{_yPatchEnd - 1},
      _xInnerStart{_xPatchStart + 1},
      _xInnerEnd{_xPatchEnd - 1},
      _rank{0},
      _size{0} {
    MPI_Comm_rank(MPI_COMM_WORLD, &_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &_size);

    _localGridPoints1D = _gridPoints1D;
    _yLocalPatchStart = _yPatchStart;
    _yLocalPatchEnd = _yPatchEnd;
    _xLocalPatchStart = _xPatchStart;
    _xLocalPatchEnd = _xPatchEnd;
    _xLocalInnerStart = _xInnerStart;
    _xLocalInnerEnd = _xInnerEnd;
    _yLocalInnerStart = _yInnerStart;
    _yLocalInnerEnd = _yInnerEnd;

    if (_rank == 0) {
        LOG_DEBUG("Grid points per dimension: {}", _gridPoints1D);
    }
}

void ConjugateGradient::initialize() {
    _grid = this->init_grid();
    _b = vector_type(_gridPoints1D * _gridPoints1D, 0.0);
}

ConjugateGradient::vector_type ConjugateGradient::init_grid() const {
    vector_type grid(_gridPoints1D * _gridPoints1D, 0.0);
    for (size_t i = 0; i < _gridPoints1D; i++) {
        const double initVal = static_cast<double>(i) * _meshWidth;
        const double initVal2 = initVal * initVal;
        // Top row
        grid[i] = 0.0;
        // Right side
        grid[i + _gridPoints1D * (_gridPoints1D - 1)] = initVal2;
        // Left side
        grid[i * _gridPoints1D] = 0.0;
        // Bottom row
        grid[i * _gridPoints1D + (_gridPoints1D - 1)] = initVal2;
    }
    return grid;
}

double ConjugateGradient::run() {
    if (_rank == 0) {
        LOG_TRACE("Matrix:\n {}", hpc::common::to_string(_grid, _gridPoints1D));
        writeData(_grid, "initial_condition.dat");
        writeData(_b, "b.dat");
    }

    const auto start = std::chrono::high_resolution_clock::now();
    this->solve();
    const auto end = std::chrono::high_resolution_clock::now();

    const auto elapsed_seconds = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);

    if (_rank == 0) {
        writeData(_grid, "solution.dat");
        LOG_TRACE("Final Grid:\n {}", hpc::common::to_string(_grid, _gridPoints1D));
    }
    return elapsed_seconds.count();
}

ConjugateGradient::vector_type ConjugateGradient::getGrid() const { return _grid; }

ConjugateGradient::vector_type &ConjugateGradient::copy(vector_type &dest, const vector_type &src) const {
    for (size_t i = _yLocalPatchStart; i < _yLocalPatchEnd; i++) {
        std::copy_n(&src[i * _localGridPoints1D + _xLocalPatchStart], _xLocalPatchEnd - _xLocalPatchStart,
                    &dest[i * _localGridPoints1D + _xLocalPatchStart]);
    }
    return dest;
}

double ConjugateGradient::dotProduct(const vector_type &src1, const vector_type &src2) const {
    double result = 0.0;
    for (size_t i = _yLocalInnerStart; i < _yLocalInnerEnd; i++) {
        for (size_t j = _xLocalInnerStart; j < _xLocalInnerEnd; j++) {
            result += src1[i * _localGridPoints1D + j] * src2[i * _localGridPoints1D + j];
        }
    }
    return result;
}

ConjugateGradient::vector_type &ConjugateGradient::scale(vector_type &dest, const double scalar) const {
    for (size_t i = _yLocalInnerStart; i < _yLocalInnerEnd; i++) {
        for (size_t j = _xLocalInnerStart; j < _xLocalInnerEnd; j++) {
            dest[i * _localGridPoints1D + j] *= scalar;
        }
    }
    return dest;
}

ConjugateGradient::vector_type &ConjugateGradient::scaleAdd(vector_type &dest, const vector_type &src,
                                                            const double scalar) const {
    for (size_t i = _yLocalInnerStart; i < _yLocalInnerEnd; i++) {
        for (size_t j = _xLocalInnerStart; j < _xLocalInnerEnd; j++) {
            dest[i * _localGridPoints1D + j] += scalar * src[i * _localGridPoints1D + j];
        }
    }
    return dest;
}

ConjugateGradient::vector_type &ConjugateGradient::product(vector_type &dest, vector_type &grid) {
    for (size_t i = _yLocalInnerStart; i < _yLocalInnerEnd; i++) {
        for (size_t j = _xLocalInnerStart; j < _xLocalInnerEnd; j++) {
            dest[i * _localGridPoints1D + j] = (4.0 * grid[i * _localGridPoints1D + j] - grid[(i + 1) * _localGridPoints1D + j] -
                                           grid[(i - 1) * _localGridPoints1D + j] - grid[i * _localGridPoints1D + j + 1] -
                                           grid[i * _localGridPoints1D + j - 1]) *
                                          (_meshWidth * _meshWidth);
        }
    }
    return dest;
}

void ConjugateGradient::solve() {
    if (_rank == 0) {
        LOG_TRACE("Starting grid:\n {}", hpc::common::to_string(_grid, _gridPoints1D));
        LOG_TRACE("Starting b: {}", hpc::common::to_string(_b));
    }

    const double epsilon2 = _epsilon * _epsilon;

    vector_type q(_grid);
    vector_type r(_grid);
    vector_type d(_grid);
    const vector_type b_save(_b);

    double delta_0 = 0.0;
    double delta_old = 0.0;
    double delta_new = 0.0;
    double beta = 0.0;
    double a = 0.0;
    double residuum = 0.0;

    product(d, _grid);
    scaleAdd(_b, d, -1.0);
    copy(r, _b);
    copy(d, r);

    delta_new = dotProduct(r, r);
    delta_0 = delta_new * epsilon2;
    residuum = (delta_0 / epsilon2);

    if (_rank == 0) {
        LOG_INFO("Starting norm of residuum:     {}", delta_0 / epsilon2);
        LOG_INFO("Target norm:                   {}", delta_0);
    }

    size_t i = 0;
    for (; i < _maxIterations && (delta_new > delta_0); ++i) {
        product(q, d);
        a = delta_new / dotProduct(d, q);

        scaleAdd(_grid, d, a);

        if (i % 50 == 0) {
            copy(_b, b_save);
            product(q, _grid);
            scaleAdd(_b, q, -1.0);
            copy(r, _b);
        } else {
            scaleAdd(r, q, -a);
        }

        delta_old = delta_new;
        delta_new = dotProduct(r, r);
        beta = delta_new / delta_old;

        scale(d, beta);
        scaleAdd(d, r, 1.0);

        residuum = delta_new;
        if (_rank == 0) {
            LOG_DEBUG("Iteration: {}, Delta: {}", i, delta_new);
        }
    }

    if (_rank == 0) {
        LOG_TRACE("Final Grid:\n: {}", hpc::common::to_string(_grid, _gridPoints1D));
        LOG_TRACE("Final b:       {}", hpc::common::to_string(_b));
        LOG_INFO("Number of iterations:          {} (max. {} )", i, _maxIterations);
        LOG_INFO("Final norm of residuum:        {}", delta_new);
    }
}

void ConjugateGradient::writeData(const vector_type &data, const std::string &filename) const {
    std::fstream fstream;
    fstream.open(filename.c_str(), std::fstream::out);

    for (int i = 0; i < _gridPoints1D; i++) {
        for (int j = 0; j < _gridPoints1D; j++) {
            fstream << _meshWidth * i << " " << _meshWidth * j << " " << data[(i * _gridPoints1D) + j] << std::endl;
        }
        fstream << std::endl;
    }

    fstream.close();
}
