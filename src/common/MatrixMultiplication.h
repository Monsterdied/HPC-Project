/**
 * @file MatrixMultiplication.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <algorithm>
#include <random>
#include <vector>

#include "common/AlignedAllocator.h"
#include "common/ContainerUtility.h"

/**
 * @class MatrixMultiplication
 *
 * @brief Implements matrix multiplication functionality.
 *
 * Provides matrix multiplication for two input matrices, A and B, resulting
 * in an output matrix C. The sizes of the matrices are defined by the
 * constructor parameters m, n, and k.
 *
 * The data is stored in a column-major format.
 *
 * @tparam FloatType The floating point type used for matrix elements.
 * @tparam Alignment The memory alignment used for the vectors.
 *
 */
template <typename FloatType, size_t Alignment = alignof(FloatType), typename Allocator = AlignedAllocator<FloatType, Alignment>>
class MatrixMultiplication {

public:
    /** A type alias for a vector with aligned allocator. */
    //using vector_type = aligned_vector<FloatType, Alignment>;
    using vector_type = std::vector<FloatType, Allocator>;

    /** A type alias for the floating-point type used for matrix elements. */
    using value_type = FloatType;

protected:
    /** Number of rows in matrix A and matrix C. */
    int _m;

    /** Number of columns in matrix B and matrix C. */
    int _n;

    /** Number of columns in matrix A and number of rows in matrix B. */
    int _k;

    /** Input matrix A in column-major format. */
    vector_type _inputA;

    /** Input matrix B in column-major format. */
    vector_type _inputB;

    /** Output matrix C in column-major format. */
    vector_type _outputC;

public:
    /**
     * Constructs a square matrix multiplication object with given size and seed.
     * @param size The number of rows and columns (size) for matrices A, B, and C.
     * @param seed Seed for the random number generator. Defaults to 42.
     */
    explicit MatrixMultiplication(const int size, const unsigned int seed = 42u)
        : MatrixMultiplication{size, size, size, seed} {}

    /**
     * Constructor to initialize matrix dimensions and seed for random number generation.
     * @param m Number of rows in matrix A and matrix C.
     * @param n Number of columns in matrix B and matrix C.
     * @param k Number of columns in matrix A and number of rows in matrix B.
     * @param seed Seed for the random number generator.
     */
    MatrixMultiplication(const int m, const int n, const int k, const unsigned int seed = 42u)
        : _m{m},
          _n{n},
          _k{k},
          _inputA{hpc::common::generateUniformVector<vector_type>(m * k, seed)},
          _inputB{hpc::common::generateUniformVector<vector_type>(k * n, seed + 1)},
          _outputC(m * n, 0.0) {}

    /**
     * Virtual default destructor.
     */
    virtual ~MatrixMultiplication() = default;

    /**
     * Multiplies the matrices _inputA and _inputB, and stores the result in _outputC.
     * The computation follows the standard matrix multiplication algorithm.
     *
     * @return The resulting matrix C.
     */
    virtual vector_type operator()() {
        for (int j = 0; j < _n; ++j) {
            for (int entry = 0; entry < _k; ++entry) {
                for (int i = 0; i < _m; ++i) {
                    _outputC[i + j * _m] += _inputA[i + entry * _m] * _inputB[entry + j * _k];
                }
            }
        }
        return _outputC;
    }

    virtual void compute_only() {
        for (int j = 0; j < _n; ++j) {
            for (int entry = 0; entry < _k; ++entry) {
                for (int i = 0; i < _m; ++i) {
                    _outputC[i + j * _m] += _inputA[i + entry * _m] * _inputB[entry + j * _k];
                }
            }
        }
    }
};
