/**
 * @file AVXMatrixMultiplication.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#if defined(__x86_64__) || defined(_M_AMD64)
#include <immintrin.h>
#endif
#include <stdexcept>
#include "common/MatrixMultiplication.h"

/**
 * @brief Implements SIMD-optimized matrix multiplication using the AVX-family intrinsics.
 *
 * Extends the MatrixMultiplication class to provide an optimized version of matrix multiplication.
 * Requires aligned memory to 256-bit and specific matrix dimensions for SIMD operations.
 *
 * From the Intel Intrinsic Documentation:
 * The 256-bit vector instruction relying on aligned memory requires this memory be aligned to 256-bit, i.e. 32 byte.
 * @related
 * https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#text=_mm256_load_p&ig_expand=4016,4003
 */
template <typename FloatType>
class AVXMatrixMultiplication final : public MatrixMultiplication<FloatType, 64> {

private:
    void gepp(int innerM, int innerN, int innerK, double* innerA, double* innerB, double* innerC);
    void gebp(int innerK, double* innerA, double* innerB, double* innerC);

public:
    /**
     * @brief Constructor to initialize matrix dimensions and seed for random number generation.
     *
     * Checks that matrix dimensions satisfy the requirements for SIMD operations, throwing
     * an exception if they do not.
     *
     * @param s Number of rows and columns of square matrices A, B, C
     * @param seed Seed for the random number generator.
     * @throws std::runtime_error If any of s is not divisible by 8
     */
    explicit AVXMatrixMultiplication(const int s, const unsigned int seed = 42u)
        : MatrixMultiplication<FloatType, 64>{s, seed} {
        if (s % 8 != 0) {
            throw std::invalid_argument("S must be divisible by 8");
        }
    }

    /**
     * @brief Constructor to initialize matrix dimensions and seed for random number generation.
     *
     * Checks that matrix dimensions satisfy the requirements for SIMD operations, throwing
     * an exception if they do not.
     *
     * @param m Number of rows in matrix A and matrix C. Must be divisible by 8.
     * @param n Number of columns in matrix B and matrix C. Must be divisible by 4.
     * @param k Number of columns in matrix A and number of rows in matrix B. Must be divisible by 4.
     * @param seed Seed for the random number generator.
     * @throws std::runtime_error If any of m, n, or k do not satisfy the divisibility requirements.
     */
    AVXMatrixMultiplication(const int m, const int n, const int k, const unsigned int seed = 42u)
        : MatrixMultiplication<FloatType, 64>{m, n, k, seed} {
        if (this->_m % 8 != 0 || this->_n % 4 != 0 || this->_k % 4 != 0) {
            throw std::invalid_argument("M must be divisible by 8, N and K must be divisible by 4");
        }
    }

    /**
     * @brief Performs SIMD-optimized matrix multiplication.
     *
     * Multiplies the matrices _inputA and _inputB using AVX intrinsics, and stores the result
     * in _outputC. This method overrides the base class implementation to provide SIMD optimization.
     *
     * @return The resulting matrix C.
     *
     * @note Defined for `double` and `float` precision. `double` requires matrices divisible into 8x4 pieces,
     * while `float` requires matrices divisible into 8x8 pieces.
     */
    typename MatrixMultiplication<FloatType, 64>::vector_type operator()() override;
};
