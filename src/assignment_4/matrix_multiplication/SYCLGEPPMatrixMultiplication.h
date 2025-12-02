/**
 * @file SYCLGEMMMatrixMultiplication.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include <optional>
#include "CL/sycl.hpp"
#include "common/MatrixMultiplication.h"
#include "common/USMAllocator.h"

/**
 * @class SYCLGEPPMatrixMultiplication
 * @brief Implements matrix multiplication by using a SYCL kernel over the panels
 * of the two matrices.
 */
class SYCLGEPPMatrixMultiplication final : public MatrixMultiplication<float, 32, USMAllocator<float>> {

    /** Overall matrix size. */
    int _s;
    float* _d_A;
    float* _d_B;
    float* _d_C;
    sycl::queue _q;

    /**
     * Size of the panels used in matrix multiplication.
     * Used to break down the matrices into smaller submatrices or blocks for better cache performance.
     */
    int _panelSize = 32;

public:
    using MatrixMultiplication::MatrixMultiplication;
    /**
     * @brief Overloaded operator() to perform matrix multiplication.
     *
     * Calls the GEMM function that computes the matrix multiplication.
     *
     * @return Resulting matrix C.
     */
    vector_type operator()() override;

    SYCLGEPPMatrixMultiplication(const int size, const unsigned int seed = 42u);
    ~SYCLGEPPMatrixMultiplication();

    void compute_only() override;

private:
    /**
     * @brief General Multiplication Matrix-Matrix (GEMM) function to perform matrix multiplication.
     */
    void gemm();
};