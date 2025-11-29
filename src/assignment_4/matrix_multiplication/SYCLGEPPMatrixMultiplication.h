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
class SYCLGEPPMatrixMultiplication final : public MatrixMultiplication<double, 32, USMAllocator<double>> {

    /** Overall matrix size. */
    int _s;

    /**
     * Size of the panels used in matrix multiplication.
     * Used to break down the matrices into smaller submatrices or blocks for better cache performance.
     */
    int _panelSize;

public:

    /**
     * @brief Overloaded operator() to perform matrix multiplication.
     *
     * Calls the GEMM function that computes the matrix multiplication.
     *
     * @return Resulting matrix C.
     */
    vector_type operator()() override;

    using MatrixMultiplication<double, 32, USMAllocator<double>>::MatrixMultiplication;

private:
    /**
     * @brief General Multiplication Matrix-Matrix (GEMM) function to perform matrix multiplication.
     */
    void gemm(const double *A, const double *B);

    /**
     * @brief General Multiplication Panel-Panel (GEPP) to partition the matrix for GEMM.
     *
     * @param A Pointer to matrix A.
     * @param B Pointer to matrix B.
     */
    void gepp(const double *A, const double *B);
};