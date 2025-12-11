/**
 * @file SYCLGEMMMatrixMultiplication.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include "sycl/sycl.hpp"
#include "common/MatrixMultiplication.h"
#include "common/USMAllocator.h"

/**
 * @class SYCLGEMMMatrixMultiplication
 * @brief Implements matrix multiplication by using a SYCL kernel over the total
 * of both input matrices
 */
class SYCLGEMMMatrixMultiplication final : public MatrixMultiplication<float, 32, USMAllocator<float>> {

    /** Overall matrix size. */
    int _s;
    float* _d_A;
    float* _d_B;
    float* _d_C;
    sycl::queue _q;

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

    //using MatrixMultiplication<float, 32, USMAllocator<float>>::MatrixMultiplication;
    SYCLGEMMMatrixMultiplication(const int size, const unsigned int seed = 42u);
    ~SYCLGEMMMatrixMultiplication();

    void compute_only() override;

private:
    /**
     * @brief General Multiplication Matrix-Matrix (GEMM) function to perform matrix multiplication.
     *
     * Submits a SYCL kernel to perform the matrix multiplication in parallel.
     */
    void gemm();
};