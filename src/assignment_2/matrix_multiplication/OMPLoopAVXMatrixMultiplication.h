/**
 * @file OMPLoopAVXMatrixMultiplication.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#if defined(__x86_64__) || defined(_M_AMD64)
#include <immintrin.h>
#endif
#include <stdexcept>
#include "common/MatrixMultiplication.h"
#include "omp.h"

/**
 * @class OMPLoopAVXMatrixMultiplication
 * @brief Final class for performing matrix multiplication using OpenMP loops and AVX instructions.
 *
 * This class inherits from MatrixMultiplication and performs optimized matrix multiplication using
 * OpenMP loops and AVX instructions. It supports blocking to improve cache efficiency when dealing
 * with large matrices.
 */
class OMPLoopAVXMatrixMultiplication final : public MatrixMultiplication<double, 32> {

private:
    size_t mc = 256; // Rows of block of A and C
    size_t kc = 128; // Columns of block of A and rows of block of B
    size_t nr = 256; // Columns of block of B and C
    size_t kernel_rows = 16;
    size_t kernel_cols = 8;

    size_t jc, pc, ic, clamped_mc, clamped_nr, clamped_kc; //iterators

    double *A_packed, *B_packed;

public:
    // TODO: You probably want to define a custom constructor for panel/ block size, as well as
    //  to hand over number of threads and number of teams
    OMPLoopAVXMatrixMultiplication(const int size, const int g, const int p, const int s ,const unsigned int seed = 42u)
        : MatrixMultiplication(size, seed){}
    using MatrixMultiplication<double, 32>::MatrixMultiplication;




    /**
     * @brief Overloaded operator() to perform matrix multiplication.
     *
     * Calls the GEMM function that computes the matrix multiplication.
     *
     * @return Resulting matrix C.
     */
    vector_type operator()() override;

private:
    /**
     * @brief General Multiplication Matrix-Matrix (GEMM) function to perform matrix multiplication.
     *
     * @param A Pointer to matrix A.
     * @param B Pointer to matrix B.
     */
    void gemm(const double *A, const double *B);

    /**
     * @brief General Multiplication Panel-Panel (GEPP) to partition the matrix for GEMM.
     *
     * @param A Pointer to matrix A.
     * @param B Pointer to matrix B.
     */
    void gepp(const double *A, const double *B);

    /**
     * @brief General Multiplication Block-Panel (GEBP) to pack panels of matrix A.
     *
     * @param A Pointer to matrix A.
     * @param B Pointer to matrix B.
     * @param C Pointer to matrix C (output).
     * @param aPackIndex Index for the packed A matrix.
     */
    void gebp(const double *A, const double *B, double *C, size_t aPackIndex);

    /**
     * @brief General Multiplication Block-Block (GEBB) to perform matrix multiplication on blocks.
     *
     * @param A Pointer to matrix A.
     * @param B Pointer to matrix B.
     * @param C Pointer to matrix C (output).
     */
    void gebb(const double *A, const double *B, double *C);

    /**
     * @brief Packs a block of the A matrix into a consecutive memory location.
     *
     * @param A Pointer to matrix A.
     * @param aPackIndex Index for the packed A matrix.
     */
    void packA(const double *A, size_t aPackIndex);

    void packB(const double *B, size_t bPackIndex);
};
