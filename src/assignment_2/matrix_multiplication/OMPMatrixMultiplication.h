/**
 * @file OMPMatrixMultiplication.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include "common/MatrixMultiplication.h"
#include "omp.h"

/**
 * @class OMPMatrixMultiplication
 * @brief Final class for performing matrix multiplication using OpenMP.
 *
 * This class inherits from MatrixMultiplication and performs matrix multiplication using
 * OpenMP for parallelism.
 * We don't use any special mechanism here
 */
class OMPMatrixMultiplication final : public MatrixMultiplication<double> {

public:
    /**
     * @brief Inherit the constructor from the base class MatrixMultiplication.
     */
    using MatrixMultiplication<double>::MatrixMultiplication;

    /**
     * @brief Overloaded operator() to perform matrix multiplication using OpenMP.
     *
     * This operator performs matrix multiplication using OpenMP for parallelism
     * to enhance performance.
     *
     * @return Resulting matrix C after multiplication.
     */
    MatrixMultiplication<double>::vector_type operator()() override;
};