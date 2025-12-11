/**
 * @file SYCLPowerIteration.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 01.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include "CL/sycl.hpp"
#include "PowerIteration.h"
#include <cmath>
#include <stdexcept>
using namespace cl;

/**
 * @class SYCLPowerIteration
 * @brief A class that performs power iteration using SYCL for parallel processing.
 *
 * The SYCLPowerIteration class inherits from the PowerIteration class and utilizes
 * SYCL to perform matrix-vector multiplication on GPU or other accelerators.
 */
class SYCLPowerIteration final : public PowerIteration {

public:
    //constructor declaration
    SYCLPowerIteration(const size_t n, const unsigned long seed);
    //Destructor for USM cleanup
    ~SYCLPowerIteration(); 

protected:
    /**
     * @brief Override of the matrix-vector multiplication to use SYCL.
     * @details This method utilizes SYCL to perform matrix-vector multiplication
     * in parallel on a GPU or other accelerators.
     */
    void matrixVectorMultiply() override;
private:
    cl::sycl::queue q{cl::sycl::default_selector_v};
    double *_matrix_d;
    double *_x_d;
    double *_c_d;
};
