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

/**
 * @class SYCLPowerIteration
 * @brief A class that performs power iteration using SYCL for parallel processing.
 *
 * The SYCLPowerIteration class inherits from the PowerIteration class and utilizes
 * SYCL to perform matrix-vector multiplication on GPU or other accelerators.
 */
class SYCLPowerIteration final : public PowerIteration {

public:

    // TODO: You might want your own constructor to save SYCL data structures in member variables
    using PowerIteration::PowerIteration;

protected:
    /**
     * @brief Override of the matrix-vector multiplication to use SYCL.
     * @details This method utilizes SYCL to perform matrix-vector multiplication
     * in parallel on a GPU or other accelerators.
     */
    void matrixVectorMultiply() override;
};
