/**
 * @file HPCMath.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include <functional>
#include <stdexcept>
#include "omp.h"
#include <stdexcept>
#include <stdint.h>

namespace hpc {

    /**
     * Number of sub-intervals to discretize.
     */
    // constexpr size_t n = 1e6;
    extern int64_t n;

    /**
     * Internal Implementation Details
     */
    namespace detail {
        /**
         * @brief Computes the value of the function ϕ (phi) at a given point x.
         *
         * The function ϕ is defined as 1 / (1 + x^2).
         *
         * @param x The input value for which to compute ϕ.
         * @return The value of ϕ at x.
         */
        double phi(double x);
    } // namespace detail

    namespace parallel {

        /**
         * @brief Computes the arcustangens of x using parallel computation.
         *
         * This function computes the arcustangens of x by numerical integration, using OpenMP
         * to parallelize the computation. It divides the interval [0, x] into n subintervals
         * and applies the midpoint rule for integration.
         *
         * Parallel results are combined via a critical section.
         *
         * @param x The input value for which to compute the arcustangens.
         * @return The arcustangens of x.
         */
        double atanCritical(double x);

        /**
         * @brief Computes the arcustangens of x using parallel computation.
         *
         * This function computes the arcustangens of x by numerical integration, using OpenMP
         * to parallelize the computation. It divides the interval [0, x] into n subintervals
         * and applies the midpoint rule for integration.
         *
         * Parallel results are combined via a reduction operation.
         *
         * @param x The input value for which to compute the arcustangens.
         * @return The arcustangens of x.
         */
        double atanReduction(double x);

    } // namespace parallel

    namespace serial {

        /**
         * @brief Computes the arcustangens of x using serial computation.
         *
         * This function computes the arcustangens of x by numerical integration, using a
         * single thread. It divides the interval [0, x] into n subintervals and applies
         * the midpoint rule for integration.
         *
         * @param x The input value for which to compute the arcustangens.
         * @return The arcustangens of x.
         */
        double atan(double x);

    } // namespace serial

    /**
     * @brief Computes the value of π (pi) using serial computation.
     *
     * This function computes π by evaluating 4 * arctan(1) using a provided
     * function for the acrtan.
     *
     * @param atan function taking a double and computing the value of the acrtan
     *
     * @return The computed value of π.
     */
    double pi(const std::function<double(double)> &atan);

} // namespace hpc
