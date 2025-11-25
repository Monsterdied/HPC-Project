/**
 * @file PowerIteration.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 01.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "common/AlignedAllocator.h"
#include "common/ContainerUtility.h"

/**
 * @class PowerIteration
 * @brief Class implementing the Power Iteration algorithm to compute the dominant eigenvalue and corresponding
 * eigenvector of a matrix.
 *
 * @note Why class based? This structure ensure that we re-use the memory allocated for matrix, x, and c in every
 * iteration.
 */
class PowerIteration {
protected:
    /** Default seed of the power iteration class */
    static constexpr unsigned long DEFAULT_SEED = 42;
    /** The epsilon utilized for the convergence criteria of the power iteration */
    static constexpr double EPSILON = 1e-5;
    /** Alignment for the aligned_vector */
    static constexpr size_t ALIGNMENT = 128;

    aligned_vector<double, ALIGNMENT>
        _matrix; ///< The matrix for which the dominant eigenvalue and eigenvector are being computed
    aligned_vector<double, ALIGNMENT> _x; ///< The current eigenvector approximation
    aligned_vector<double, ALIGNMENT> _c; ///< A temporary vector used in calculations

public:
    /**
     * @brief Constructor to initialize the PowerIteration object with a randomly generated symmetric positive-definite
     * matrix and initial vector.
     * @param n The size of the matrix (n x n).
     * @param seed The seed for the random number generator.
     */
    explicit PowerIteration(size_t n, unsigned long seed = DEFAULT_SEED);

    /**
     * @brief Virtual default destructor.
     */
    virtual ~PowerIteration() = default;

    /**
     * @brief Executes the Power Iteration algorithm.
     * @param maxIterations The maximum number of iterations to perform.
     * @return The computed dominant eigenvalue.
     */
    double operator()(size_t maxIterations);

    /**
     * @brief Getter to access the matrix.
     * @return A constant reference to the matrix.
     */
    [[nodiscard]] const aligned_vector<double, ALIGNMENT> &getMatrix() const;

    /**
     * @brief Getter to access the current eigenvector approximation.
     * @return A constant reference to the current eigenvector approximation.
     */
    [[nodiscard]] const aligned_vector<double, ALIGNMENT> &getX() const;

protected:
    /**
     * @brief Multiplies the matrix with the current eigenvector approximation (_x) and stores the result in _c.
     */
    virtual void matrixVectorMultiply();

private:
    /**
     * @brief Computes the Frobenius norm of the current eigenvector approximation (_x).
     * The Frobenius norm provides a measure of the magnitude or length of the vector,
     * calculated as the square root of the sum of the squares of its elements.
     * In this context, it is used for normalizing the eigenvector approximation.
     * @return The Frobenius norm.
     */
    [[nodiscard]] double computeFrobeniusNorm() const;

    /**
     * @brief Computes the Rayleigh quotient for the current matrix and eigenvector approximation.
     * The Rayleigh quotient provides an estimation of the dominant eigenvalue based on the
     * current eigenvector approximation. It is calculated as the ratio of the quadratic form of the
     * matrix and the vector to the dot product of the vector with itself.
     * @return The Rayleigh quotient.
     */
    [[nodiscard]] double rayleighQuotient() const;
};

/**
 * @concept PowerIterationType
 * @brief Concept to check if a type is derived from the PowerIteration class.
 *
 * This concept is used to ensure that a given type `T` is derived from the `PowerIteration` class.
 * It helps in type-checking and constraining generic programming to work specifically with types that
 * inherit from the `PowerIteration` base class.
 *
 * @tparam T The type to be checked.
 * @requires The type `T` must be derived from `PowerIteration`.
 */
template <typename T>
concept PowerIterationType = requires(T t) { std::derived_from<T, PowerIteration>; };