/**
 * @file ConjugateGradient.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>

#include "mpi.h"

#include "common/AlignedAllocator.h"
#include "common/ContainerUtility.h"
#include "common/Logger.h"

/**
 * @class ConjugateGradient
 * @brief Implements the Conjugate Gradient solver for linear systems.
 */
class ConjugateGradient {

protected:
    /** Alignment for the aligned_vector */
    static constexpr size_t ALIGNMENT = 64;

    /** Vector Type for Memory Allocations inside ConjugateGradient */
    using vector_type = aligned_vector<double, ALIGNMENT>;

    /** Default epsilon value for convergence criteria */
    static constexpr double DEFAULT_EPSILON = 1e-5;

    // Member variables
    double _meshWidth;               ///< width of the mesh
    size_t _maxIterations;           ///< maximum number of iterations
    double _epsilon;                 ///< convergence criteria
    size_t _gridPoints1D;            ///< number of grid points in one dimension
    vector_type _grid;               ///< grid representing the solution
    vector_type _b;                  ///< right-hand side of the equation
    size_t _yPatchStart, _yPatchEnd; ///< start and end indices for Y patch
    size_t _xPatchStart, _xPatchEnd; ///< start and end indices for X patch
    size_t _yInnerStart, _yInnerEnd; ///< start and end indices for inner Y patch
    size_t _xInnerStart, _xInnerEnd; ///< start and end indices for inner X patch
    size_t _yLocalPatchStart, _yLocalPatchEnd; ///< local start and end indices for Y patch
    size_t _xLocalPatchStart, _xLocalPatchEnd; ///< local start and end indices for X patch
    size_t _xLocalInnerStart, _xLocalInnerEnd; ///< local start and end indices for inner X patch
    size_t _yLocalInnerStart, _yLocalInnerEnd; ///< local start and end indices for inner Y patch
    size_t _localGridPoints1D;               ///< number of local grid points in one dimension

    int _rank; ///< rank of the MPI process
    int _size; ///< size of the MPI communicator

public:
    /**
     * @brief Constructor
     *
     * @param meshWidth Width of the mesh
     * @param maxIterations Maximum number of iterations
     * @param epsilon Convergence criteria
     */
    ConjugateGradient(double meshWidth, size_t maxIterations, double epsilon = DEFAULT_EPSILON);

    /**
     * @brief Destructor
     */
    virtual ~ConjugateGradient() = default;

    /**
     * @brief Runs the Conjugate Gradient solver
     *
     * @return Elapsed Time in seconds for running the solver
     */
    virtual double run();

    /**
     * Returns the Grid of the Conjugated Gradient Method which either contains the initial values
     * or the solution after a call of run()
     * @return vector of doubles
     */
    [[nodiscard]] virtual vector_type getGrid() const;

    void initialize();

protected:
    /**
     * @brief Copies the source vector to the destination vector.
     *
     * @param dest Destination vector
     * @param src Source vector
     * @return Reference to the destination vector
     */
    vector_type &copy(vector_type &dest, const vector_type &src) const;

    /**
     * @brief Computes the dot product of two vectors.
     *
     * @param src1 First source vector
     * @param src2 Second source vector
     * @return Dot product
     */
    [[nodiscard]] virtual double dotProduct(const vector_type &src1, const vector_type &src2) const;

    /**
     * @brief Scales the destination vector by a scalar.
     *
     * @param dest Destination vector
     * @param scalar Scalar value
     * @return Reference to the destination vector
     */
    vector_type &scale(vector_type &dest, double scalar) const;

    /**
     * @brief Scales and adds source vector to destination vector.
     *
     * @param dest Destination vector
     * @param src Source vector
     * @param scalar Scalar value
     * @return Reference to the destination vector
     */
    vector_type &scaleAdd(vector_type &dest, const vector_type &src, double scalar) const;

    /**
     * @brief Computes the product of a matrix and a grid vector.
     *
     * @param dest Destination vector
     * @param grid Grid vector
     * @return Reference to the destination vector
     */
    virtual vector_type &product(vector_type &dest, vector_type &grid);

    /**
     * @brief Solves the linear system using Conjugate Gradient method.
     */
    virtual void solve();

    /**
     * @brief Initializes the grid vector.
     *
     * @return Initialized grid vector
     */
    [[nodiscard]] vector_type init_grid() const;

    /**
     * @brief Writes data to a file.
     *
     * Writes a dat file containing the given data for visualization with gnuplot.
     *
     * @param data Data to write
     * @param filename Name of the file
     */
    void writeData(const vector_type &data, const std::string &filename) const;
};