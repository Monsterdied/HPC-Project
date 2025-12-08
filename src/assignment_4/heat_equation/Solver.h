/**
 * @file Solver.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include "omp.h"
#include "sycl/sycl.hpp"

#include "Definitions.h"

namespace hpc::heat {

    /**
     * @brief Computes the value at the next timestep using finite differences.
     *
     * This function computes the value at the next timestep using the values
     * at the previous timestep based on finite differences and a second-order
     * central differences scheme to approximate spatial derivatives.
     *
     * @param newValues Array of size [n_cells_x * n_cells_y] as defined by the parameter
     * number_of_cells_per_direction. This is where the values at the next timestep will
     * be stored.
     * @param oldValuesWithHalo Array of size [n_cells_x + 2 * n_cells_y + 2] containing
     * the values at the previous timestep. The first and last rows and columns contain
     * halo values that are required to compute the next value for their inner neighbors.
     * @param number_of_cells_per_direction Number of cells in the x and y directions.
     * @param cell_size Size of the cells in the x and y directions.
     * @param diffusivity Material parameter describing how fast heat is conducted through
     * the material.
     * @param dt Timestep size between the previous and next timestep.
     */
    void performFVStencil(vector_type &newValues, const vector_type &oldValuesWithHalo,
                          const std::array<unsigned int, 2> &number_of_cells_per_direction,
                          const std::array<double, 2> &cell_size, double diffusivity, double dt);

    /**
     * @brief Performs the finite differences stencil computation using SYCL.
     *
     * This function performs the finite differences stencil computation using
     * SYCL to leverage parallelism on supported devices.
     *
     * @param queue SYCL queue for submitting tasks.
     * @param newValues Array of size [n_cells_x * n_cells_y] where the values
     * at the next timestep will be stored.
     * @param oldValuesWithHalo Array of size [n_cells_x + 2 * n_cells_y + 2] containing
     * the values at the previous timestep, including halo values.
     * @param number_of_cells_per_direction Number of cells in the x and y directions.
     * @param cell_size Size of the cells in the x and y directions.
     * @param diffusivity Material parameter describing heat conduction properties.
     * @param dt Timestep size between the previous and next timestep.
     */
    void naiveSYCLPerformFVStencil(sycl::queue &queue, double* newValues, double* oldValuesWithHalo,
                                   const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                   const std::array<double, 2> &cell_size, double diffusivity, double dt);

    /**
     * @brief Optimized SYCL kernel performing fused copying, boundary conditions, and
     * finite differences.
     *
     * This function optimizes the computation by fusing the copying of values from
     * one array to another, applying boundary conditions, and performing the finite
     * differences stencil computation using SYCL.
     *
     * @param queue SYCL queue for submitting tasks.
     * @param newValues Array of size [n_cells_x * n_cells_y] where the values at the next timestep
     * will be stored.
     * @param oldValues Array of size [n_cells_x + 2 * n_cells_y + 2] containing the values from
     * the previous timestep, including halo values.
     * @param number_of_cells_per_direction Number of cells in the x and y directions.
     * @param cell_size Size of the cells in the x and y directions.
     * @param diffusivity Material parameter describing heat conduction properties.
     * @param dt Timestep size between the previous and next timestep.
     */
    void opt_SYCL_fused_copy_boundary_and_fd(sycl::queue &queue, double *newValues, double *oldValues,
                                             const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                             const std::array<double, 2> &cell_size, double diffusivity, double dt);
    void opt_SYCL_fused_copy_boundary_and_fd_float(sycl::queue &queue, float *newValues, float *oldValues,
                                             const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                             const std::array<float, 2> &cell_size, float diffusivity, float dt);

} // namespace hpc::heat
