/**
 * @file Scenario.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include "Definitions.h"
#include "omp.h"

namespace hpc::heat {

    /**
     * @brief Defines the initial condition over the domain as a function of the position.
     *
     * This function calculates the initial temperature distribution over the domain
     * based on the given x and y coordinates.
     *
     * @param x The x-coordinate of the position.
     * @param y The y-coordinate of the position.
     * @return The initial temperature at the given position.
     */
    double initialCondition(double x, double y);

    /**
     * @brief Defines the boundary condition as a function of the value of the next inner cell.
     *
     * This function calculates the boundary condition value based on the value
     * of the adjacent inner cell.
     *
     * @param insideCellValue The temperature value of the adjacent inner cell.
     * @return The boundary condition value.
     */
    double boundaryConditions(double insideCellValue);

    /**
     * @brief Apply initial conditions to each cell in the domain.
     *
     * This function initializes the temperature of each cell in the domain
     * based on the initial condition function and the given grid configuration.
     *
     * @param cells The vector containing the cell values.
     * @param number_of_cells_per_direction The number of cells in the x and y directions.
     * @param cell_size The size of each cell in the x and y directions.
     * @param domain_offset The offset of the simulation domain in the x and y directions.
     */
    void apply_initial_conditions(vector_type &cells, const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                  const std::array<double, 2> &cell_size, const std::array<double, 2> &domain_offset);
    void apply_initial_conditions(vector_type_float &cells, const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                  const std::array<double, 2> &cell_size, const std::array<double, 2> &domain_offset);

    /**
     * @brief Fills the halo layer of a grid with boundary conditions.
     *
     * This function fills the halo layer of the grid with boundary condition values
     * based on the values of the adjacent inner grid cells.
     *
     * @param cellValuesWithHalo The vector containing the cell values with the halo.
     * @param number_of_cells_per_direction The number of cells in the x and y directions.
     */
    void apply_boundary_conditions_to_halo(vector_type &cellValuesWithHalo,
                                           const std::array<unsigned int, 2> &number_of_cells_per_direction);

} // namespace hpc::heat
