/**
 * @file Scenario.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "Scenario.h"

namespace hpc::heat {
    double initialCondition(const double x, const double y) {
        return 1.0 + 1.0 * std::exp(-0.25 * (x * x + y * y) / 0.01);
    }

    double boundaryConditions(const double insideCellValue) { return insideCellValue; }

    void apply_initial_conditions(vector_type &cells, const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                  const std::array<double, 2> &cell_size, const std::array<double, 2> &domain_offset) {

        const double bottomLeftPosition[2] = {domain_offset[0] + 0.5 * cell_size[0],
                                              domain_offset[1] + 0.5 * cell_size[1]};

        // vertical position of cell
#pragma omp parallel for
        for (int y = 0; y < number_of_cells_per_direction[1]; y++) {

            const double y_pos = y * cell_size[1] + bottomLeftPosition[1];

            // horizontal position of cell
            for (int x = 0; x < number_of_cells_per_direction[0]; x++) {

                int myCellPosition = x + y * number_of_cells_per_direction[0];
                const double x_pos = x * cell_size[0] + bottomLeftPosition[0];

                cells[myCellPosition] = initialCondition(x_pos, y_pos);
            }
        }
    }

    void apply_initial_conditions(vector_type_float &cells, const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                  const std::array<double, 2> &cell_size, const std::array<double, 2> &domain_offset) {

        const double bottomLeftPosition[2] = {domain_offset[0] + 0.5 * cell_size[0],
                                              domain_offset[1] + 0.5 * cell_size[1]};

        // vertical position of cell
#pragma omp parallel for
        for (int y = 0; y < number_of_cells_per_direction[1]; y++) {

            const double y_pos = y * cell_size[1] + bottomLeftPosition[1];

            // horizontal position of cell
            for (int x = 0; x < number_of_cells_per_direction[0]; x++) {

                int myCellPosition = x + y * number_of_cells_per_direction[0];
                const double x_pos = x * cell_size[0] + bottomLeftPosition[0];

                cells[myCellPosition] = (float)initialCondition(x_pos, y_pos);
            }
        }
    }

    void apply_boundary_conditions_to_halo(vector_type &cellValuesWithHalo,
                                           const std::array<unsigned int, 2> &number_of_cells_per_direction) {

        const int rowLength = number_of_cells_per_direction[0] + 2;

        // Bottom and top boundaries
#pragma omp parallel for
        for (int cell = 0; cell < number_of_cells_per_direction[0]; cell++) {

            const int bottomFirstInside = rowLength + 1 + cell;
            const int bottomFirstOutside = 1 + cell;
            const int topFirstInside = (rowLength) * (number_of_cells_per_direction[1] + 0) + 1 + cell;
            const int topFirstOutside = (rowLength) * (number_of_cells_per_direction[1] + 1) + 1 + cell;

            cellValuesWithHalo[bottomFirstOutside] = boundaryConditions(cellValuesWithHalo[bottomFirstInside]);
            cellValuesWithHalo[topFirstOutside] = boundaryConditions(cellValuesWithHalo[topFirstInside]);
        }

        // Left and right boundaries
#pragma omp parallel for
        for (int cell = 0; cell < number_of_cells_per_direction[1]; cell++) {

            const int leftFirstInside = rowLength + 1 + rowLength * cell;
            const int leftFirstOutside = rowLength + rowLength * cell;
            const int rightFirstInside = 2 * rowLength - 2 + rowLength * cell;
            const int rightFirstOutside = 2 * rowLength - 1 + rowLength * cell;

            cellValuesWithHalo[leftFirstOutside] = boundaryConditions(cellValuesWithHalo[leftFirstInside]);
            cellValuesWithHalo[rightFirstOutside] = boundaryConditions(cellValuesWithHalo[rightFirstInside]);
        }
    }
} // namespace hpc::heat
