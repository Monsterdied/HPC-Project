/**
 * @file Solver.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "Solver.h"

namespace hpc::heat {
    void performFVStencil(vector_type &newValues, const vector_type &oldValuesWithHalo,
                          const std::array<unsigned int, 2> &number_of_cells_per_direction,
                          const std::array<double, 2> &cell_size, const double diffusivity, const double dt) {
        const double dx2 = cell_size[0] * cell_size[0];
        const double dy2 = cell_size[1] * cell_size[1];

        // row and column length new
        const int rln = number_of_cells_per_direction[0];
        const int cln = number_of_cells_per_direction[1];

        // row length old
        const int rlo = number_of_cells_per_direction[0] + 2;

#pragma omp parallel for
        for (int j = 0; j < cln; j++) {
            for (int i = 0; i < rln; i++) {

                const int newCellPos = (j * rln + i);
                const double oldCellVal = oldValuesWithHalo[(j + 1) * rlo + i + 1]; // old value
                const double oldCellDN = oldValuesWithHalo[j * rlo + i + 1];        // down  neighbour
                const double oldCellUN = oldValuesWithHalo[(j + 2) * rlo + i + 1];  // up    neighbour
                const double oldCellLN = oldValuesWithHalo[(j + 1) * rlo + i];      // left  neighbour
                const double oldCellRN = oldValuesWithHalo[(j + 1) * rlo + i + 2];  // right neighbour

                const double gradX = (oldCellLN - 2.0 * oldCellVal + oldCellRN) / dx2;
                const double gradY = (oldCellDN - 2.0 * oldCellVal + oldCellUN) / dy2;

                newValues[newCellPos] = oldCellVal + diffusivity * dt * (gradX + gradY);
            }
        }
    }

    void naiveSYCLPerformFVStencil(sycl::queue &queue, double* newValues, double* oldValuesWithHalo,
                                   const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                   const std::array<double, 2> &cell_size, const double diffusivity, const double dt) {
        const double dx2 = cell_size[0] * cell_size[0];
        const double dy2 = cell_size[1] * cell_size[1];

        const int rln = number_of_cells_per_direction[0];
        const int cln = number_of_cells_per_direction[1];

        // row length old
        const int rlo = number_of_cells_per_direction[0] + 2;
        _queue.submit([&](sycl::handler &cgh){
            sycl::range<2> range(cln, rln);
            cgh.parallel_for<class naivesyclstencil>(range, [=]
                (sycl::id<1> j, sycl::id<2> i){
                    const int newCellPos = (j * rln + i);
                    const double oldCellVal = oldValuesWithHalo[(j + 1) * rlo + i + 1]; // old value
                    const double oldCellDN = oldValuesWithHalo[j * rlo + i + 1];        // down  neighbour
                    const double oldCellUN = oldValuesWithHalo[(j + 2) * rlo + i + 1];  // up    neighbour
                    const double oldCellLN = oldValuesWithHalo[(j + 1) * rlo + i];      // left  neighbour
                    const double oldCellRN = oldValuesWithHalo[(j + 1) * rlo + i + 2];  // right neighbour

                    const double gradX = (oldCellLN - 2.0 * oldCellVal + oldCellRN) / dx2;
                    const double gradY = (oldCellDN - 2.0 * oldCellVal + oldCellUN) / dy2;

                    newValues[newCellPos] = oldCellVal + diffusivity * dt * (gradX + gradY);
                });
        });
    }

    void opt_SYCL_fused_copy_boundary_and_fd(sycl::queue &queue, double *&newValues, double *&oldValues,
                                             const std::array<unsigned int, 2> &number_of_cells_per_direction,
                                             const std::array<double, 2> &cell_size, const double diffusivity,
                                             const double dt) {
        // TODO: Write Stencil Kernel for optimized SYCL implementation
    }
} // namespace hpc::heat
