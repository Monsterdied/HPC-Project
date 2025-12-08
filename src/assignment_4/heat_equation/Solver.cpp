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

    void naiveSYCLPerformFVStencil(sycl::queue &_queue, double* newValues, double* oldValuesWithHalo,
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
                (sycl::id<2> index){
                    const int j = index[0];
                    const int i = index[1];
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

    void opt_SYCL_fused_copy_boundary_and_fd(
            sycl::queue &q,
            double *newValues,
            double *oldValues,
            const std::array<unsigned int, 2> &nc,
            const std::array<double, 2> &cell_size,
            const double diffusivity,
            const double dt)
    {
        const int Nx = nc[0];
        const int Ny = nc[1];

        const double dx2 = cell_size[0] * cell_size[0];
        const double dy2 = cell_size[1] * cell_size[1];

        constexpr int TILE_X = 32;
        constexpr int TILE_Y = 8;

        auto round_up = [](int x, int b) {
            return ((x + b - 1) / b) * b;
        };

        const int gx = round_up(Nx, TILE_X);
        const int gy = round_up(Ny, TILE_Y);

        q.submit([&](sycl::handler &cgh) {
                sycl::local_accessor<double, 2> tile(
                        sycl::range<2>(TILE_Y + 2, TILE_X + 2), cgh);

                sycl::nd_range<2> ndRange(
                        sycl::range<2>(gy, gx),
                        sycl::range<2>(TILE_Y, TILE_X));

                cgh.parallel_for(ndRange, [=](sycl::nd_item<2> it) {
                        const int global_j = it.get_global_id(0); // y
                        const int global_i = it.get_global_id(1); // x

                        const int local_j  = it.get_local_id(0) + 1;
                        const int local_i  = it.get_local_id(1) + 1;

                        const int gj = sycl::clamp(global_j, 0, Ny - 1);
                        const int gi = sycl::clamp(global_i, 0, Nx - 1);

                        const int idx = gj * Nx + gi;

                        tile[local_j][local_i] = oldValues[idx];

                        // Top halo
                        if (it.get_local_id(0) == 0) {
                        int gjt = sycl::clamp(gj - 1, 0, Ny - 1);
                        tile[0][local_i] = oldValues[gjt * Nx + gi];
                        }
                        // Bottom halo
                        if (it.get_local_id(0) == TILE_Y - 1) {
                            int gjb = sycl::clamp(gj + 1, 0, Ny - 1);
                            tile[TILE_Y + 1][local_i] = oldValues[gjb * Nx + gi];
                        }
                        // Left halo
                        if (it.get_local_id(1) == 0) {
                            int gil = sycl::clamp(gi - 1, 0, Nx - 1);
                            tile[local_j][0] = oldValues[gj * Nx + gil];
                        }
                        // Right halo
                        if (it.get_local_id(1) == TILE_X - 1) {
                            int gir = sycl::clamp(gi + 1, 0, Nx - 1);
                            tile[local_j][TILE_X + 1] = oldValues[gj * Nx + gir];
                        }

                        it.barrier(sycl::access::fence_space::local_space);

                        if (global_i >= Nx || global_j >= Ny)
                            return;

                        const double center = tile[local_j][local_i];
                        const double left   = tile[local_j][local_i - 1];
                        const double right  = tile[local_j][local_i + 1];
                        const double up     = tile[local_j - 1][local_i];
                        const double down   = tile[local_j + 1][local_i];

                        const double gradX = (left - 2.0 * center + right) / dx2;
                        const double gradY = (up   - 2.0 * center + down) / dy2;

                        newValues[gj * Nx + gi] = center + diffusivity * dt * (gradX + gradY);
                });
        });
    }

    void opt_SYCL_fused_copy_boundary_and_fd_float(
            sycl::queue &q,
            float *newValues,
            float *oldValues,
            const std::array<unsigned int, 2> &nc,
            const std::array<float, 2> &cell_size,
            const float diffusivity,
            const float dt)
    {
        const int Nx = nc[0];
        const int Ny = nc[1];

        const float dx2 = cell_size[0] * cell_size[0];
        const float dy2 = cell_size[1] * cell_size[1];

        constexpr int TILE_X = 32;
        constexpr int TILE_Y = 8;

        auto round_up = [](int x, int b) {
            return ((x + b - 1) / b) * b;
        };

        const int gx = round_up(Nx, TILE_X);
        const int gy = round_up(Ny, TILE_Y);

        q.submit([&](sycl::handler &cgh) {
                sycl::local_accessor<float, 2> tile(
                        sycl::range<2>(TILE_Y + 2, TILE_X + 2), cgh);

                sycl::nd_range<2> ndRange(
                        sycl::range<2>(gy, gx),
                        sycl::range<2>(TILE_Y, TILE_X));

                cgh.parallel_for(ndRange, [=](sycl::nd_item<2> it) {
                        const int global_j = it.get_global_id(0); // y
                        const int global_i = it.get_global_id(1); // x

                        const int local_j  = it.get_local_id(0) + 1;
                        const int local_i  = it.get_local_id(1) + 1;

                        const int gj = sycl::clamp(global_j, 0, Ny - 1);
                        const int gi = sycl::clamp(global_i, 0, Nx - 1);

                        const int idx = gj * Nx + gi;

                        tile[local_j][local_i] = oldValues[idx];

                        // Top halo
                        if (it.get_local_id(0) == 0) {
                        int gjt = sycl::clamp(gj - 1, 0, Ny - 1);
                        tile[0][local_i] = oldValues[gjt * Nx + gi];
                        }
                        // Bottom halo
                        if (it.get_local_id(0) == TILE_Y - 1) {
                            int gjb = sycl::clamp(gj + 1, 0, Ny - 1);
                            tile[TILE_Y + 1][local_i] = oldValues[gjb * Nx + gi];
                        }
                        // Left halo
                        if (it.get_local_id(1) == 0) {
                            int gil = sycl::clamp(gi - 1, 0, Nx - 1);
                            tile[local_j][0] = oldValues[gj * Nx + gil];
                        }
                        // Right halo
                        if (it.get_local_id(1) == TILE_X - 1) {
                            int gir = sycl::clamp(gi + 1, 0, Nx - 1);
                            tile[local_j][TILE_X + 1] = oldValues[gj * Nx + gir];
                        }

                        it.barrier(sycl::access::fence_space::local_space);

                        if (global_i >= Nx || global_j >= Ny)
                            return;

                        const float center = tile[local_j][local_i];
                        const float left   = tile[local_j][local_i - 1];
                        const float right  = tile[local_j][local_i + 1];
                        const float up     = tile[local_j - 1][local_i];
                        const float down   = tile[local_j + 1][local_i];

                        const float gradX = (left - 2.0f * center + right) / dx2;
                        const float gradY = (up   - 2.0f * center + down) / dy2;

                        newValues[gj * Nx + gi] = center + diffusivity * dt * (gradX + gradY);
                });
        });
    }

} // namespace hpc::heat
