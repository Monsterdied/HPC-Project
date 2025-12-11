/**
 * @file Utility.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include "omp.h"

#include "Definitions.h"
#include "common/Logger.h"

namespace hpc::heat {

    /**
     * @struct TemperatureData
     * @brief Struct to hold temperature statistics.
     *
     * This struct is designed to store various statistical measures of a dataset of temperature values.
     * It includes fields for average temperature, minimum temperature, maximum temperature,
     * and mean deviation from the average temperature.
     */
    struct TemperatureData {
        double averageTemperature; ///< The average value of the temperature dataset.
        double minTemperature;     ///< The minimum value of the temperature dataset.
        double maxTemperature;     ///< The maximum value of the temperature dataset.
        double meanDeviation;      ///< The mean deviation from the average temperature in the dataset.
    };

    /**
     * @brief Copies values from an array of size [n_1*n_2] to the inner cells of an array of size [(n_1+2)*(n_2+2)]
     *
     * In other words, one copies the elements of an array without halo cells to one with contains halo cells.
     *
     * @param newValues The source array with the original values.
     * @param oldValues The destination array where values will be copied to.
     * @param number_of_cells_per_direction The number of cells in each direction.
     */
    void copyValues(const vector_type &newValues, vector_type &oldValues,
                    const std::array<unsigned int, 2> &number_of_cells_per_direction);

    /**
     * @brief Saves an array of size [n_1 * n_2] as a VTK file with the specified file name.
     * No need to add the ".vtk" suffix as this will be handled automatically.
     *
     * @param cells The array containing the cell values.
     * @param number_of_cells_per_direction The dimensions of the array.
     * @param cell_size The size of each cell.
     * @param domain_offset The offset of the domain.
     * @param filenamePrefix The prefix for the filename.
     * @param precision The precision for output.
     */
    void writeToVTKFile(const vector_type &cells, const std::array<unsigned int, 2> &number_of_cells_per_direction,
                        const std::array<double, 2> &cell_size, const std::array<double, 2> &domain_offset,
                        const std::string &filenamePrefix, int precision = 6);

    /**
     * @brief Computes the average, minimum value, maximum value, and mean deviation of the values over the domain
     * and returns them as TemperatureData struct.
     *
     * @param cellValues The array containing the cell values.
     * @return structure containing temperature data
     */
    TemperatureData computeStatistics(const vector_type &cellValues);
    TemperatureData computeStatistics(const vector_type_float &cellValues);

} // namespace hpc::heat
