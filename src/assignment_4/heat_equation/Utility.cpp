/**
 * @file Utility.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "Utility.h"

namespace hpc::heat {

    void copyValues(const vector_type &newValues, vector_type &oldValues,
                    const std::array<unsigned int, 2> &number_of_cells_per_direction) {

#pragma omp parallel for
        for (int y = 0; y < number_of_cells_per_direction[1]; y++) {
            std::copy_n(&newValues[y * number_of_cells_per_direction[0]], number_of_cells_per_direction[0],
                        &oldValues[(y + 1) * (number_of_cells_per_direction[0] + 2) + 1]);
        }
    }

    void writeToVTKFile(const vector_type &cells, const std::array<unsigned int, 2> &number_of_cells_per_direction,
                        const std::array<double, 2> &cell_size, const std::array<double, 2> &domain_offset,
                        const std::string &filenamePrefix, const int precision) {
        std::stringstream filename{};
        filename << filenamePrefix << ".vtk";
        std::ofstream out;
        out.open(filename.str());

        out << std::setprecision(precision);

        out << "# vtk DataFile Version 2.0\nHeat data\nASCII\n\n";

        out << "DATASET STRUCTURED_POINTS" << std::endl
            << "DIMENSIONS  " << number_of_cells_per_direction[0] << " " << number_of_cells_per_direction[1] << " 1"
            << std::endl;
        out << "SPACING " << cell_size[0] << " " << cell_size[1] << " 0" << std::endl;
        out << "ORIGIN " << domain_offset[0] << " " << domain_offset[1] << " 0" << std::endl << std::endl;

        const size_t total_number_of_cells = number_of_cells_per_direction[0] * number_of_cells_per_direction[1];

        out << "POINT_DATA " << total_number_of_cells << std::endl;
        out << "SCALARS h double 1" << std::endl;
        out << "LOOKUP_TABLE default" << std::endl;

        for (int cell = 0; cell < total_number_of_cells; cell++) {
            out << cells[cell] << std::endl;
        }
        out << std::endl << std::endl;
    }

    TemperatureData computeStatistics(const vector_type &cellValues) {
        const size_t size = cellValues.size();
        double avg = 0.0;
        double min = std::numeric_limits<double>::max();
        double max = std::numeric_limits<double>::min();
        double meanDeviation = 0.0;

#pragma omp parallel for reduction(+ : avg) reduction(min : min) reduction(max : max)
        for (int i = 0; i < size; i++) {
            avg += cellValues[i];
            min = std::min(min, cellValues[i]);
            max = std::max(max, cellValues[i]);
        }

        avg = avg / static_cast<double>(size);

#pragma omp parallel for reduction(+ : meanDeviation)
        for (int i = 0; i < size; i++) {
            meanDeviation += std::abs(cellValues[i] - avg);
        }
        meanDeviation = meanDeviation / static_cast<double>(size);
        return {avg, min, max, meanDeviation};
    }

    TemperatureData computeStatistics(const vector_type_float &cellValues) {
        const size_t size = cellValues.size();
        float avg = 0.0;
        float min = std::numeric_limits<float>::max();
        float max = std::numeric_limits<float>::min();
        float meanDeviation = 0.0;

#pragma omp parallel for reduction(+ : avg) reduction(min : min) reduction(max : max)
        for (int i = 0; i < size; i++) {
            avg += cellValues[i];
            min = std::min(min, cellValues[i]);
            max = std::max(max, cellValues[i]);
        }

        avg = avg / static_cast<float>(size);

#pragma omp parallel for reduction(+ : meanDeviation)
        for (int i = 0; i < size; i++) {
            meanDeviation += std::abs(cellValues[i] - avg);
        }
        meanDeviation = meanDeviation / static_cast<float>(size);
        return {avg, min, max, meanDeviation};
    }

} // namespace hpc::heat
