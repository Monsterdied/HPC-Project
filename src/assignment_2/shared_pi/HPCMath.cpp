/**
 * @file HPCMath.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "HPCMath.h"

namespace hpc {

    double detail::phi(const double x) {
        // TODO: Implement as you probably want to use this within your atan function
        throw std::runtime_error("TODO: Your task :)");
    }

    double parallel::atanCritical(double x) {
        // TODO: Implement the atan using OpenMP Critical
        throw std::runtime_error("TODO: Your task :)");
    }

    double parallel::atanReduction(double x) {
        // TODO: Implement the atan using an OpenMP Reduction
        throw std::runtime_error("TODO: Your task :)");
    }

    double serial::atan(double x) {
        // TODO: Implement the atan using Serial Execution
        throw std::runtime_error("TODO: Your task :)");
    }

    double pi(const std::function<double(double)> &atan) {
        //TODO: Implement a function approximating PI using your arctan function
        throw std::runtime_error("TODO: Your task :)");
    }
} // namespace hpc