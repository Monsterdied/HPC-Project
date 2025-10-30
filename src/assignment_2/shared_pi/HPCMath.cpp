/**
 * @file HPCMath.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "HPCMath.h"

const double N = 1000; // Precision

namespace hpc {

    double detail::phi(const double x) {
      return 1.0 / (1.0 + x * x);
    }

    double parallel::atanCritical(double x) {
        // TODO: Implement the atan using OpenMP Critical
        // throw std::runtime_error("TODO: Your task :)");
        return 0.0;
    }

    double parallel::atanReduction(double x) {
        // TODO: Implement the atan using an OpenMP Reduction
        // throw std::runtime_error("TODO: Your task :)");
        return 0.0;
    }

    double serial::atan(double x) {
      double h = x/N;
      double half_h = h/2.0;
      double result = 0.0;
      for(int i = 0; i < N; i++){
        result += detail::phi(h * i + half_h) * h;
      }
      return result;
    }

    double pi(const std::function<double(double)> &atan) {
      return 4*atan(1);
    }
} // namespace hpc
