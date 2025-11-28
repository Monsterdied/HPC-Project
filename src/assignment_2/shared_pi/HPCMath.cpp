/**
 * @file HPCMath.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "HPCMath.h"


namespace hpc {
    
    int64_t n = 1e6;

    double detail::phi(const double x) {
      return 1.0 / (1.0 + x * x);
    }

    double parallel::atanCritical(double x) {
      double h = x/n;
      double half_h = h/2.0;
      double result = 0.0;
      #pragma omp parallel shared(result), firstprivate(n, half_h, h)
      {
        double local_result = 0.0;
        #pragma omp for
        for(int64_t i = 0; i < n; i++){
          local_result += detail::phi(h * i + half_h) * h;
        }
        #pragma omp critical
        result += local_result;
      }
      return result;
    }

    double parallel::atanReduction(double x) {
      double h = x/n;
      double half_h = h/2.0;
      double result = 0.0;
      #pragma omp parallel for reduction(+:result), firstprivate(n, half_h, h)
      for(int64_t i = 0; i < n; i++){
        result += detail::phi(h * i + half_h) * h;
      }
      return result;
    }

    double serial::atan(double x) {
      double h = x/n;
      double half_h = h/2.0;
      double result = 0.0;
      for(int64_t i = 0; i < n; i++){
        result += detail::phi(h * i + half_h) * h;
      }
      return result;
    }

    double pi(const std::function<double(double)> &atan) {
      return 4*atan(1);
    }
} // namespace hpc
