/**
 * @file SyclPowerIteration.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 01.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "SYCLPowerIteration.h"
// include cout iostream
#include <iostream>
using namespace cl; 

SYCLPowerIteration::SYCLPowerIteration(const size_t n, const unsigned long seed) : PowerIteration(n, seed) {
    _matrix_d = sycl::malloc_device<double>(n*n, q);
    _x_d = sycl::malloc_device<double>(n, q);
    _c_d = sycl::malloc_device<double>(n, q);
    q.copy(_matrix.data(), _matrix_d, _matrix.size()).wait();
}
SYCLPowerIteration::~SYCLPowerIteration(){
    sycl::free(_matrix_d, q);
    sycl::free(_x_d, q);
    sycl::free(_c_d, q);
}


void SYCLPowerIteration::matrixVectorMultiply() {
    const size_t n = static_cast<size_t>(std::sqrt(_matrix.size()));
    if (n == 0) return;

    // Copy host vector x to device
    q.copy(_x.data(), _x_d, n).wait();

    // Capture pointers locally to ensure they are captured by value into the lambda
    // (Good practice to avoid 'this' dereferencing issues on device)
    const double* A_d = _matrix_d;
    const double* x_d = _x_d;
    double* c_d = _c_d;

    q.submit([&](sycl::handler& cgh) {
        sycl::range<1> global_range(n);

        cgh.parallel_for(global_range, [=](sycl::id<1> j_id) {
            const size_t j = j_id[0];
            

            sycl::double2 sum_vec = {0.0, 0.0};
            size_t i = 0;

            // 1. Packed Loop: Process 4 elements at a time
            // We ensure we don't go out of bounds by checking i + vec_width <= n
            for (; i + 2 <= n; i += 2) {
                
                // Load 4 values from X
                // We cast the double pointer to a double4 pointer to load chunk
                sycl::double2 x_val { x_d[i], x_d[i+1] };
                
                size_t row_idx = j * n + i;
                sycl::double2 A_val { A_d[row_idx], A_d[row_idx+1] };
                //sycl::double2 x_val = *reinterpret_cast<const sycl::double2*>(&x_d[i]);
                
                // Load 4 values from Matrix Row
                //sycl::double2 A_val = *reinterpret_cast<const sycl::double2*>(&A_d[j * n + i]);

                // Vectorized Multiply-Add (FMA)
                // This computes: sum_vec += A_val * x_val (component-wise)
                sum_vec += A_val * x_val;
            }

            // 2. Horizontal Reduction: Sum the components of the vector
            double sum = sum_vec[0] + sum_vec[1];
            // 3. Remainder Loop: Handle the remaining elements (if n is not divisible by 4)
            for (; i < n; ++i) {
                sum += A_d[j * n + i] * x_d[i];
            }

            c_d[j] = sum;
        });
    }).wait();

    // Copy result back to host
    q.copy(_c_d, _c.data(), n); 
    q.wait();
}