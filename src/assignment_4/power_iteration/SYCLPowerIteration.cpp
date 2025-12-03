/**
 * @file SyclPowerIteration.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 01.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "SYCLPowerIteration.h"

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
    // Explicitly using cl::sycl to resolve namespace issues with AdaptiveCpp/hipSYCL
    
    const size_t n = static_cast<size_t>(std::sqrt(_matrix.size()));
    if (n == 0) return;
    //context ctx = q.get_context();
    //q.copy(_matrix.data(), _matrix_d, _matrix.size());
    q.copy(_x.data(), _x_d, n);//.wait();
    // --- 3. Submit the kernel (Device-side computation) ---
    q.submit([&](sycl::handler& cgh) {
        // The pointers A_d, x_d, c_d are passed directly to the kernel
        sycl::range<1> global_range(n);
        // The kernel computes c_d[j] = A_d[j,:] * x_d[:]
        cgh.parallel_for(global_range, [=, this](sycl::id<1> j_id) {
            const size_t j = j_id[0];
            double sum = 0.0;
            
            for (size_t i = 0; i < n; ++i) {
                sum += _matrix_d[j * n + i] * _x_d[i];
            }
            _c_d[j] = sum;
        });
    }).wait();
    q.copy(_c_d, _c.data(), n); 
    q.wait();
}
