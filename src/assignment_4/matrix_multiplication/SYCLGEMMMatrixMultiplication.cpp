/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

MatrixMultiplication<double, 32, USMAllocator<double>>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

void SYCLGEMMMatrixMultiplication::gemm() {
    sycl::queue q;

    size_t size_a = _m * _k;
    size_t size_b = _k * _n;
    size_t size_c = _m * _n;

    double* d_A = _inputA.data();
    double* d_B = _inputB.data();
    double* d_C = _outputC.data();

    int m = _m;
    int n = _n;
    int k = _k;

    sycl::range<2> local_range(32, 32); 
    sycl::range<2> global_range(m, n);

    q.submit([&](sycl::handler &cgh) {
        cgh.parallel_for(sycl::nd_range<2>(global_range, local_range), [=](sycl::nd_item<2> item) {
            const size_t x = item.get_global_id(1); 
            const size_t y = item.get_global_id(0);

            double sum = 0.0;
            for (int i = 0; i < k; ++i) {
                sum += d_A[i * m + y] * d_B[x * k + i];
            }
            d_C[x * m + y] = sum;
        });
    }).wait();

    //q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    //sycl::free(d_A, q);
    //sycl::free(d_B, q);
    //sycl::free(d_C, q);
}