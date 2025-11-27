/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

MatrixMultiplication<double, 32>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

void SYCLGEMMMatrixMultiplication::gemm() {
    sycl::queue q;

    size_t size_a = _m * _k;
    size_t size_b = _k * _n;
    size_t size_c = _m * _n;

    double* d_A = sycl::malloc_device<double>(size_a, q);
    double* d_B = sycl::malloc_device<double>(size_b, q);
    double* d_C = sycl::malloc_device<double>(size_c, q);

    q.memcpy(d_A, _inputA.data(), size_a * sizeof(double)).wait();
    q.memcpy(d_B, _inputB.data(), size_b * sizeof(double)).wait();

    int m = _m;
    int n = _n;
    int k = _k;

    q.parallel_for(sycl::range<2>(n, m), [=](sycl::id<2> idx) {
        int col = idx[0]; // i
        int row = idx[1]; // j

        double sum = 0.0;
        
        // Simple O(N) loop for dot product
        for (int l = 0; l < k; ++l) {
            // Column-Major Indexing:
            // A[row, l] -> A[row + l * m]
            // B[l, col] -> B[l + col * k]
            
            double valA = d_A[row + l * m];
            double valB = d_B[l + col * k];
            sum += valA * valB;
        }

        // C[row, col] -> C[row + col * m]
        d_C[row + col * m] = sum;

    }).wait(); // 5. Wait for the computation to finish

    q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    sycl::free(d_A, q);
    sycl::free(d_B, q);
    sycl::free(d_C, q);
}