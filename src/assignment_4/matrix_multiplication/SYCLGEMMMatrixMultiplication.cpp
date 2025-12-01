/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

constexpr size_t BK = 8;
constexpr size_t BM = 64;
constexpr size_t BN = 64;
constexpr size_t TM = 8;
constexpr size_t NUM_THREADS = (BM * BN) / TM;

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

void SYCLGEMMMatrixMultiplication::gemm() {
    sycl::queue q;

    size_t size_a = _m * _k;
    size_t size_b = _k * _n;
    size_t size_c = _m * _n;

    float* d_A = _inputA.data();
    float* d_B = _inputB.data();
    float* d_C = _outputC.data();

    int m = _m;
    int n = _n;
    int k = _k;

    sycl::range<2> local_range(BN / TM, BM); 
    sycl::range<2> global_range(n / TM, m);

    q.submit([&](sycl::handler &cgh) {

        sycl::local_accessor<float, 1> As(sycl::range<1>(BM * BK), cgh);
        sycl::local_accessor<float, 1> Bs(sycl::range<1>(BK * BN), cgh);

        cgh.parallel_for(sycl::nd_range<2>(global_range, local_range), [=](sycl::nd_item<2> item) {
            const size_t global_row = item.get_group(1) * BM; 
            const size_t global_col = item.get_group(0) * BN;
            const size_t local_row = item.get_local_id(1);
            const size_t local_col = item.get_local_id(0);
            const size_t tid = local_col * BM + local_row;

            const size_t innerRowA = tid % BM;
            const size_t innerColA = tid / BM;
            const size_t innerRowB = tid % BK;
            const size_t innerColB = tid / BK;

            float threadResults[TM] = {0.0};
            for (size_t bkIdx = 0; bkIdx < k; bkIdx += BK) {
                As[innerColA * BM + innerRowA] = d_A[(bkIdx + innerColA) * m + innerRowA + global_row];
                Bs[innerColB * BK + innerRowB] = d_B[(innerColB + global_col) * k + (bkIdx + innerRowB)];

                item.barrier(sycl::access::fence_space::local_space);

                for (size_t dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    float val_a = As[dotIdx * BM + local_row];

                    for (int resIdx = 0; resIdx < TM; ++resIdx) {
                        float val_b = Bs[(local_col * TM + resIdx) * BK + dotIdx];
                        threadResults[resIdx] += val_a * val_b;
                    }
                }

                item.barrier(sycl::access::fence_space::local_space);
            }

            for (int i = 0; i < TM; ++i) {
                int curr_col = global_col + local_col * TM + i;
                int curr_row = global_row + local_row;
                
                d_C[curr_col * m + curr_row] = threadResults[i];
            }
        });
    }).wait();

    //q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    //sycl::free(d_A, q);
    //sycl::free(d_B, q);
    //sycl::free(d_C, q);
}