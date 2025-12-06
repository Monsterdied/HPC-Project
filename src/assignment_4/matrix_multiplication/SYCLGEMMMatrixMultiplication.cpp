/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 8;
constexpr int TN = 8;

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

SYCLGEMMMatrixMultiplication::SYCLGEMMMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    _d_A = sycl::malloc_device<float>(_m * _k, _q);
    _d_B = sycl::malloc_device<float>(_k * _n, _q);
    _d_C = sycl::malloc_device<float>(_m * _n, _q);

    _q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float));
    _q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float));
    _q.memset(_d_C, 0, _m * _n * sizeof(float));
    _q.wait();
}

void SYCLGEMMMatrixMultiplication::compute_only() {
    gemm();
}

void SYCLGEMMMatrixMultiplication::gemm() {
    float* d_A = _d_A;
    float* d_B = _d_B;
    float* d_C = _d_C;

    int m = _m; 
    int n = _n;
    int k = _k;

    sycl::range<2> local_range(BN / TN, BM);
    sycl::range<2> global_range(n / TN, m);
    sycl::nd_range<2> kernel_range(global_range, local_range);

    _q.submit([&](sycl::handler& h) {

        sycl::local_accessor<float, 1> As(sycl::range<1>(BM * BK), h);
        sycl::local_accessor<float, 1> Bs(sycl::range<1>(BK * BN), h);

        h.parallel_for(kernel_range, [=](sycl::nd_item<2> item) {
            int tid_m = item.get_local_id(1);
            int tid_n = item.get_local_id(0);
            int global_m = item.get_group(1) * BM + tid_m;
            int global_n = (item.get_group(0) * (BN / TN) + tid_n) * TN;
            int tid_linear = tid_n * BM + tid_m;

            float threadResults[TN] = {0.0f};
            float reg_A;
            float reg_B;

            int rowB = tid_linear % BK;
            int colB = tid_linear / BK;

            for (int bkIdx = 0; bkIdx < k; bkIdx += BK) {

                int innerRowA = item.get_group(1) * BM + tid_m;
                int innerColA = bkIdx + tid_n;
                
                As[tid_n * BM + tid_m] = d_A[innerColA * m + innerRowA];
                
                int innerRowB = bkIdx + rowB;
                int innerColB = item.get_group(0) * BN + colB;
                
                Bs[colB * BK + rowB] = d_B[innerColB * k + innerRowB];

                sycl::group_barrier(item.get_group());

                #pragma unroll
                for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    reg_A = As[dotIdx * BM + tid_m];

                    #pragma unroll
                    for (int resIdx = 0; resIdx < TN; ++resIdx) {
                        int local_col = tid_n * TN + resIdx; 
                        reg_B = Bs[local_col * BK + dotIdx];
                        
                        threadResults[resIdx] += reg_A * reg_B;
                    }
                }

                sycl::group_barrier(item.get_group());
            }

            #pragma unroll
            for (int wb = 0; wb < TN; ++wb) {
                int colC = global_n + wb;
                int rowC = global_m;
                d_C[colC * m + rowC] = threadResults[wb];
            }
        });
    }).wait();

    //_q.memcpy(_outputC.data(), d_C, m * n * sizeof(float)).wait();
}