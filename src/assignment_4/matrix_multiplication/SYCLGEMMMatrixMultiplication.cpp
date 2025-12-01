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

    const size_t BM = 128;
    const size_t BN = 128;
    const size_t BK = 16;
    const size_t TM = 8;
    const size_t TN = 8;
    const size_t padding = 1;

    const size_t threadsPerBlock = (BM * BN) / (TM * TN);

    size_t size_a = _m * _k;
    size_t size_b = _k * _n;
    size_t size_c = _m * _n;

    //double* d_A = sycl::malloc_device<double>(size_a, q); no longer needed with custom allocator
    //double* d_B = sycl::malloc_device<double>(size_b, q);
    //double* d_C = sycl::malloc_device<double>(size_c, q);
    double* d_A = _inputA.data();
    double* d_B = _inputB.data();
    double* d_C = _outputC.data();

    //q.memcpy(d_A, _inputA.data(), size_a * sizeof(double)).wait();
    //q.memcpy(d_B, _inputB.data(), size_b * sizeof(double)).wait();

    int m = _m;
    int n = _n;
    int k = _k;

    sycl::range<2> local_range(1, threadsPerBlock); 
    sycl::range<2> global_range(n / BN, (m / BM) * threadsPerBlock);

    q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<double, 1> As(sycl::range<1>((BM + padding) * BK), cgh);
        sycl::local_accessor<double, 1> Bs(sycl::range<1>((BK + padding) * BN), cgh);

        cgh.parallel_for(sycl::nd_range<2>(global_range, local_range), [=](sycl::nd_item<2> item) {
            
            const int tid = item.get_local_linear_id();

            // 2. Block Offsets
            const int row_offset = item.get_group(1) * BM;
            const int col_offset = item.get_group(0) * BN;

            double threadResults[TM * TN] = {0.0};
            double regM[TM] = {0.0};
            double regN[TN] = {0.0};

            const int threadCol = tid % (BN / TN);
            const int threadRow = tid / (BN / TN);

            const int a_tile_size = BM * BK;
            const int b_tile_size = BK * BN;
            const int iters_a = a_tile_size / threadsPerBlock;
            const int iters_b = b_tile_size / threadsPerBlock;

            for (int bkIdx = 0; bkIdx < k; bkIdx += BK) {

                for (int i = 0; i < iters_a; ++i) {
                    int load_idx = tid + i * threadsPerBlock;
                    int innerRowA = load_idx % BM;
                    int innerColA = load_idx / BM;
                    As[innerRowA + innerColA * (BM + padding)] = d_A[(row_offset + innerRowA) + (bkIdx + innerColA) * m];
                }

                for (int i = 0; i < iters_b; ++i) {
                    int load_idx = tid + i * threadsPerBlock;
                    int innerRowB = load_idx % BK;
                    int innerColB = load_idx / BK;

                    Bs[innerRowB + innerColB * (BK + padding)] = d_B[(bkIdx + innerRowB) + (col_offset + innerColB) * k];
                }

                item.barrier(sycl::access::fence_space::local_space);

                for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    
                    for (int i = 0; i < TM; ++i) {
                        regM[i] = As[(threadRow * TM + i) + dotIdx * (BM + padding)];
                    }

                    for (int i = 0; i < TN; ++i) {
                        regN[i] = Bs[dotIdx + (threadCol * TN + i) * (BK + padding)];
                    }

                    for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
                        for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
                            threadResults[resIdxM * TN + resIdxN] += regM[resIdxM] * regN[resIdxN];
                        }
                    }
                }

                item.barrier(sycl::access::fence_space::local_space);
            }

            for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
                for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
                    int c_row = row_offset + threadRow * TM + resIdxM;
                    int c_col = col_offset + threadCol * TN + resIdxN;

                    d_C[c_row + c_col * m] = threadResults[resIdxM * TN + resIdxN];
                }
            }
        });
    }).wait();

    //q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    //sycl::free(d_A, q);
    //sycl::free(d_B, q);
    //sycl::free(d_C, q);
}