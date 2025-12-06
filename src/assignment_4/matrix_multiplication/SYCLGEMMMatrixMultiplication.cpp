/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int NUM_THREADS = (BM * BN) / (TM * TN);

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

    sycl::range<2> local_range(BN / TN, BM / TM);
    sycl::range<2> global_range(n / TN, m / TM);
    sycl::nd_range<2> kernel_range(global_range, local_range);

    _q.submit([&](sycl::handler& h) {

        sycl::local_accessor<float, 1> As(sycl::range<1>(BM * BK), h);
        sycl::local_accessor<float, 1> Bs(sycl::range<1>(BK * BN), h);

        h.parallel_for(kernel_range, [=](sycl::nd_item<2> item) {
            
            const int tid_m = item.get_local_id(1); 
            const int tid_n = item.get_local_id(0);
            const int tid_linear = item.get_local_linear_id();

            const int blk_m_offset = item.get_group(1) * BM;
            const int blk_n_offset = item.get_group(0) * BN;

            float threadResults[TM * TN] = {0.0f};

            float reg_A[TM];
            float reg_B[TN];

            for (int bkIdx = 0; bkIdx < k; bkIdx += BK) {
                const int num_threads = (BM * BN) / (TM * TN); // 256

                #pragma unroll
                for (int i = 0; i < (BM * BK) / num_threads; i++) {
                    int load_idx = tid_linear + i * num_threads;
                    
                    int tile_row = load_idx % BM;
                    int tile_col = load_idx / BM;

                    As[load_idx] = d_A[(bkIdx + tile_col) * m + (blk_m_offset + tile_row)];
                }

                #pragma unroll
                for (int i = 0; i < (BK * BN) / num_threads; i++) {
                    int load_idx = tid_linear + i * num_threads;
                    
                    int tile_row = load_idx % BK;
                    int tile_col = load_idx / BK;

                    Bs[load_idx] = d_B[(blk_n_offset + tile_col) * k + (bkIdx + tile_row)];
                }

                sycl::group_barrier(item.get_group());

                #pragma unroll
                for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        int row_in_tile = tid_m * TM + i;
                        reg_A[i] = As[dotIdx * BM + row_in_tile];
                    }

                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        int col_in_tile = tid_n * TN + j;
                        reg_B[j] = Bs[col_in_tile * BK + dotIdx];
                    }

                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            threadResults[i * TN + j] += reg_A[i] * reg_B[j];
                        }
                    }
                }

                sycl::group_barrier(item.get_group());
            }

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    int global_row = blk_m_offset + tid_m * TM + i;
                    int global_col = blk_n_offset + tid_n * TN + j;
                    
                    d_C[global_col * m + global_row] = threadResults[i * TN + j];
                }
            }
        });
    }).wait();

    //_q.memcpy(_outputC.data(), d_C, m * n * sizeof(float)).wait();
}