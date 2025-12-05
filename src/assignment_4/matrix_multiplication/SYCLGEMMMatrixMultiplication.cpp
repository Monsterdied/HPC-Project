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

void SYCLGEMMMatrixMultiplication::gemm() {
    float* d_A = _d_B;
    float* d_B = _d_A;
    float* d_C = _d_C;

    int m = _n; 
    int n = _m;
    int k = _k;

    auto local_range = sycl::range<2>(NUM_THREADS, 1);
    auto global_range = sycl::range<2>(NUM_THREADS * n/BN, m/BM);

    _q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> A_tile(sycl::range<2>(BM, BK), h);
        sycl::local_accessor<float, 2> B_tile(sycl::range<2>(BK, BN), h);

        h.parallel_for(sycl::nd_range<2>(global_range, local_range), [=](sycl::nd_item<2> item) {
            int tid = item.get_local_id(0);
            int gx = item.get_group(0);
            int gy = item.get_group(1); 

            float threadResults[TM * TN] = {0.0f};
            float regA[TM];
            float regB[TN];

            int tcol = tid % (BN / TN);
            int trow = (tid / (BN / TN)) * TM;

            int blockRow = gy * BM;
            int blockCol = gx * BN;

            auto* A_ptr_vec = reinterpret_cast<const sycl::float4*>(d_A);
            auto* B_ptr_vec = reinterpret_cast<const sycl::float4*>(d_B);

            for (int tileIdx = 0; tileIdx < k; tileIdx += BK) {

                int innerRowA = tid / (BK/4);
                int innerColA = tid % (BK/4);

                int idxA = ((blockRow + innerRowA) * k + tileIdx) / 4 + innerColA;
                
                sycl::float4 a_val = A_ptr_vec[idxA];

                A_tile[innerRowA][innerColA * 4 + 0] = a_val.x();
                A_tile[innerRowA][innerColA * 4 + 1] = a_val.y();
                A_tile[innerRowA][innerColA * 4 + 2] = a_val.z();
                A_tile[innerRowA][innerColA * 4 + 3] = a_val.w();

                int innerRowB = tid / 32;
                int innerColB = tid % 32;
                
                int idxB = ((tileIdx + innerRowB) * n + blockCol) / 4 + innerColB;

                sycl::float4 b_val = B_ptr_vec[idxB];

                B_tile[innerRowB][innerColB * 4 + 0] = b_val.x();
                B_tile[innerRowB][innerColB * 4 + 1] = b_val.y();
                B_tile[innerRowB][innerColB * 4 + 2] = b_val.z();
                B_tile[innerRowB][innerColB * 4 + 3] = b_val.w();

                item.barrier(sycl::access::fence_space::local_space);

                #pragma unroll
                for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    
                    #pragma unroll
                    for (int loadA = 0; loadA < TM; ++loadA) {
                        regA[loadA] = A_tile[trow + loadA][dotIdx];
                    }

                    #pragma unroll
                    for (int loadB = 0; loadB < TN; ++loadB) {
                        regB[loadB] = B_tile[dotIdx][tcol + loadB];
                    }

                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            threadResults[i * TN + j] += regA[i] * regB[j];
                        }
                    }
                }
                
                item.barrier(sycl::access::fence_space::local_space);
            }

            #pragma unroll
            for (int wbIdx = 0; wbIdx < TM; ++wbIdx) {
                #pragma unroll
                for (int innerWbIdx = 0; innerWbIdx < TN; ++innerWbIdx) {
                    int cur_row = blockRow + trow + wbIdx;
                    int cur_col = blockCol + tcol + innerWbIdx;
                    d_C[cur_row * n + cur_col] += threadResults[wbIdx * TN + innerWbIdx];
                }
            }
        });
    }).wait();

    //_q.memcpy(_outputC.data(), d_C, m * n * sizeof(float)).wait();
}