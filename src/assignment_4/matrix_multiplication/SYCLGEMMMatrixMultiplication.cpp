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
constexpr size_t BM = 128;
constexpr size_t BN = 128;
constexpr size_t TM = 8;
constexpr size_t TN = 8;
constexpr size_t NUM_THREADS = (BM * BN) / (TM * TN);
constexpr size_t WM = 64;
constexpr size_t WN = 32;
constexpr size_t WARP_SIZE = 32;

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEMMMatrixMultiplication::operator()() {
    gemm();
    return _outputC;
}

SYCLGEMMMatrixMultiplication::SYCLGEMMMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    sycl::queue q;
    
    _d_A = sycl::malloc_device<float>(_m * _k, q);
    _d_B = sycl::malloc_device<float>(_k * _n, q);
    _d_C = _outputC.data();

    q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float)).wait();
    q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float)).wait();
    //q.memset(d_C, 0, _m * _n * sizeof(float)).wait();
}

void SYCLGEMMMatrixMultiplication::gemm() {
    sycl::queue q;

    float* d_A = _d_A;
    float* d_B = _d_B;
    float* d_C = _d_C;

    int m = _m;
    int n = _n;
    int k = _k;

    sycl::range<2> local_range(1, NUM_THREADS); 
    sycl::range<2> global_range(n / BN, (m/BM) * NUM_THREADS);

    q.submit([&](sycl::handler &cgh) {

        sycl::local_accessor<float, 1> As(sycl::range<1>(BM * BK), cgh);
        sycl::local_accessor<float, 1> Bs(sycl::range<1>(BK * BN), cgh);

        cgh.parallel_for(sycl::nd_range<2>(global_range, local_range), [=](sycl::nd_item<2> item) {
            const size_t global_row = item.get_group(1) * BM; 
            const size_t global_col = item.get_group(0) * BN;
            //const size_t local_row = item.get_local_id(1);
            //const size_t local_col = item.get_local_id(0);
            const size_t tid = item.get_local_id(1);

            const size_t warpId = tid / WARP_SIZE;
            const size_t laneId = tid % WARP_SIZE;

            const int threadRow = (warpId % (BM / WM)) * (WM / TM) + (laneId % (WM / TM));
            const int threadCol = (warpId / (BM / WM)) * (WN / TN) + (laneId / (WM / TM));
            const size_t local_row = threadRow * TM;
            const size_t local_col = threadCol * TN;

            //const size_t innerRowA = tid % BM;
            //const size_t innerColA = tid / BM;
            //const size_t innerRowB = tid % BK;
            //const size_t innerColB = tid / BK;

            float threadResults[TM * TN] = {0.0};
            float regM[TM] = {0.0};
            float regN[TN] = {0.0};

            const sycl::float4* A_vec = reinterpret_cast<const sycl::float4*>(d_A);
            const sycl::float4* B_vec = reinterpret_cast<const sycl::float4*>(d_B);
            sycl::float4* As_vec = reinterpret_cast<sycl::float4*>(As.get_multi_ptr<sycl::access::decorated::no>().get());
            sycl::float4* Bs_vec = reinterpret_cast<sycl::float4*>(Bs.get_multi_ptr<sycl::access::decorated::no>().get());

            for (size_t bkIdx = 0; bkIdx < k; bkIdx += BK) {
                //As[innerColA * BM + innerRowA] = d_A[(bkIdx + innerColA) * m + innerRowA + global_row];
                //Bs[innerColB * BK + innerRowB] = d_B[(innerColB + global_col) * k + (bkIdx + innerRowB)];

                /*for (size_t loadOffset = 0; loadOffset < 4; ++loadOffset) {
                    size_t idx, row, col;

                    idx = tid + loadOffset * NUM_THREADS;
                    row = idx % BM;
                    col = idx / BM;
                    As[col * BM + row] = d_A[(bkIdx + col) * m + row + global_row];

                    row = idx % BK;
                    col = idx / BK;
                    Bs[col * BK + row] = d_B[(col + global_col) * k + (bkIdx + row)];
                }*/

                size_t vectors = BM / 4;
                size_t row = tid % vectors;
                size_t col = tid / vectors;

                size_t index = (bkIdx + col) * (m / 4) + (global_row / 4 + row);
                As_vec[tid] = A_vec[index];

                vectors = BK / 4;
                row = tid % vectors;
                col = tid / vectors;

                index = (col + global_col) * (k / 4) + (bkIdx / 4 + row);
                Bs_vec[tid] = B_vec[index];

                item.barrier(sycl::access::fence_space::local_space);

                for (size_t dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    for (size_t i = 0; i < TM; ++i) {
                        regM[i] = As[dotIdx * BM + local_row + i];
                    }

                    for (size_t i = 0; i < TN; ++i) {
                        regN[i] = Bs[(local_col + i) * BK + dotIdx];
                    }

                    for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
                        for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
                            threadResults[resIdxM * TN + resIdxN] += regM[resIdxM] * regN[resIdxN];
                        }
                    }
                }

                item.barrier(sycl::access::fence_space::local_space);
            }

            /*for (int resIdxM = 0; resIdxM < TM; ++resIdxM) {
                for (int resIdxN = 0; resIdxN < TN; ++resIdxN) {
                    d_C[(global_col + local_col + resIdxN) * m + (global_row + local_row + resIdxM)] = threadResults[resIdxM * TN + resIdxN];
                }
            }*/
           sycl::float4* C_vec = reinterpret_cast<sycl::float4*>(d_C);

           for (size_t resIdxN = 0; resIdxN < TN; ++resIdxN) {
            size_t col = global_col + local_col + resIdxN;
            size_t row = global_row + local_row;

            sycl::float4 vec1;
            vec1.x() = threadResults[0 * TN + resIdxN];
            vec1.y() = threadResults[1 * TN + resIdxN];
            vec1.z() = threadResults[2 * TN + resIdxN];
            vec1.w() = threadResults[3 * TN + resIdxN];
            
            size_t vec_idx_1 = col * (m / 4) + (row / 4);
            C_vec[vec_idx_1] = vec1;

            sycl::float4 vec2;
            vec2.x() = threadResults[4 * TN + resIdxN];
            vec2.y() = threadResults[5 * TN + resIdxN];
            vec2.z() = threadResults[6 * TN + resIdxN];
            vec2.w() = threadResults[7 * TN + resIdxN];

            size_t vec_idx_2 = col * (m / 4) + (row / 4) + 1;
            C_vec[vec_idx_2] = vec2;
           }
        });
    }).wait();

    //q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    //sycl::free(d_A, q);
    //sycl::free(d_B, q);
    //sycl::free(d_C, q);
}