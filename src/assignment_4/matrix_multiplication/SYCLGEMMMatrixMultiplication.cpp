/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEMMMatrixMultiplication.h"

constexpr size_t BM = 128;
constexpr size_t BN = 128;
constexpr size_t BK = 16;
constexpr size_t TM = 8;
constexpr size_t TN = 4;
constexpr size_t NUM_THREADS = 128;
constexpr size_t WN = 64;
constexpr size_t WM = 64;
constexpr size_t WNITER = 4; //WMITER is 1 so it doesn't need explicit loops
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

            const size_t warpRow = warpId % (BM / WM);
            const size_t warpCol = warpId / (BM / WM);
            const size_t threadRowInWarp = laneId % (WM / TM);
            const size_t threadColInWarp = laneId / (WM / TM);

            //const int threadRow = (warpId % (BM / WM)) * (WM / TM) + (laneId % (WM / TM));
            //const int threadCol = (warpId / (BM / WM)) * (WN / TN) + (laneId / (WM / TM));
            //const size_t local_row = threadRow * TM;
            //const size_t local_col = threadCol * TN;

            //const size_t innerRowA = tid % BM;
            //const size_t innerColA = tid / BM;
            //const size_t innerRowB = tid % BK;
            //const size_t innerColB = tid / BK;

            float threadResults[WNITER * TM * TN] = {0.0};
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

                for(int i=0; i<4; ++i) {
                     size_t t_idx = tid + i * NUM_THREADS;
                     size_t row = t_idx % (BM/4); 
                     size_t col = t_idx / (BM/4);
                     As_vec[t_idx] = A_vec[(bkIdx + col) * (m/4) + (global_row/4 + row)];
                }

                for(int i=0; i<4; ++i) {
                     size_t t_idx = tid + i * NUM_THREADS;
                     size_t row = t_idx % (BK/4);
                     size_t col = t_idx / (BK/4);
                     Bs_vec[t_idx] = B_vec[(global_col + col) * (k/4) + (bkIdx/4 + row)];
                }

                item.barrier(sycl::access::fence_space::local_space);

                #pragma unroll
                for (size_t dotIdx = 0; dotIdx < BK; ++dotIdx) {

                    size_t wRow = warpRow * WM + threadRowInWarp * TM;
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) regM[i] = As[dotIdx * BM + wRow + i];

                    #pragma unroll
                    for (size_t wIdx = 0; wIdx < WNITER; ++wIdx) {
                        
                        size_t wCol = warpCol * WN + wIdx * (WN/WNITER) + threadColInWarp * TN;
                        #pragma unroll
                        for (int i = 0; i < TN; ++i) regN[i] = Bs[(wCol + i) * BK + dotIdx];

                        int loadOffset = wIdx * (TM * TN);
                        #pragma unroll
                        for (int m = 0; m < TM; ++m) {
                            #pragma unroll
                            for (int n = 0; n < TN; ++n) {
                                threadResults[loadOffset + m*TN + n] += regM[m] * regN[n];
                            }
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
           
           #pragma unroll
           for (size_t wIter = 0; wIter < WNITER; ++wIter) {
                size_t tRow = warpRow * WM + threadRowInWarp * TM;
                size_t tCol = warpCol * WN + wIter * (WN/WNITER) + threadColInWarp * TN;
                int resOffset = wIter * (TM * TN);

                #pragma unroll
                for (size_t n = 0; n < TN; ++n) {
                    size_t row = global_row + tRow;
                    size_t col = global_col + tCol + n;
                    
                    sycl::float4 vec1;
                    vec1.x() = threadResults[resOffset + 0*TN + n];
                    vec1.y() = threadResults[resOffset + 1*TN + n];
                    vec1.z() = threadResults[resOffset + 2*TN + n];
                    vec1.w() = threadResults[resOffset + 3*TN + n];
                    C_vec[col * (m/4) + (row/4)] = vec1;
                    
                    sycl::float4 vec2;
                    vec2.x() = threadResults[resOffset + 4*TN + n];
                    vec2.y() = threadResults[resOffset + 5*TN + n];
                    vec2.z() = threadResults[resOffset + 6*TN + n];
                    vec2.w() = threadResults[resOffset + 7*TN + n];  
                    C_vec[col * (m/4) + (row/4) + 1] = vec2;
                }
            }
        });
    }).wait();

    //q.memcpy(_outputC.data(), d_C, size_c * sizeof(double)).wait();

    //sycl::free(d_A, q);
    //sycl::free(d_B, q);
    //sycl::free(d_C, q);
}