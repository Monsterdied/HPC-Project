/**
 * @file SYCLGEBPMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEBPMatrixMultiplication.h"

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 16;
constexpr int TM = 8;
constexpr int TN = 8;
constexpr int PAD = 4;
constexpr int TOTAL_THREADS = (BM / TM) * (BN / TN);

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEBPMatrixMultiplication::operator()() {
    gemm();
    _q.memcpy(_outputC.data(), _d_C, _m * _n * sizeof(float)).wait();
    return _outputC;
}

SYCLGEBPMatrixMultiplication::SYCLGEBPMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    _d_A = sycl::malloc_device<float>(_m * _k, _q);
    _d_B = sycl::malloc_device<float>(_k * _n, _q);
    _d_C = sycl::malloc_device<float>(_m * _n, _q);

    _q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float));
    _q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float));
    _q.memset(_d_C, 0, _m * _n * sizeof(float));
    _q.wait();
}

SYCLGEBPMatrixMultiplication::~SYCLGEBPMatrixMultiplication() {
    sycl::free(_d_A, _q);
    sycl::free(_d_B, _q);
    sycl::free(_d_C, _q);
}

void SYCLGEBPMatrixMultiplication::compute_only() {
    gemm();
}

void SYCLGEBPMatrixMultiplication::gemm() {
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

        sycl::local_accessor<sycl::float4, 1> As(sycl::range<1>((BM * BK) / 4), h);
        sycl::local_accessor<float, 1> Bs(sycl::range<1>(BK * (BN + PAD)), h);

        h.parallel_for(kernel_range, [=](sycl::nd_item<2> item) {
            
            const int threadRow = item.get_local_id(1); 
            const int threadCol = item.get_local_id(0);
            const int tid = item.get_local_linear_id();

            const int cRow = item.get_group(1) * BM;
            const int cCol = item.get_group(0) * BN;

            sycl::float4 threadResults[TM * (TN / 4)] = { {0.0f, 0.0f, 0.0f, 0.0f} };
            
            sycl::float4 regA[TM / 4];
            //float reg_B[TN];

            int innerRowA = tid % (BM / 4); 
            int innerColA = tid / (BM / 4);

            int innerColB = tid / 2;      
            int innerAuxB = tid % 2;      
            int innerRowB = innerAuxB * 4;

            for (int bkIdx = 0; bkIdx < k; bkIdx += BK) {
                const sycl::float4* A_ptr_vec = reinterpret_cast<const sycl::float4*>(d_A);
                const sycl::float4* B_ptr_vec = reinterpret_cast<const sycl::float4*>(d_B);

                #pragma unroll
                for(int l = 0; l < 2; ++l) {

                    int load_tid = tid + l * TOTAL_THREADS;
                    int innerRowA = load_tid % (BM / 4); 
                    int innerColA = load_tid / (BM / 4);

                    int idxA = (bkIdx + innerColA) * (m / 4) + (cRow / 4) + innerRowA;
                    As[load_tid] = A_ptr_vec[idxA];

                    int innerColB = load_tid / 4;      
                    int innerAuxB = load_tid % 4;      
                    int innerRowB = innerAuxB * 4;

                    int idxB = (cCol + innerColB) * (k / 4) + (bkIdx / 4) + innerAuxB;
                    
                    sycl::float4 valB = B_ptr_vec[idxB];
                    float* val_B_s = reinterpret_cast<float*>(&valB);
                    
                    Bs[(innerRowB + 0) * (BN + PAD) + innerColB] = val_B_s[0];
                    Bs[(innerRowB + 1) * (BN + PAD) + innerColB] = val_B_s[1];
                    Bs[(innerRowB + 2) * (BN + PAD) + innerColB] = val_B_s[2];
                    Bs[(innerRowB + 3) * (BN + PAD) + innerColB] = val_B_s[3];
                }

                sycl::group_barrier(item.get_group());

                #pragma unroll
                for (int dotIdx = 0; dotIdx < BK; ++dotIdx) {
                    
                    int A_read_idx = (dotIdx * BM + threadRow * TM) / 4;
                    regA[0] = As[A_read_idx + 0];
                    regA[1] = As[A_read_idx + 1];

                    int b_offset = dotIdx * (BN + PAD) + threadCol * TN;

                    const sycl::float4* Bs_vec_ptr = reinterpret_cast<const sycl::float4*>(&Bs[b_offset]);

                    sycl::float4 b_vec0 = Bs_vec_ptr[0];
                    sycl::float4 b_vec1 = Bs_vec_ptr[1];

                    #pragma unroll
                    for (int i = 0; i < 2; ++i) { 
                        sycl::float4 a_vec = regA[i];
                        
                        float a_val = a_vec.x(); 
                        threadResults[(i*4 + 0) * 2 + 0] += a_val * b_vec0;
                        threadResults[(i*4 + 0) * 2 + 1] += a_val * b_vec1;

                        a_val = a_vec.y();
                        threadResults[(i*4 + 1) * 2 + 0] += a_val * b_vec0;
                        threadResults[(i*4 + 1) * 2 + 1] += a_val * b_vec1;

                        a_val = a_vec.z();
                        threadResults[(i*4 + 2) * 2 + 0] += a_val * b_vec0;
                        threadResults[(i*4 + 2) * 2 + 1] += a_val * b_vec1;

                        a_val = a_vec.w();
                        threadResults[(i*4 + 3) * 2 + 0] += a_val * b_vec0;
                        threadResults[(i*4 + 3) * 2 + 1] += a_val * b_vec1;
                    }
                }
                sycl::group_barrier(item.get_group());
            }

            sycl::float4* C_vec_ptr = reinterpret_cast<sycl::float4*>(d_C);

            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int globalCol = cCol + threadCol * TN + j;
                int globalRow = cRow + threadRow * TM;

                int b_chunk = j / 4;
                int b_lane  = j % 4;
                
                sycl::float4 v0, v1;
                float* v0_arr = reinterpret_cast<float*>(&v0);
                float* v1_arr = reinterpret_cast<float*>(&v1);

                #pragma unroll
                for(int wbIdx=0; wbIdx<4; ++wbIdx) v0_arr[wbIdx] = reinterpret_cast<float*>(&threadResults[(wbIdx) * 2 + b_chunk])[b_lane];
                #pragma unroll
                for(int wbIdx=0; wbIdx<4; ++wbIdx) v1_arr[wbIdx] = reinterpret_cast<float*>(&threadResults[(wbIdx+4) * 2 + b_chunk])[b_lane];

                int wbFinal = (globalCol * m + globalRow) / 4;
                C_vec_ptr[wbFinal] = v0;
                C_vec_ptr[wbFinal + 1] = v1;
            }
        });
    }).wait();
}