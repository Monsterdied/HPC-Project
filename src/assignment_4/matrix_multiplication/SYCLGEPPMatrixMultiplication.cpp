/**
 * @file SYCLGEMMMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "SYCLGEPPMatrixMultiplication.h"

MatrixMultiplication<float, 32, USMAllocator<float>>::vector_type SYCLGEPPMatrixMultiplication::operator()() {
    gemm();
    _q.memcpy(_outputC.data(), _d_C, _m * _n * sizeof(float)).wait();
    return _outputC;
}

SYCLGEPPMatrixMultiplication::SYCLGEPPMatrixMultiplication(const int size, const unsigned int seed): MatrixMultiplication(size, seed) {
    _d_A = sycl::malloc_device<float>(_m * _k, _q);
    _d_B = sycl::malloc_device<float>(_k * _n, _q);
    _d_C = sycl::malloc_device<float>(_m * _n, _q);

    _q.memcpy(_d_A, _inputA.data(), _m * _k * sizeof(float));
    _q.memcpy(_d_B, _inputB.data(), _k * _n * sizeof(float));
    _q.memset(_d_C, 0, _m * _n * sizeof(float));
    _q.wait();
}

SYCLGEPPMatrixMultiplication::~SYCLGEPPMatrixMultiplication() {
    sycl::free(_d_A, _q);
    sycl::free(_d_B, _q);
    sycl::free(_d_C, _q);
}

void SYCLGEPPMatrixMultiplication::compute_only() {
    gemm();
}

void SYCLGEPPMatrixMultiplication::gemm() {
    float* d_A = _d_A;
    float* d_B = _d_B;
    float* d_C = _d_C;

    int m = _m; 
    int n = _n;
    int k = _k;
    int panelSize = _panelSize;

    sycl::range<2> local_range(panelSize, panelSize);
    sycl::range<2> global_range(n, m);
    sycl::nd_range<2> kernel_range(global_range, local_range);

    _q.submit([&](sycl::handler& h) {

        sycl::local_accessor<float, 1> As(sycl::range<1>(panelSize * panelSize), h);
        sycl::local_accessor<float, 1> Bs(sycl::range<1>(panelSize * panelSize), h);

        h.parallel_for(kernel_range, [=](sycl::nd_item<2> item) {
            int j = item.get_global_id(0);
            int i = item.get_global_id(1);
            int loc_j = item.get_local_id(0); 
            int loc_i = item.get_local_id(1);

            float sum = 0.0f;

            for (int bkIdx = 0; bkIdx < k; bkIdx += panelSize) {

                As[loc_j * panelSize + loc_i] = d_A[(bkIdx + loc_j) * m + i];
                Bs[loc_j * panelSize + loc_i] = d_B[j * k + (bkIdx + loc_i)];

                sycl::group_barrier(item.get_group());

                for (int dotIdx = 0; dotIdx < panelSize; ++dotIdx) {
                    float a_val = As[dotIdx * panelSize + loc_i]; 
                    float b_val = Bs[loc_j * panelSize + dotIdx];

                    sum += a_val * b_val;
                }

                sycl::group_barrier(item.get_group());
            }

            d_C[j * m + i] = sum;
        });
    }).wait();
}
