/**
 * @file AVXMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * The Double SIMD MatrixMultiplication is based on the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "AVXMatrixMultiplication.h"
#include <iostream>

void print256_pd(__m256d var){
  double val[4];
  memcpy(val, &var, sizeof(val));
    printf("%.6f %.6f %.6f %.6f \n",
         val[0], val[1], val[2], val[3]);
}

template <>
MatrixMultiplication<double, 32>::vector_type AVXMatrixMultiplication<double>::operator()() {

    // Rough code for avx512
    // for(int b_x = 0; b_x < _n; b_x+=8){
    //   for(int a_y = 0; a_y < _m; a_y+=8){
    //     __m512d c[8];
    //     for (int iter = 0; iter < 8; ++iter)
    //       c[iter] = _mm512_load_pd(&_outputC[a_y + (b_x + iter) * _m]);
    //
    //     for (int a_x = 0; a_x < _k; ++a_x) {
    //       __m512d a_vec = _mm512_load_pd(&_inputA[a_y + a_x * _m]);
    //
    //       __m512d b0 = _mm512_set1_pd(_inputB[a_x + (b_x + 0) * k]);
    //       __m512d b1 = _mm512_set1_pd(_inputB[a_x + (b_x + 1) * k]);
    //       __m512d b2 = _mm512_set1_pd(_inputB[a_x + (b_x + 2) * k]);
    //       __m512d b3 = _mm512_set1_pd(_inputB[a_x + (b_x + 3) * k]);
    //       __m512d b4 = _mm512_set1_pd(_inputB[a_x + (b_x + 4) * k]);
    //       __m512d b5 = _mm512_set1_pd(_inputB[a_x + (b_x + 5) * k]);
    //       __m512d b6 = _mm512_set1_pd(_inputB[a_x + (b_x + 6) * k]);
    //       __m512d b7 = _mm512_set1_pd(_inputB[a_x + (b_x + 7) * k]);
    //
    //       c[0] = _mm512_fmadd_pd(a_vec, b0, c[0]);
    //       c[1] = _mm512_fmadd_pd(a_vec, b1, c[1]);
    //       c[2] = _mm512_fmadd_pd(a_vec, b2, c[2]);
    //       c[3] = _mm512_fmadd_pd(a_vec, b3, c[3]);
    //       c[4] = _mm512_fmadd_pd(a_vec, b4, c[4]);
    //       c[5] = _mm512_fmadd_pd(a_vec, b5, c[5]);
    //       c[6] = _mm512_fmadd_pd(a_vec, b6, c[6]);
    //       c[7] = _mm512_fmadd_pd(a_vec, b7, c[7]);
    //     }
    //
    //     for (int iter = 0; iter < 8; ++iter)
    //       _mm512_store_pd(&_outputC[a_y + (b_x + iter) * _m], c[iter]);
    //   }
    // }

    // Rough code for avx2
    for(int sn = 0; sn < _n; sn += 16)
    for(int sm = 0; sm < _m; sm += 16)
    for(int sk = 0; sk < _k; sk += 16)
    {
  
    for(int b_x = sn; b_x < sn+16; b_x += 4){
      for(int a_y = sm; a_y < sm+16; a_y += 4){
        __m256d c[4];
        for(int iter = 0; iter < 4; iter++)
          c[iter] = _mm256_load_pd(&_outputC[a_y + (b_x + iter) * _m]);

        for(int a_x = sk; a_x < sk+16; a_x++){
          __m256d a_vec = _mm256_load_pd(&_inputA[a_y + a_x * _m]);

          __m256d b0 = _mm256_set1_pd(_inputB[a_x + (b_x + 0) * _k]);
          __m256d b1 = _mm256_set1_pd(_inputB[a_x + (b_x + 1) * _k]);
          __m256d b2 = _mm256_set1_pd(_inputB[a_x + (b_x + 2) * _k]);
          __m256d b3 = _mm256_set1_pd(_inputB[a_x + (b_x + 3) * _k]);

          c[0] = _mm256_fmadd_pd(a_vec, b0, c[0]);
          c[1] = _mm256_fmadd_pd(a_vec, b1, c[1]);
          c[2] = _mm256_fmadd_pd(a_vec, b2, c[2]);
          c[3] = _mm256_fmadd_pd(a_vec, b3, c[3]);
        }
        for(int iter = 0; iter < 4; iter++){
          _mm256_store_pd(&_outputC[a_y + (b_x + iter) * _m], c[iter]);
        }
      }
    }

    }

    return this->_outputC;
}

template <>
MatrixMultiplication<float, 32>::vector_type AVXMatrixMultiplication<float>::operator()() {
    //Right now for only 256 wide simd registers
    for(int b_x = 0; b_x < _n; b_x += 8){
      for(int a_y = 0; a_y < _m; a_y += 8){
        __m256 c[8];
        for(int iter = 0; iter < 8; iter++)
          c[iter] = _mm256_load_ps(&_outputC[a_y + (b_x + iter) * _m]);

        for(int a_x = 0; a_x < _k; a_x++){
          __m256 a_vec = _mm256_load_ps(&_inputA[a_y + a_x * _m]);

          __m256 b0 = _mm256_set1_ps(_inputB[a_x + (b_x + 0) * _k]);
          __m256 b1 = _mm256_set1_ps(_inputB[a_x + (b_x + 1) * _k]);
          __m256 b2 = _mm256_set1_ps(_inputB[a_x + (b_x + 2) * _k]);
          __m256 b3 = _mm256_set1_ps(_inputB[a_x + (b_x + 3) * _k]);
          __m256 b4 = _mm256_set1_ps(_inputB[a_x + (b_x + 4) * _k]);
          __m256 b5 = _mm256_set1_ps(_inputB[a_x + (b_x + 5) * _k]);
          __m256 b6 = _mm256_set1_ps(_inputB[a_x + (b_x + 6) * _k]);
          __m256 b7 = _mm256_set1_ps(_inputB[a_x + (b_x + 7) * _k]);

          c[0] = _mm256_fmadd_ps(a_vec, b0, c[0]);
          c[1] = _mm256_fmadd_ps(a_vec, b1, c[1]);
          c[2] = _mm256_fmadd_ps(a_vec, b2, c[2]);
          c[3] = _mm256_fmadd_ps(a_vec, b3, c[3]);
          c[4] = _mm256_fmadd_ps(a_vec, b4, c[4]);
          c[5] = _mm256_fmadd_ps(a_vec, b5, c[5]);
          c[6] = _mm256_fmadd_ps(a_vec, b6, c[6]);
          c[7] = _mm256_fmadd_ps(a_vec, b7, c[7]);
        }
        for(int iter = 0; iter < 8; iter++){
          _mm256_store_ps(&_outputC[a_y + (b_x + iter) * _m], c[iter]);
        }
      }
    }
    return this->_outputC;
}
