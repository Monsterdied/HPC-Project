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

    // Rough code for avx2
    for(int sn = 0; sn < _n; sn += 16)
    for(int sm = 0; sm < _m; sm += 16)
    for(int sk = 0; sk < _k; sk += 16)
    {
  
    for(int b_x = sn; b_x < sn+16; b_x += 8){
      for(int a_y = sm; a_y < sm+16; a_y += 8){
        __m512d c[8];
        for(int iter = 0; iter < 8; iter++)
          c[iter] = _mm512_loadu_pd(&_outputC[a_y + (b_x + iter) * _m]);

        for(int a_x = sk; a_x < sk+16; a_x++){
          __m512d a_vec = _mm512_loadu_pd(&_inputA[a_y + a_x * _m]);
          __m512d b0 = _mm512_set1_pd(_inputB[a_x + (b_x + 0) * _k]);
          __m512d b1 = _mm512_set1_pd(_inputB[a_x + (b_x + 1) * _k]);
          __m512d b2 = _mm512_set1_pd(_inputB[a_x + (b_x + 2) * _k]);
          __m512d b3 = _mm512_set1_pd(_inputB[a_x + (b_x + 3) * _k]);
          __m512d b4 = _mm512_set1_pd(_inputB[a_x + (b_x + 4) * _k]);
          __m512d b5 = _mm512_set1_pd(_inputB[a_x + (b_x + 5) * _k]);
          __m512d b6 = _mm512_set1_pd(_inputB[a_x + (b_x + 6) * _k]);
          __m512d b7 = _mm512_set1_pd(_inputB[a_x + (b_x + 7) * _k]);
          c[0] = _mm512_fmadd_pd(a_vec, b0, c[0]);
          c[1] = _mm512_fmadd_pd(a_vec, b1, c[1]);
          c[2] = _mm512_fmadd_pd(a_vec, b2, c[2]);
          c[3] = _mm512_fmadd_pd(a_vec, b3, c[3]);
          c[4] = _mm512_fmadd_pd(a_vec, b4, c[4]);
          c[5] = _mm512_fmadd_pd(a_vec, b5, c[5]);
          c[6] = _mm512_fmadd_pd(a_vec, b6, c[6]);
          c[7] = _mm512_fmadd_pd(a_vec, b7, c[7]);
        }
        for(int iter = 0; iter < 8; iter++){
          _mm512_storeu_pd(&_outputC[a_y + (b_x + iter) * _m], c[iter]);
        }
      }
    }

    }

    return this->_outputC;
}

template <>
MatrixMultiplication<float, 32>::vector_type AVXMatrixMultiplication<float>::operator()() {
    //Right now for only 256 wide simd registers
    for(int b_x = 0; b_x < _n; b_x += 16){
      for(int a_y = 0; a_y < _m; a_y += 16){
        __m512 c[16];
        for(int iter = 0; iter < 16; iter++)
          c[iter] = _mm512_loadu_ps(&_outputC[a_y + (b_x + iter) * _m]);

        for(int a_x = 0; a_x < _k; a_x++){
          __m512 a_vec = _mm512_loadu_ps(&_inputA[a_y + a_x * _m]);

          __m512 b0 = _mm512_set1_ps(_inputB[a_x + (b_x + 0) * _k]);
          __m512 b1 = _mm512_set1_ps(_inputB[a_x + (b_x + 1) * _k]);
          __m512 b2 = _mm512_set1_ps(_inputB[a_x + (b_x + 2) * _k]);
          __m512 b3 = _mm512_set1_ps(_inputB[a_x + (b_x + 3) * _k]);
          __m512 b4 = _mm512_set1_ps(_inputB[a_x + (b_x + 4) * _k]);
          __m512 b5 = _mm512_set1_ps(_inputB[a_x + (b_x + 5) * _k]);
          __m512 b6 = _mm512_set1_ps(_inputB[a_x + (b_x + 6) * _k]);
          __m512 b7 = _mm512_set1_ps(_inputB[a_x + (b_x + 7) * _k]);
          __m512 b8 = _mm512_set1_ps(_inputB[a_x + (b_x + 8) * _k]);
          __m512 b9 = _mm512_set1_ps(_inputB[a_x + (b_x + 9) * _k]);
          __m512 b10 = _mm512_set1_ps(_inputB[a_x + (b_x + 10) * _k]);
          __m512 b11 = _mm512_set1_ps(_inputB[a_x + (b_x + 11) * _k]);
          __m512 b12 = _mm512_set1_ps(_inputB[a_x + (b_x + 12) * _k]);
          __m512 b13 = _mm512_set1_ps(_inputB[a_x + (b_x + 13) * _k]);
          __m512 b14 = _mm512_set1_ps(_inputB[a_x + (b_x + 14) * _k]);
          __m512 b15 = _mm512_set1_ps(_inputB[a_x + (b_x + 15) * _k]);

          c[0] = _mm512_fmadd_ps(a_vec, b0, c[0]);
          c[1] = _mm512_fmadd_ps(a_vec, b1, c[1]);
          c[2] = _mm512_fmadd_ps(a_vec, b2, c[2]);
          c[3] = _mm512_fmadd_ps(a_vec, b3, c[3]);
          c[4] = _mm512_fmadd_ps(a_vec, b4, c[4]);
          c[5] = _mm512_fmadd_ps(a_vec, b5, c[5]);
          c[6] = _mm512_fmadd_ps(a_vec, b6, c[6]);
          c[7] = _mm512_fmadd_ps(a_vec, b7, c[7]);
          c[8] = _mm512_fmadd_ps(a_vec, b8, c[8]);
          c[9] = _mm512_fmadd_ps(a_vec, b9, c[9]);
          c[10] = _mm512_fmadd_ps(a_vec, b10, c[10]);
          c[11] = _mm512_fmadd_ps(a_vec, b11, c[11]);
          c[12] = _mm512_fmadd_ps(a_vec, b12, c[12]);
          c[13] = _mm512_fmadd_ps(a_vec, b13, c[13]);
          c[14] = _mm512_fmadd_ps(a_vec, b14, c[14]);
          c[15] = _mm512_fmadd_ps(a_vec, b15, c[15]);
        }
        for(int iter = 0; iter < 16; iter++){
          _mm512_storeu_ps(&_outputC[a_y + (b_x + iter) * _m], c[iter]);
        }
      }
    }
    return this->_outputC;
}
