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
    //     for(int b_x = 0; b_x < _n; b_x++){
    // for(int a_x = 0; a_x < _k; a_x++){
    //       __m512d b;
    //       b = _mm512_set1_pd(_inputB[a_x + b_x * _k]);
    //   for(int a_y = 0; a_y < _m; a_y+=8){
    //     __m512d a;
    //     a = _mm512_load_pd(&_inputA[a_y + a_x * _m]);
    //       __m512d c;
    //       c = _mm512_load_pd(&_outputC[a_y + b_x * _m]);
    //       _mm512_fmadd_pd(a,b,c);
    //       _mm512_store_pd(&_outputC[a_y + b_x * _m], c);
    //     }
    //   }
    // }

    // Code for 256 wide simd
    // printf("Running with: _k: %d, _m: %d, _n: %d", _k, _m, _n);
        for(int b_x = 0; b_x < _n; b_x++){
    for(int a_x = 0; a_x < _k; a_x++){
          __m256d b;
          b = _mm256_set1_pd(_inputB[a_x + b_x * _k]);
      for(int a_y = 0; a_y < _m; a_y+=4){
        __m256d a;
        a = _mm256_load_pd(&_inputA[a_y + a_x * _m]);
          __m256d c;
          c = _mm256_load_pd(&_outputC[a_y + b_x * _m]);
          c = _mm256_fmadd_pd(a,b,c);
          _mm256_store_pd(&_outputC[a_y + b_x * _m], c);
        }
      }
    }

    return this->_outputC;
}

template <>
MatrixMultiplication<float, 32>::vector_type AVXMatrixMultiplication<float>::operator()() {
    //Right now for only 256 wide simd registers
        for(int b_x = 0; b_x < _n; b_x++){
    for(int a_x = 0; a_x < _k; a_x++){
          __m256 b;
          b = _mm256_set1_ps(_inputB[a_x + b_x * _k]);
      for(int a_y = 0; a_y < _m; a_y+=8){
        __m256 a;
        a = _mm256_load_ps(&_inputA[a_y + a_x * _m]);
          __m256 c;
          c = _mm256_load_ps(&_outputC[a_y + b_x * _m]);
          c = _mm256_fmadd_ps(a,b,c);
          _mm256_store_ps(&_outputC[a_y + b_x * _m], c);
        }
      }
    }
    return this->_outputC;
}
