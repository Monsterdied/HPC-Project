/**
 * @file AVXMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * The Double SIMD MatrixMultiplication is based on the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "AVXMatrixMultiplication.h"
//#include <//likwid.h>
#include <iostream>

void print256_pd(__m256d var){
  double val[4];
  memcpy(val, &var, sizeof(val));
    printf("%.6f %.6f %.6f %.6f \n",
         val[0], val[1], val[2], val[3]);
}

template <>
void AVXMatrixMultiplication<double>::gebp(int innerK, double* innerA, double* innerB, double* innerC) {
  __m512d c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15;
  __builtin_assume_aligned(innerA, 64);
  __builtin_assume_aligned(innerB, 64);
  __builtin_assume_aligned(innerC, 64);

  c0 = _mm512_setzero_pd(); c1 = _mm512_setzero_pd(); c2 = _mm512_setzero_pd(); c3 = _mm512_setzero_pd();
  c4 = _mm512_setzero_pd(); c5 = _mm512_setzero_pd(); c6 = _mm512_setzero_pd(); c7 = _mm512_setzero_pd();
  c8 = _mm512_setzero_pd(); c9 = _mm512_setzero_pd(); c10 = _mm512_setzero_pd(); c11 = _mm512_setzero_pd();
  c12 = _mm512_setzero_pd(); c13 = _mm512_setzero_pd(); c14 = _mm512_setzero_pd(); c15 = _mm512_setzero_pd();

  __m512d a1_k0, a2_k0, a1_k1, a2_k1;
  __m512d b0, b1, b2, b3, b4, b5, b6, b7;

  //loop is unrolled with a factor of 2
  for (int k = 0; k < innerK; k+=2) {

    a1_k0 = _mm512_load_pd(&innerA[0]);
    a2_k0 = _mm512_load_pd(&innerA[8]);
    a1_k1 = _mm512_load_pd(&innerA[16]);
    a2_k1 = _mm512_load_pd(&innerA[24]);

    b0 = _mm512_set1_pd(innerB[0]);
    b1 = _mm512_set1_pd(innerB[1]);
    b2 = _mm512_set1_pd(innerB[2]);
    b3 = _mm512_set1_pd(innerB[3]);

    c0 = _mm512_fmadd_pd(a1_k0, b0, c0);
    c1 = _mm512_fmadd_pd(a1_k0, b1, c1);
    c2 = _mm512_fmadd_pd(a1_k0, b2, c2);
    c3 = _mm512_fmadd_pd(a1_k0, b3, c3);
    c8 = _mm512_fmadd_pd(a2_k0, b0, c8);
    c9 = _mm512_fmadd_pd(a2_k0, b1, c9);
    c10 = _mm512_fmadd_pd(a2_k0, b2, c10);
    c11 = _mm512_fmadd_pd(a2_k0, b3, c11);

    __m512d b0_k1 = _mm512_set1_pd(innerB[8]);
    __m512d b1_k1 = _mm512_set1_pd(innerB[9]);
    __m512d b2_k1 = _mm512_set1_pd(innerB[10]);
    __m512d b3_k1 = _mm512_set1_pd(innerB[11]);

    b4 = _mm512_set1_pd(innerB[4]);
    b5 = _mm512_set1_pd(innerB[5]);
    b6 = _mm512_set1_pd(innerB[6]);
    b7 = _mm512_set1_pd(innerB[7]);

    c4 = _mm512_fmadd_pd(a1_k0, b4, c4);
    c5 = _mm512_fmadd_pd(a1_k0, b5, c5);
    c6 = _mm512_fmadd_pd(a1_k0, b6, c6);
    c7 = _mm512_fmadd_pd(a1_k0, b7, c7);
    c12 = _mm512_fmadd_pd(a2_k0, b4, c12);
    c13 = _mm512_fmadd_pd(a2_k0, b5, c13);
    c14 = _mm512_fmadd_pd(a2_k0, b6, c14);
    c15 = _mm512_fmadd_pd(a2_k0, b7, c15);

    __m512d b4_k1 = _mm512_set1_pd(innerB[12]);
    __m512d b5_k1 = _mm512_set1_pd(innerB[13]);
    __m512d b6_k1 = _mm512_set1_pd(innerB[14]);
    __m512d b7_k1 = _mm512_set1_pd(innerB[15]);

    c0  = _mm512_fmadd_pd(a1_k1, b0_k1, c0);
    c1  = _mm512_fmadd_pd(a1_k1, b1_k1, c1);
    c2  = _mm512_fmadd_pd(a1_k1, b2_k1, c2);
    c3  = _mm512_fmadd_pd(a1_k1, b3_k1, c3);
    c4  = _mm512_fmadd_pd(a1_k1, b4_k1, c4);
    c5  = _mm512_fmadd_pd(a1_k1, b5_k1, c5);
    c6  = _mm512_fmadd_pd(a1_k1, b6_k1, c6);
    c7  = _mm512_fmadd_pd(a1_k1, b7_k1, c7);
    c8  = _mm512_fmadd_pd(a2_k1, b0_k1, c8);
    c9  = _mm512_fmadd_pd(a2_k1, b1_k1, c9);
    c10 = _mm512_fmadd_pd(a2_k1, b2_k1, c10);
    c11 = _mm512_fmadd_pd(a2_k1, b3_k1, c11);
    c12 = _mm512_fmadd_pd(a2_k1, b4_k1, c12);
    c13 = _mm512_fmadd_pd(a2_k1, b5_k1, c13);
    c14 = _mm512_fmadd_pd(a2_k1, b6_k1, c14);
    c15 = _mm512_fmadd_pd(a2_k1, b7_k1, c15);

    innerA += 32; // 16 * 2
    innerB += 16; // 8 * 2
  }

  _mm512_store_pd(&innerC[0 + 0 * _m], _mm512_add_pd(c0, _mm512_load_pd(&innerC[0 + 0 * _m])));
  _mm512_store_pd(&innerC[0 + 1 * _m], _mm512_add_pd(c1, _mm512_load_pd(&innerC[0 + 1 * _m])));
  _mm512_store_pd(&innerC[0 + 2 * _m], _mm512_add_pd(c2, _mm512_load_pd(&innerC[0 + 2 * _m])));
  _mm512_store_pd(&innerC[0 + 3 * _m], _mm512_add_pd(c3, _mm512_load_pd(&innerC[0 + 3 * _m])));
  _mm512_store_pd(&innerC[0 + 4 * _m], _mm512_add_pd(c4, _mm512_load_pd(&innerC[0 + 4 * _m])));
  _mm512_store_pd(&innerC[0 + 5 * _m], _mm512_add_pd(c5, _mm512_load_pd(&innerC[0 + 5 * _m])));
  _mm512_store_pd(&innerC[0 + 6 * _m], _mm512_add_pd(c6, _mm512_load_pd(&innerC[0 + 6 * _m])));
  _mm512_store_pd(&innerC[0 + 7 * _m], _mm512_add_pd(c7, _mm512_load_pd(&innerC[0 + 7 * _m])));
  _mm512_store_pd(&innerC[8 + 0 * _m], _mm512_add_pd(c8, _mm512_load_pd(&innerC[8 + 0 * _m])));
  _mm512_store_pd(&innerC[8 + 1 * _m], _mm512_add_pd(c9, _mm512_load_pd(&innerC[8 + 1 * _m])));
  _mm512_store_pd(&innerC[8 + 2 * _m], _mm512_add_pd(c10, _mm512_load_pd(&innerC[8 + 2 * _m])));
  _mm512_store_pd(&innerC[8 + 3 * _m], _mm512_add_pd(c11, _mm512_load_pd(&innerC[8 + 3 * _m])));
  _mm512_store_pd(&innerC[8 + 4 * _m], _mm512_add_pd(c12, _mm512_load_pd(&innerC[8 + 4 * _m])));
  _mm512_store_pd(&innerC[8 + 5 * _m], _mm512_add_pd(c13, _mm512_load_pd(&innerC[8 + 5 * _m])));  
  _mm512_store_pd(&innerC[8 + 6 * _m], _mm512_add_pd(c14, _mm512_load_pd(&innerC[8 + 6 * _m])));
  _mm512_store_pd(&innerC[8 + 7 * _m], _mm512_add_pd(c15, _mm512_load_pd(&innerC[8 + 7 * _m])));
}

void pack_A(int ic, int pc, int innerM, int innerK, double* A_packed, int lda, double* A) {
    __builtin_assume_aligned(A_packed, 64);
    __builtin_assume_aligned(A, 64);
    const int mr = 16;       
    double* pack_ptr = A_packed;

    for (int i = 0; i < innerM; i += mr) {
        
        for (int k = 0; k < innerK; ++k) {
            
            double* source_ptr = &A[ (pc + k) * lda + (ic + i) ];

            std::memcpy(pack_ptr, source_ptr, mr * sizeof(double));
            pack_ptr += mr;
        }
    }
}

void pack_B(int jc, int pc, int innerN, int innerK, double* B_packed, int ldb, double* B) {
    __builtin_assume_aligned(B_packed, 64);
    __builtin_assume_aligned(B, 64);
    const int nr = 8;
    double* pack_ptr = B_packed;

    for (int j = 0; j < innerN; j += nr) {
        
        for (int k = 0; k < innerK; ++k) {
            
            double* source_ptr = &B[ (jc + j) * ldb + (pc + k) ];
            
            // maybe unroll this
            for (int j_inner = 0; j_inner < nr; ++j_inner) {
                *pack_ptr = source_ptr[j_inner * ldb];
                pack_ptr++;
            }
            
        }
    }
}

template <>
MatrixMultiplication<double, 64>::vector_type AVXMatrixMultiplication<double>::operator()() {
  int nc = 256; // blocking factor for N
  int kc = 128; // blocking factor for K
  int mc = 256; // blocking factor for M
  int nr = 8;   // register blocking for N
  int mr = 16;  // register blocking for M

  double* A_packed = (double*)aligned_alloc(64, mc * kc * sizeof(double));
  double* B_packed = (double*)aligned_alloc(64, kc * nc * sizeof(double));

  for (int jc = 0; jc < this->_n; jc += nc) {
    int innerN = std::min(nc, this->_n - jc);
    for (int pc = 0; pc < this->_k; pc += kc) {
      int innerK = std::min(kc, this->_k - pc);

      pack_B(jc, pc, innerN, innerK, B_packed, _k, &_inputB[0]);

      for (int ic = 0; ic < this->_m; ic += mc) {
        int innerM = std::min(mc, this->_m - ic);

        pack_A(ic, pc, innerM, innerK, A_packed, _m, &_inputA[0]);

        for (int jr = 0; jr < innerN; jr += nr) {
          for (int ir = 0; ir < innerM; ir += mr) {
            
            double* a_micro_ptr = &A_packed[ (ir / mr) * innerK * mr ];
            double* b_micro_ptr = &B_packed[ (jr / nr) * innerK * nr ];
            double* c_micro_ptr = &_outputC[ jc * this->_m + ic + ir + jr * this->_m ];

            gebp(innerK, a_micro_ptr, b_micro_ptr, c_micro_ptr);
          }
        }
      }
    }
  }

  return this->_outputC;
}

template <>
MatrixMultiplication<float, 64>::vector_type AVXMatrixMultiplication<float>::operator()() {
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
