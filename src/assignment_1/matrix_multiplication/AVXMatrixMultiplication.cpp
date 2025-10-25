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

void packA(int innerK, double* src, double* dest, int _m) {
  const int bsx = 16; 
  double *pt; 
  for(int j=0;j<innerK;j++)
  {
      pt = &src[j * _m];

      for(int i=0;i<bsx;i++)
      {
          *dest = *(pt+i);
          dest ++;
      } 
  }
}

void packB(int K, double* src, double* dst, int _k) {
  const int bsy = 8; 
  double *pt[bsy]; 

  for(int i=0;i<bsy;i++)
      pt[i] = &src[i*_k]; 

  
  for(int j=0;j<K;j++)
  {

      for(int i=0;i<bsy;i++)
      {
          *dst = *pt[i]; 
          pt[i]++; 
          dst ++; 
      }

  }
}

template <>
void AVXMatrixMultiplication<double>::gebp(int innerK, double* innerA, double* innerB, double* innerC) {
  
  __m512d c0,  c1,  c2,  c3,  c4,  c5,  c6,  c7;
  __m512d c8,  c9,  c10, c11, c12, c13, c14, c15;

  c0  = _mm512_setzero_pd(); c1  = _mm512_setzero_pd();
  c2  = _mm512_setzero_pd(); c3  = _mm512_setzero_pd();
  c4  = _mm512_setzero_pd(); c5  = _mm512_setzero_pd();
  c6  = _mm512_setzero_pd(); c7  = _mm512_setzero_pd();
  c8  = _mm512_setzero_pd(); c9  = _mm512_setzero_pd();
  c10 = _mm512_setzero_pd(); c11 = _mm512_setzero_pd();
  c12 = _mm512_setzero_pd(); c13 = _mm512_setzero_pd();
  c14 = _mm512_setzero_pd(); c15 = _mm512_setzero_pd();

  __m512d a1, a2;
  __m512d b0, b1, b2, b3, b4, b5, b6, b7;

  // Loop unrolled by 2
  for (int k = 0; k < innerK; k += 2) {

      a1 = _mm512_load_pd(&innerA[0]); 
      a2 = _mm512_load_pd(&innerA[8]);  

      b0 = _mm512_set1_pd(innerB[0]); b1 = _mm512_set1_pd(innerB[1]);
      b2 = _mm512_set1_pd(innerB[2]); b3 = _mm512_set1_pd(innerB[3]);
      b4 = _mm512_set1_pd(innerB[4]); b5 = _mm512_set1_pd(innerB[5]);
      b6 = _mm512_set1_pd(innerB[6]); b7 = _mm512_set1_pd(innerB[7]);

      c0  = _mm512_fmadd_pd(a1, b0, c0);
      c1  = _mm512_fmadd_pd(a1, b1, c1);
      c2  = _mm512_fmadd_pd(a1, b2, c2);
      c3  = _mm512_fmadd_pd(a1, b3, c3);
      c4  = _mm512_fmadd_pd(a1, b4, c4);
      c5  = _mm512_fmadd_pd(a1, b5, c5);
      c6  = _mm512_fmadd_pd(a1, b6, c6);
      c7  = _mm512_fmadd_pd(a1, b7, c7);
      c8  = _mm512_fmadd_pd(a2, b0, c8);
      c9  = _mm512_fmadd_pd(a2, b1, c9);
      c10 = _mm512_fmadd_pd(a2, b2, c10);
      c11 = _mm512_fmadd_pd(a2, b3, c11);
      c12 = _mm512_fmadd_pd(a2, b4, c12);
      c13 = _mm512_fmadd_pd(a2, b5, c13);
      c14 = _mm512_fmadd_pd(a2, b6, c14);
      c15 = _mm512_fmadd_pd(a2, b7, c15);


      a1 = _mm512_load_pd(&innerA[16]);
      a2 = _mm512_load_pd(&innerA[24]);

      b0 = _mm512_set1_pd(innerB[8]);  b1 = _mm512_set1_pd(innerB[9]);
      b2 = _mm512_set1_pd(innerB[10]); b3 = _mm512_set1_pd(innerB[11]);
      b4 = _mm512_set1_pd(innerB[12]); b5 = _mm512_set1_pd(innerB[13]);
      b6 = _mm512_set1_pd(innerB[14]); b7 = _mm512_set1_pd(innerB[15]);

      c0  = _mm512_fmadd_pd(a1, b0, c0);
      c1  = _mm512_fmadd_pd(a1, b1, c1);
      c2  = _mm512_fmadd_pd(a1, b2, c2);
      c3  = _mm512_fmadd_pd(a1, b3, c3);
      c4  = _mm512_fmadd_pd(a1, b4, c4);
      c5  = _mm512_fmadd_pd(a1, b5, c5);
      c6  = _mm512_fmadd_pd(a1, b6, c6);
      c7  = _mm512_fmadd_pd(a1, b7, c7);
      c8  = _mm512_fmadd_pd(a2, b0, c8);
      c9  = _mm512_fmadd_pd(a2, b1, c9);
      c10 = _mm512_fmadd_pd(a2, b2, c10);
      c11 = _mm512_fmadd_pd(a2, b3, c11);
      c12 = _mm512_fmadd_pd(a2, b4, c12);
      c13 = _mm512_fmadd_pd(a2, b5, c13);
      c14 = _mm512_fmadd_pd(a2, b6, c14);
      c15 = _mm512_fmadd_pd(a2, b7, c15);


      innerA += 32;
      innerB += 16;
  }

  _mm512_store_pd(&innerC[0 + 0 * _m], _mm512_add_pd(c0, _mm512_load_pd(&innerC[0 + 0 * _m])));
  _mm512_store_pd(&innerC[0 + 1 * _m], _mm512_add_pd(c1, _mm512_load_pd(&innerC[0 + 1 * _m])));
  _mm512_store_pd(&innerC[0 + 2 * _m], _mm512_add_pd(c2, _mm512_load_pd(&innerC[0 + 2 * _m])));
  _mm512_store_pd(&innerC[0 + 3 * _m], _mm512_add_pd(c3, _mm512_load_pd(&innerC[0 + 3 * _m])));
  _mm512_store_pd(&innerC[0 + 4 * _m], _mm512_add_pd(c4, _mm512_load_pd(&innerC[0 + 4 * _m])));
  _mm512_store_pd(&innerC[0 + 5 * _m], _mm512_add_pd(c5, _mm512_load_pd(&innerC[0 + 5 * _m])));
  _mm512_store_pd(&innerC[0 + 6 * _m], _mm512_add_pd(c6, _mm512_load_pd(&innerC[0 + 6 * _m])));
  _mm512_store_pd(&innerC[0 + 7 * _m], _mm512_add_pd(c7, _mm512_load_pd(&innerC[0 + 7 * _m])));

  _mm512_store_pd(&innerC[8 + 0 * _m], _mm512_add_pd(c8,  _mm512_load_pd(&innerC[8 + 0 * _m])));
  _mm512_store_pd(&innerC[8 + 1 * _m], _mm512_add_pd(c9,  _mm512_load_pd(&innerC[8 + 1 * _m])));
  _mm512_store_pd(&innerC[8 + 2 * _m], _mm512_add_pd(c10, _mm512_load_pd(&innerC[8 + 2 * _m])));
  _mm512_store_pd(&innerC[8 + 3 * _m], _mm512_add_pd(c11, _mm512_load_pd(&innerC[8 + 3 * _m])));
  _mm512_store_pd(&innerC[8 + 4 * _m], _mm512_add_pd(c12, _mm512_load_pd(&innerC[8 + 4 * _m])));
  _mm512_store_pd(&innerC[8 + 5 * _m], _mm512_add_pd(c13, _mm512_load_pd(&innerC[8 + 5 * _m])));
  _mm512_store_pd(&innerC[8 + 6 * _m], _mm512_add_pd(c14, _mm512_load_pd(&innerC[8 + 6 * _m])));
  _mm512_store_pd(&innerC[8 + 7 * _m], _mm512_add_pd(c15, _mm512_load_pd(&innerC[8 + 7 * _m])));
}

template <>
void AVXMatrixMultiplication<double>::gepp(int innerM, int innerN, int innerK, double* innerA, double* innerB, double* innerC) {
  double *packedA, *packedB;
  packedA = (double*)_mm_malloc(sizeof(double) * innerM * innerK, 64);
  packedB = (double*)_mm_malloc(sizeof(double) * innerK * 8, 64);

  for (int j = 0; j < innerN; j += 8) {
    packB(innerK, &innerB[j * _k], packedB, _k);

    for (int i = 0; i < innerM; i += 16) {
      if (j == 0) {
        packA(innerK, &innerA[i], &packedA[i * innerK], _m);
      }

      // both matrices are packed before the micro kernel starts
      gebp(innerK, &packedA[i*innerK], packedB, &innerC[i + j * _m]);
    }
  }

  _mm_free(packedA);
  _mm_free(packedB);
}

template <>
MatrixMultiplication<double, 64>::vector_type AVXMatrixMultiplication<double>::operator()() {
  int m_block = 384; 
  int k_block = 256; //block size in order to fit in L2 cache
  int mstep, kstep;
  
  for (int kpos = 0; kpos < _k; kpos += k_block) {
    kstep = std::min(k_block, _k - kpos);

    for (int mpos = 0; mpos < _m; mpos += m_block) {
      mstep =  std::min(m_block, _m - mpos);

      gepp(mstep, _n, kstep, &_inputA[mpos + kpos * _m], &_inputB[kpos], &_outputC[mpos]);
    }
  }

  /*constexpr int BLOCK_M = 48;
        constexpr int BLOCK_N = 128;
        constexpr int BLOCK_K = 256;
        
        for (int j = 0; j < _n; j += BLOCK_N) {
            for (int k = 0; k < _k; k += BLOCK_K) {
                for (int i = 0; i < _m; i += BLOCK_M) {
                    // Compute on the block C[i:i+BLOCK_M][j:j+BLOCK_N]
                    int M_end = std::min(i + BLOCK_M, _m);
                    int N_end = std::min(j + BLOCK_N, _n);
                    int K_end = std::min(k + BLOCK_K, _k);

                    // Call the micro-kernel for smaller, register-sized tiles
                    for (int j_micro = j; j_micro < N_end; j_micro += 8) {
                        for (int i_micro = i; i_micro < M_end; i_micro += 4) {
                             //micro_kernel(i_micro, j_micro, K_end, k);
                             __m512d c_0j, c_1j, c_2j, c_3j;
                             c_0j = _mm512_loadu_pd(&_outputC[i_micro + 0 + j_micro * _m]);
                            c_1j = _mm512_loadu_pd(&_outputC[i_micro + 1 + j_micro * _m]);
                            c_2j = _mm512_loadu_pd(&_outputC[i_micro + 2 + j_micro * _m]);
                            c_3j = _mm512_loadu_pd(&_outputC[i_micro + 3 + j_micro * _m]);
                            for (int inner_k = k; inner_k < K_end; ++k) {
                              // Load a vector (8 doubles) from a row of B.
                              // Since B is column-major, a row is NOT contiguous. This is a performance bottleneck.
                              // A truly optimized version would "pack" B into a format where this access is contiguous.
                              // For this sketch, we assume a favorable layout or accept the performance hit.
                              // B(k, j) is at _inputB[k + j*_k]. We load B(k, j_base) through B(k, j_base+7).
                              __m512d b_vec = _mm512_loadu_pd(&_inputB[inner_k + j_micro * _k]);

                              // Load a single scalar from A and broadcast it to a full vector.
                              // A(i, k) is at _inputA[i + k*_m].
                              __m512d a_0_vec = _mm512_set1_pd(_inputA[i_micro + 0 + inner_k * _m]);
                              __m512d a_1_vec = _mm512_set1_pd(_inputA[i_micro + 1 + inner_k * _m]);
                              __m512d a_2_vec = _mm512_set1_pd(_inputA[i_micro + 2 + inner_k * _m]);
                              __m512d a_3_vec = _mm512_set1_pd(_inputA[i_micro + 3 + inner_k * _m]);

                              // Perform 4 Fused Multiply-Add operations.
                              // This is the core computation: C += A * B
                              c_0j = _mm512_fmadd_pd(a_0_vec, b_vec, c_0j);
                              c_1j = _mm512_fmadd_pd(a_1_vec, b_vec, c_1j);
                              c_2j = _mm512_fmadd_pd(a_2_vec, b_vec, c_2j);
                              c_3j = _mm512_fmadd_pd(a_3_vec, b_vec, c_3j);
                             
                          }
                           _mm512_store_pd(&_outputC[i_micro + 0 + j_micro * _m], c_0j);
                            _mm512_store_pd(&_outputC[i_micro + 1 + j_micro * _m], c_1j);
                            _mm512_store_pd(&_outputC[i_micro + 2 + j_micro * _m], c_2j);
                            _mm512_store_pd(&_outputC[i_micro + 3 + j_micro * _m], c_3j);
                        }
                    }
                }
            }
        }*/
  /*int block_size = 32;
  int tile_size = 8;

  for (int block_k = 0; block_k < _k; block_k += block_size) {
    for (int block_n = 0; block_n < _n; block_n += block_size) {
      for (int block_m = 0; block_m < _m; block_m += block_size) {
        int k_end = std::min(block_k + block_size, _k);
        int n_end = std::min(block_n + block_size, _n);
        int m_end = std::min(block_m + block_size, _m);

        for (int j = block_n; j < n_end; j += tile_size) {
          for (int i = block_m; i < m_end; i += tile_size) {
            __m512d c[tile_size];
            for (int iter = 0; iter < tile_size; ++iter)
              c[iter] = _mm512_load_pd(&_outputC[i + (j + iter) * _m]);

            for (int entry = block_k; entry < k_end; ++entry) {
              __m512d a_vec = _m512d_load_pd(&_inputA[i + entry * _m]);

              __m512d b0 = _mm512_set1_pd(_inputB[entry + (j + 0) * _k]);
              __m512d b1 = _mm512_set1_pd(_inputB[entry + (j + 1) * _k]);
              __m512d b2 = _mm512_set1_pd(_inputB[entry + (j + 2) * _k]);
              __m512d b3 = _mm512_set1_pd(_inputB[entry + (j + 3) * _k]);
              __m512d b4 = _mm512_set1_pd(_inputB[entry + (j + 4) * _k]);
              __m512d b5 = _mm512_set1_pd(_inputB[entry + (j + 5) * _k]);
              __m512d b6 = _mm512_set1_pd(_inputB[entry + (j + 6) * _k]);
              __m512d b7 = _mm512_set1_pd(_inputB[entry + (j + 7) * _k]);

              c[0] = _mm512_fmadd_pd(a_vec, b0, c[0]);
              c[1] = _mm512_fmadd_pd(a_vec, b1, c[1]);
              c[2] = _mm512_fmadd_pd(a_vec, b2, c[2]);
              c[3] = _mm512_fmadd_pd(a_vec, b3, c[3]);
              c[4] = _mm512_fmadd_pd(a_vec, b4, c[4]);
              c[5] = _mm512_fmadd_pd(a_vec, b5, c[5]);
              c[6] = _mm512_fmadd_pd(a_vec, b6, c[6]);
              c[7] = _mm512_fmadd_pd(a_vec, b7, c[7]);
            }
            for (int iter = 0; iter < tile_size; ++iter)
              _mm512_store_pd(&_outputC[i + (j + iter) * _m], c[iter]);
          }
        }
      }
    }
  }*/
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
    /*for(int sn = 0; sn < _n; sn += 16)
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

    }*/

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
