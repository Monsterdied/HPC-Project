/**
 * @file OMPTaskAVXMatrixMultiplication.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted from the implementation by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "OMPTaskAVXMatrixMultiplication.h"
#include <omp.h>

void kernelt(int innerK, double* innerA, double* innerB, double* innerC, int _m) {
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

MatrixMultiplication<double, 64>::vector_type OMPTaskAVXMatrixMultiplication::operator()() {
    omp_set_max_active_levels(2);
    gemm(_inputA.data(), _inputB.data());
    return _outputC;
}

void OMPTaskAVXMatrixMultiplication::gemm(const double *A, const double *B) {
    B_packed = (double *)std::aligned_alloc(64, kc * nc * sizeof(double));

    #pragma omp parallel
    {
        #pragma omp single
        {
            for (size_t jc = 0; jc < this->_n; jc += nc) {
                size_t clamped_nr = std::min(nc, this->_n - jc);
                for (size_t pc = 0; pc < this->_k; pc += kc) {
                    size_t clamped_kc = std::min(kc, this->_k - pc);
                    gepp(A, B, jc, pc, clamped_nr, clamped_kc);
                }
            }
        }
    }

    std::free(B_packed);
}
void OMPTaskAVXMatrixMultiplication::gepp(const double *A, const double *B, size_t jc, size_t pc, size_t clamped_nr, size_t clamped_kc) {
    
    packB(B, clamped_nr, clamped_kc, jc, pc, 0);

    #pragma omp taskgroup
    {
        #pragma omp taskloop grainsize(_grain1)
        for (size_t ic = 0; ic < this->_m; ic += mc) {
            size_t clamped_mc = std::min(mc, this->_m - ic);
            gebb(A, B_packed, _outputC.data(), jc, pc, ic, clamped_mc, clamped_nr, clamped_kc);
        }
    }
}    

void OMPTaskAVXMatrixMultiplication::packA(const double *A, double *A_packed, size_t clamped_mc, size_t clamped_kc, size_t pc, size_t ic, size_t aPackIndex) {
    double* pack_ptr = A_packed;

    for (int i = 0; i < clamped_mc; i += mr) {
        
        for (int k = 0; k < clamped_kc; ++k) {
            
            const double* source_ptr = &A[ (pc + k) * _m + (ic + i) ];

            std::memcpy(pack_ptr, source_ptr, mr * sizeof(double));
            pack_ptr += mr;
        }
    }

}

void OMPTaskAVXMatrixMultiplication::packB(const double *B, size_t clamped_nr, size_t clamped_kc, size_t jc, size_t pc, size_t bPackIndex) {
    double* pack_ptr = B_packed;

    for (int j = 0; j < clamped_nr; j += nr) {
        
        for (int k = 0; k < clamped_kc; ++k) {
            
            const double* source_ptr = &B[ (jc + j) * _k + (pc + k) ];
            
            // maybe unroll this
            for (int j_inner = 0; j_inner < nr; ++j_inner) {
                *pack_ptr = source_ptr[j_inner * _k];
                pack_ptr++;
            }
            
        }
    }
}

void OMPTaskAVXMatrixMultiplication::gebb(const double *A, const double *B, double *C, size_t jc, size_t pc, size_t ic, size_t clamped_mc, size_t clamped_nr, size_t clamped_kc) {
    double *A_packed_team = (double *)std::aligned_alloc(64, mc * kc * sizeof(double));

    packA(A, A_packed_team, clamped_mc, clamped_kc, pc, ic, 0);
    
    #pragma omp taskgroup
    {
        #pragma omp taskloop grainsize(_grain2)
        for (size_t j = 0; j < clamped_nr; j += nr) {
            for (size_t i = 0; i < clamped_mc; i += mr) {

                double* a_micro_ptr = &A_packed_team[ i * clamped_kc ];
                double* b_micro_ptr = &B_packed[ j * clamped_kc ];
                double* c_micro_ptr = &_outputC[ jc * this->_m + ic + i + j * this->_m ];

                kernelt(clamped_kc, a_micro_ptr, b_micro_ptr, c_micro_ptr, _m);
            }
        }
    }

    std::free(A_packed_team);
}
