/**
 * @file
 * This file is part of SWE.
 *
 * @author Alexander Breuer (breuera AT in.tum.de, http://www5.in.tum.de/wiki/index.php/Dipl.-Math._Alexander_Breuer)
 * @author Sebastian Rettenberger (rettenbs AT in.tum.de,
 * http://www5.in.tum.de/wiki/index.php/Sebastian_Rettenberger,_M.Sc.)
 * @author Michael Bader (bader AT in.tum.de, http://www5.in.tum.de/wiki/index.php/Michael_Bader)
 *
 * @section LICENSE
 *
 * SWE is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * SWE is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with SWE.  If not, see <http://www.gnu.org/licenses/>.
 *
 *
 * @section DESCRIPTION
 *
 * Implementation of Blocks::Block that uses solvers in the wave propagation formulation.
 */

#include "WavePropagationBlock.hpp"
//////////////////////////////////////////////////////////
////////////////////////////////////// SIMD IMPLEMENTATION
//////////////////////////////////////////////////////////
#ifdef WITH_SOLVER_FWAVE_SIMD

#include <iostream>
#include <x86intrin.h>
#include <omp.h>
// WIDTH in bytes of a AVX512 register
const int SIMD_VECTOR_WIDTH = 512 / 8;
const int SIMD_REALTYPE_COUNT = SIMD_VECTOR_WIDTH / sizeof(RealType);

Blocks::WavePropagationBlock::WavePropagationBlock(int nx, int ny, RealType dx, RealType dy):
  Block(nx, ny, dx, dy),
  hNetUpdatesLeft_(nx + 1, ny),
  hNetUpdatesRight_(nx + 1, ny),
  huNetUpdatesLeft_(nx + 1, ny),
  huNetUpdatesRight_(nx + 1, ny),
  hNetUpdatesBelow_(nx, ny + 1),
  hNetUpdatesAbove_(nx, ny + 1),
  hvNetUpdatesBelow_(nx, ny + 1),
  hvNetUpdatesAbove_(nx, ny + 1) {}

Blocks::WavePropagationBlock::WavePropagationBlock(
  int nx, int ny, RealType dx, RealType dy,
  Tools::Float2D<RealType>& h,
  Tools::Float2D<RealType>& hu,
  Tools::Float2D<RealType>& hv
):
  Block(nx, ny, dx, dy, h, hu, hv),
  hNetUpdatesLeft_(nx + 1, ny),
  hNetUpdatesRight_(nx + 1, ny),
  huNetUpdatesLeft_(nx + 1, ny),
  huNetUpdatesRight_(nx + 1, ny),
  hNetUpdatesBelow_(nx, ny + 1),
  hNetUpdatesAbove_(nx, ny + 1),
  hvNetUpdatesBelow_(nx, ny + 1),
  hvNetUpdatesAbove_(nx, ny + 1) {}


void Blocks::WavePropagationBlock::computeNumericalFluxes() {
    // Reset global max wavespeed
    maxWaveSpeed_ = RealType(0.0);
    
    RealType globalMax = RealType(0.0);

    #pragma omp parallel reduction(max:globalMax)
    {
      auto localSolver = wavePropagationSolver_;
      __m512d v_localMaxWaveSpeed = _mm512_setzero_pd();

      #pragma omp for
      for(int i = 2; i < nx_ + 1; i++){
          for(int j = 1; j < ny_ + 1; j += SIMD_REALTYPE_COUNT){

              int remaining = ny_ - j + 1;
              __mmask8 mask = (remaining >= SIMD_REALTYPE_COUNT) ? 0xFF : (1 << remaining) - 1;

              __m512d maxEdgeSpeed = _mm512_setzero_pd();

              __m512d hLeft = _mm512_maskz_loadu_pd(mask, &h_[i-1][j]);
              __m512d hRight = _mm512_maskz_loadu_pd(mask, &h_[i][j]);
              __m512d huLeft = _mm512_maskz_loadu_pd(mask, &hu_[i-1][j]);
              __m512d huRight = _mm512_maskz_loadu_pd(mask, &hu_[i][j]);
              __m512d bLeft  = _mm512_maskz_loadu_pd(mask, &b_[i-1][j]);
              __m512d bRight = _mm512_maskz_loadu_pd(mask, &b_[i][j]);

              __m512d v_hNetUpdatesLeft_ = _mm512_setzero_pd();
              __m512d v_hNetUpdatesRight_ = _mm512_setzero_pd();
              __m512d v_huNetUpdatesLeft_ = _mm512_setzero_pd();
              __m512d v_huNetUpdatesRight_ = _mm512_setzero_pd();

              localSolver.computeNetUpdates(
                  hLeft,
                  hRight,
                  huLeft,
                  huRight,
                  bLeft,
                  bRight,
                  v_hNetUpdatesLeft_,
                  v_hNetUpdatesRight_,
                  v_huNetUpdatesLeft_,
                  v_huNetUpdatesRight_,
                  maxEdgeSpeed
              );

              _mm512_mask_storeu_pd(&hNetUpdatesLeft_[i - 1][j - 1], mask, v_hNetUpdatesLeft_);
              _mm512_mask_storeu_pd(&hNetUpdatesRight_[i - 1][j - 1], mask, v_hNetUpdatesRight_);
              _mm512_mask_storeu_pd(&huNetUpdatesLeft_[i - 1][j - 1], mask, v_huNetUpdatesLeft_);
              _mm512_mask_storeu_pd(&huNetUpdatesRight_[i - 1][j - 1], mask, v_huNetUpdatesRight_);

              //Compute the horizontal max
              v_localMaxWaveSpeed = _mm512_mask_range_pd(v_localMaxWaveSpeed, mask, v_localMaxWaveSpeed, maxEdgeSpeed, 0x4 | 0x1);
              // maxEdgeSpeed = _mm512_maskz_mov_pd(mask, maxEdgeSpeed);
              // double v_max = _mm512_reduce_max_pd(maxEdgeSpeed);
              // maxWaveSpeed_ = std::max(maxWaveSpeed_, v_max);
          }
      }

      #pragma omp for
      for (int i = 1; i < nx_ + 1; i++) {
          for (int j = 2; j < ny_ + 1; j += SIMD_REALTYPE_COUNT) {

              int remaining = ny_ - j + 1;
              __mmask8 mask = (remaining >= SIMD_REALTYPE_COUNT) ? 0xFF : (1 << remaining) - 1;

              __m512d maxEdgeSpeed = _mm512_setzero_pd();

              __m512d hBelow = _mm512_maskz_loadu_pd(mask, &h_[i][j-1]);
              __m512d hAbove = _mm512_maskz_loadu_pd(mask, &h_[i][j]);
              __m512d hvBelow = _mm512_maskz_loadu_pd(mask, &hv_[i][j-1]);
              __m512d hvAbove = _mm512_maskz_loadu_pd(mask, &hv_[i][j]);
              __m512d bBelow  = _mm512_maskz_loadu_pd(mask, &b_[i][j-1]);
              __m512d bAbove = _mm512_maskz_loadu_pd(mask, &b_[i][j]);

              __m512d v_hNetUpdatesBelow_ = _mm512_setzero_pd();
              __m512d v_hNetUpdatesAbove_ = _mm512_setzero_pd();
              __m512d v_hvNetUpdatesBelow_ = _mm512_setzero_pd();
              __m512d v_hvNetUpdatesAbove_ = _mm512_setzero_pd();

              localSolver.computeNetUpdates(
                  hBelow,
                  hAbove,
                  hvBelow,
                  hvAbove,
                  bBelow,
                  bAbove,
                  v_hNetUpdatesBelow_,
                  v_hNetUpdatesAbove_,
                  v_hvNetUpdatesBelow_,
                  v_hvNetUpdatesAbove_,
                  maxEdgeSpeed
              );

              _mm512_mask_storeu_pd(&hNetUpdatesBelow_[i - 1][j - 1], mask, v_hNetUpdatesBelow_);
              _mm512_mask_storeu_pd(&hNetUpdatesAbove_[i - 1][j - 1], mask, v_hNetUpdatesAbove_);
              _mm512_mask_storeu_pd(&hvNetUpdatesBelow_[i - 1][j - 1], mask, v_hvNetUpdatesBelow_);
              _mm512_mask_storeu_pd(&hvNetUpdatesAbove_[i - 1][j - 1], mask, v_hvNetUpdatesAbove_);

              //Compute the horizontal max
              v_localMaxWaveSpeed = _mm512_mask_range_pd(v_localMaxWaveSpeed, mask, v_localMaxWaveSpeed, maxEdgeSpeed, 0x4 | 0x1);
              // maxEdgeSpeed = _mm512_maskz_mov_pd(mask, maxEdgeSpeed);
              // double v_max = _mm512_reduce_max_pd(maxEdgeSpeed);
              // maxWaveSpeed_ = std::max(maxWaveSpeed_, v_max);
          }
      }
      double v_max = _mm512_reduce_max_pd(v_localMaxWaveSpeed);
      globalMax = std::max(globalMax, (RealType)v_max);
      //maxWaveSpeed_ = std::max(maxWaveSpeed_, v_max);

      //#pragma omp critical
      //{
      //  globalMax = std::max(globalMax, v_max);
      //}
    }
    maxWaveSpeed_ = globalMax;
}

void Blocks::WavePropagationBlock::computeBoundaryFluxes() {
    // Maximum (linearized) wave speed within one iteration
    __m512d v_localMaxWaveSpeed = _mm512_setzero_pd();

    // Compute the net-updates for the vertical edges
    for (int i = 1; i < nx_ + 2; i += nx_) {
        for(int j = 1; j < ny_ + 1; j += SIMD_REALTYPE_COUNT){

            int remaining = ny_ - j + 1;
            __mmask8 mask = (remaining >= SIMD_REALTYPE_COUNT) ? 0xFF : (1 << remaining) - 1;

            __m512d maxEdgeSpeed = _mm512_setzero_pd();

            __m512d hLeft = _mm512_maskz_loadu_pd(mask, &h_[i-1][j]);
            __m512d hRight = _mm512_maskz_loadu_pd(mask, &h_[i][j]);
            __m512d huLeft = _mm512_maskz_loadu_pd(mask, &hu_[i-1][j]);
            __m512d huRight = _mm512_maskz_loadu_pd(mask, &hu_[i][j]);
            __m512d bLeft  = _mm512_maskz_loadu_pd(mask, &b_[i-1][j]);
            __m512d bRight = _mm512_maskz_loadu_pd(mask, &b_[i][j]);

            __m512d v_hNetUpdatesLeft_ = _mm512_setzero_pd();
            __m512d v_hNetUpdatesRight_ = _mm512_setzero_pd();
            __m512d v_huNetUpdatesLeft_ = _mm512_setzero_pd();
            __m512d v_huNetUpdatesRight_ = _mm512_setzero_pd();

            wavePropagationSolver_.computeNetUpdates(
                hLeft,
                hRight,
                huLeft,
                huRight,
                bLeft,
                bRight,
                v_hNetUpdatesLeft_,
                v_hNetUpdatesRight_,
                v_huNetUpdatesLeft_,
                v_huNetUpdatesRight_,
                maxEdgeSpeed
            );

            _mm512_mask_storeu_pd(&hNetUpdatesLeft_[i - 1][j - 1], mask, v_hNetUpdatesLeft_);
            _mm512_mask_storeu_pd(&hNetUpdatesRight_[i - 1][j - 1], mask, v_hNetUpdatesRight_);
            _mm512_mask_storeu_pd(&huNetUpdatesLeft_[i - 1][j - 1], mask, v_huNetUpdatesLeft_);
            _mm512_mask_storeu_pd(&huNetUpdatesRight_[i - 1][j - 1], mask, v_huNetUpdatesRight_);

            //Compute the horizontal max
            v_localMaxWaveSpeed = _mm512_mask_range_pd(v_localMaxWaveSpeed, mask, v_localMaxWaveSpeed, maxEdgeSpeed, 0x4 | 0x1);
            // maxEdgeSpeed = _mm512_maskz_mov_pd(mask, maxEdgeSpeed);
            // double v_max = _mm512_reduce_max_pd(maxEdgeSpeed);
            // maxWaveSpeed_ = std::max(maxWaveSpeed_, v_max);
        }
    }

    // Compute the net-updates for the horizontal edges
    __m256i v_sequence = _mm256_set_epi32(7, 6, 5, 4, 3, 2, 1, 0);

    // size_t load_stride = &h_[1][0] - &h_[0][0];
    __m256i v_load_offsets = _mm256_mullo_epi32(v_sequence, _mm256_set1_epi32(h_.getRows()));

    // size_t store_stride = &hNetUpdatesBelow_[1][0] - &hNetUpdatesBelow_[0][0];
    __m256i v_store_offsets = _mm256_mullo_epi32(v_sequence, _mm256_set1_epi32(hNetUpdatesBelow_.getRows()));
    for (int j = 1; j < ny_ + 2; j += ny_){
        for(int i = 1; i <= nx_; i += SIMD_REALTYPE_COUNT){

            int remaining = nx_ - i + 1;
            __mmask8 mask = (remaining >= 8) ? 0xFF : (1 << remaining) - 1;

            __m512d maxEdgeSpeed = _mm512_setzero_pd();

            __m512d hBelow = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), mask, v_load_offsets, &h_[i][j-1], sizeof(RealType));
            __m512d hAbove = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), mask, v_load_offsets, &h_[i][j], sizeof(RealType));
            __m512d hvBelow = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), mask, v_load_offsets, &hv_[i][j-1], sizeof(RealType));
            __m512d hvAbove = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), mask, v_load_offsets, &hv_[i][j], sizeof(RealType));
            __m512d bBelow  = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), mask, v_load_offsets, &b_[i][j-1], sizeof(RealType));
            __m512d bAbove = _mm512_mask_i32gather_pd(_mm512_setzero_pd(), mask, v_load_offsets, &b_[i][j], sizeof(RealType));

            __m512d v_hNetUpdatesBelow_ = _mm512_setzero_pd();
            __m512d v_hNetUpdatesAbove_ = _mm512_setzero_pd();
            __m512d v_hvNetUpdatesBelow_ = _mm512_setzero_pd();
            __m512d v_hvNetUpdatesAbove_ = _mm512_setzero_pd();

            wavePropagationSolver_.computeNetUpdates(
                hBelow,
                hAbove,
                hvBelow,
                hvAbove,
                bBelow,
                bAbove,
                v_hNetUpdatesBelow_,
                v_hNetUpdatesAbove_,
                v_hvNetUpdatesBelow_,
                v_hvNetUpdatesAbove_,
                maxEdgeSpeed
            );

            _mm512_mask_i32scatter_pd(&hNetUpdatesBelow_[i - 1][j - 1], mask, v_store_offsets, v_hNetUpdatesBelow_, sizeof(RealType));
            _mm512_mask_i32scatter_pd(&hNetUpdatesAbove_[i - 1][j - 1], mask, v_store_offsets, v_hNetUpdatesAbove_, sizeof(RealType));
            _mm512_mask_i32scatter_pd(&hvNetUpdatesBelow_[i - 1][j - 1], mask, v_store_offsets, v_hvNetUpdatesBelow_, sizeof(RealType));
            _mm512_mask_i32scatter_pd(&hvNetUpdatesAbove_[i - 1][j - 1], mask, v_store_offsets, v_hvNetUpdatesAbove_, sizeof(RealType));

            //Compute the horizontal max
            v_localMaxWaveSpeed = _mm512_mask_range_pd(v_localMaxWaveSpeed, mask, v_localMaxWaveSpeed, maxEdgeSpeed, 0x4 | 0x1);
            // maxEdgeSpeed = _mm512_maskz_mov_pd(mask, maxEdgeSpeed);
            // double v_max = _mm512_reduce_max_pd(maxEdgeSpeed);
            // maxWaveSpeed_ = std::max(maxWaveSpeed_, v_max);
        }
    }
    double v_max = _mm512_reduce_max_pd(v_localMaxWaveSpeed);
    maxWaveSpeed_ = std::max(maxWaveSpeed_, v_max);

    if (maxWaveSpeed_ > 0.00001) {
      // Compute the time step width
      maxTimeStep_ = std::min(dx_ / maxWaveSpeed_, dy_ / maxWaveSpeed_);

      // Reduce maximum time step size by "safety factor"
      maxTimeStep_ *= RealType(0.4); // CFL-number = 0.5
    } else {
      // Might happen in dry cells
      maxTimeStep_ = std::numeric_limits<RealType>::max();
    }
}

void Blocks::WavePropagationBlock::updateUnknowns(RealType dt) {
    // 1. Pre-calculate constants
    const __m512d v_dt_dx = _mm512_set1_pd(dt / dx_);
    const __m512d v_dt_dy = _mm512_set1_pd(dt / dy_);
    const __m512d v_zero  = _mm512_setzero_pd();
    const __m512d v_dry_tol = _mm512_set1_pd(0.1); // Consider making this a constant member

    #pragma omp parallel for
    for (int i = 1; i < nx_ + 1; i++) {
        // We iterate through j in steps of SIMD width (8)
        for (int j = 1; j < ny_ + 1; j += SIMD_REALTYPE_COUNT) {
            // 2. Dynamic Mask Construction
            // This handles the "tail" automatically without a separate loop
            int remaining = ny_ - j + 1;
            __mmask8 mask = (remaining >= SIMD_REALTYPE_COUNT) ? 0xFF : (1 << remaining) - 1;

            // 3. Masked Loads
            // maskz (mask zeroing) ensures inactive lanes are safe and don't cause faults
            __m512d v_h   = _mm512_maskz_loadu_pd(mask, &h_[i][j]);
            __m512d v_hu  = _mm512_maskz_loadu_pd(mask, &hu_[i][j]);
            __m512d v_hv  = _mm512_maskz_loadu_pd(mask, &hv_[i][j]);

            // Load Net Updates (using your original index offsets)
            __m512d v_hnur = _mm512_maskz_loadu_pd(mask, &hNetUpdatesRight_[i - 1][j - 1]);
            __m512d v_hnul = _mm512_maskz_loadu_pd(mask, &hNetUpdatesLeft_[i][j - 1]);
            __m512d v_hnua = _mm512_maskz_loadu_pd(mask, &hNetUpdatesAbove_[i - 1][j - 1]);
            __m512d v_hnub = _mm512_maskz_loadu_pd(mask, &hNetUpdatesBelow_[i - 1][j]);

            __m512d v_hunur = _mm512_maskz_loadu_pd(mask, &huNetUpdatesRight_[i - 1][j - 1]);
            __m512d v_hunul = _mm512_maskz_loadu_pd(mask, &huNetUpdatesLeft_[i][j - 1]);

            __m512d v_hvnua = _mm512_maskz_loadu_pd(mask, &hvNetUpdatesAbove_[i - 1][j - 1]);
            __m512d v_hvnub = _mm512_maskz_loadu_pd(mask, &hvNetUpdatesBelow_[i - 1][j]);

            // 4. Computation
            // h update: h = h - (dt/dx * sum_h_lr) - (dt/dy * sum_h_ab)
            __m512d v_h_update_x = _mm512_mul_pd(_mm512_add_pd(v_hnur, v_hnul), v_dt_dx);
            __m512d v_h_update_y = _mm512_mul_pd(_mm512_add_pd(v_hnua, v_hnub), v_dt_dy);
            v_h = _mm512_sub_pd(v_h, _mm512_add_pd(v_h_update_x, v_h_update_y));

            // hu/hv updates
            v_hu = _mm512_sub_pd(v_hu, _mm512_mul_pd(_mm512_add_pd(v_hunur, v_hunul), v_dt_dx));
            v_hv = _mm512_sub_pd(v_hv, _mm512_mul_pd(_mm512_add_pd(v_hvnua, v_hvnub), v_dt_dy));

            // 5. Special Cases (Thresholding)
            // Case 1: If h < 0, set everything to zero
            __mmask8 mask_neg = _mm512_cmp_pd_mask(v_h, v_zero, _CMP_LT_OQ);
            v_h  = _mm512_mask_blend_pd(mask_neg, v_h,  v_zero);
            v_hu = _mm512_mask_blend_pd(mask_neg, v_hu, v_zero);
            v_hv = _mm512_mask_blend_pd(mask_neg, v_hv, v_zero);

            // Case 2: If h < dry_tol (0.1), zero out momentum (hu, hv)
            __mmask8 mask_dry = _mm512_cmp_pd_mask(v_h, v_dry_tol, _CMP_LT_OQ);
            v_hu = _mm512_mask_blend_pd(mask_dry, v_hu, v_zero);
            v_hv = _mm512_mask_blend_pd(mask_dry, v_hv, v_zero);

            // 6. Masked Stores
            // This only writes to valid memory addresses, preventing buffer overruns
            _mm512_mask_storeu_pd(&h_[i][j], mask, v_h);
            _mm512_mask_storeu_pd(&hu_[i][j], mask, v_hu);
            _mm512_mask_storeu_pd(&hv_[i][j], mask, v_hv);
        }
    }
}

//////////////////////////////////////////////////////////
//////////////////////////////////// NORMAL IMPLEMENTATION
//////////////////////////////////////////////////////////
#else



#include <iostream>

Blocks::WavePropagationBlock::WavePropagationBlock(int nx, int ny, RealType dx, RealType dy):
  Block(nx, ny, dx, dy),
  hNetUpdatesLeft_(nx + 1, ny),
  hNetUpdatesRight_(nx + 1, ny),
  huNetUpdatesLeft_(nx + 1, ny),
  huNetUpdatesRight_(nx + 1, ny),
  hNetUpdatesBelow_(nx, ny + 1),
  hNetUpdatesAbove_(nx, ny + 1),
  hvNetUpdatesBelow_(nx, ny + 1),
  hvNetUpdatesAbove_(nx, ny + 1) {}

Blocks::WavePropagationBlock::WavePropagationBlock(
  int nx, int ny, RealType dx, RealType dy,
  Tools::Float2D<RealType>& h,
  Tools::Float2D<RealType>& hu,
  Tools::Float2D<RealType>& hv
):
  Block(nx, ny, dx, dy, h, hu, hv),
  hNetUpdatesLeft_(nx + 1, ny),
  hNetUpdatesRight_(nx + 1, ny),
  huNetUpdatesLeft_(nx + 1, ny),
  huNetUpdatesRight_(nx + 1, ny),
  hNetUpdatesBelow_(nx, ny + 1),
  hNetUpdatesAbove_(nx, ny + 1),
  hvNetUpdatesBelow_(nx, ny + 1),
  hvNetUpdatesAbove_(nx, ny + 1) {}

void Blocks::WavePropagationBlock::computeNumericalFluxes() {
  // Maximum (linearized) wave speed within one iteration
  maxWaveSpeed_ = RealType(0.0);

  // Compute the net-updates for the vertical edges
  for (int i = 2; i < nx_ + 1; i++) {
    #ifdef ENABLE_VECTORIZATION
    #pragma omp simd reduction(max : maxWaveSpeed_)
    #endif
    for (int j = 1; j < ny_ + 1; ++j) {
      RealType maxEdgeSpeed = RealType(0.0);

      wavePropagationSolver_.computeNetUpdates(
        h_[i - 1][j],
        h_[i][j],
        hu_[i - 1][j],
        hu_[i][j],
        b_[i - 1][j],
        b_[i][j],
        hNetUpdatesLeft_[i - 1][j - 1],
        hNetUpdatesRight_[i - 1][j - 1],
        huNetUpdatesLeft_[i - 1][j - 1],
        huNetUpdatesRight_[i - 1][j - 1],
        maxEdgeSpeed
      );

      // Update the thread-local maximum wave speed
      maxWaveSpeed_ = std::max(maxWaveSpeed_, maxEdgeSpeed);
    }
  }

  // Compute the net-updates for the horizontal edges
  for (int i = 1; i < nx_ + 1; i++) {
    #ifdef ENABLE_VECTORIZATION
    #pragma omp simd reduction(max : maxWaveSpeed_)
    #endif
    for (int j = 2; j < ny_ + 1; j++) {
      RealType maxEdgeSpeed = RealType(0.0);

      wavePropagationSolver_.computeNetUpdates(
        h_[i][j - 1],
        h_[i][j],
        hv_[i][j - 1],
        hv_[i][j],
        b_[i][j - 1],
        b_[i][j],
        hNetUpdatesBelow_[i - 1][j - 1],
        hNetUpdatesAbove_[i - 1][j - 1],
        hvNetUpdatesBelow_[i - 1][j - 1],
        hvNetUpdatesAbove_[i - 1][j - 1],
        maxEdgeSpeed
      );

      // Update the thread-local maximum wave speed
      maxWaveSpeed_ = std::max(maxWaveSpeed_, maxEdgeSpeed);
    }
  }
}

void Blocks::WavePropagationBlock::computeBoundaryFluxes() {
  // Maximum (linearized) wave speed within one iteration

  // Compute the net-updates for the vertical edges
  for (int i = 1; i < nx_ + 2; i += nx_) {
    #ifdef ENABLE_VECTORIZATION
    #pragma omp simd reduction(max : maxWaveSpeed_)
    #endif
    for (int j = 1; j < ny_ + 1; ++j) {
      RealType maxEdgeSpeed = RealType(0.0);

      wavePropagationSolver_.computeNetUpdates(
        h_[i - 1][j],
        h_[i][j],
        hu_[i - 1][j],
        hu_[i][j],
        b_[i - 1][j],
        b_[i][j],
        hNetUpdatesLeft_[i - 1][j - 1],
        hNetUpdatesRight_[i - 1][j - 1],
        huNetUpdatesLeft_[i - 1][j - 1],
        huNetUpdatesRight_[i - 1][j - 1],
        maxEdgeSpeed
      );

      // Update the thread-local maximum wave speed
      maxWaveSpeed_ = std::max(maxWaveSpeed_, maxEdgeSpeed);
    }
  }

  // Compute the net-updates for the horizontal edges
  #ifdef ENABLE_VECTORIZATION
  #pragma omp simd reduction(max : maxWaveSpeed_)
  #endif
  for (int i = 1; i < nx_ + 1; i++) {
    for (int j = 1; j < ny_ + 2; j += ny_) {
      RealType maxEdgeSpeed = RealType(0.0);

      wavePropagationSolver_.computeNetUpdates(
        h_[i][j - 1],
        h_[i][j],
        hv_[i][j - 1],
        hv_[i][j],
        b_[i][j - 1],
        b_[i][j],
        hNetUpdatesBelow_[i - 1][j - 1],
        hNetUpdatesAbove_[i - 1][j - 1],
        hvNetUpdatesBelow_[i - 1][j - 1],
        hvNetUpdatesAbove_[i - 1][j - 1],
        maxEdgeSpeed
      );

      // Update the thread-local maximum wave speed
      maxWaveSpeed_ = std::max(maxWaveSpeed_, maxEdgeSpeed);
    }
  }

  if (maxWaveSpeed_ > 0.00001) {
    // Compute the time step width
    maxTimeStep_ = std::min(dx_ / maxWaveSpeed_, dy_ / maxWaveSpeed_);

    // Reduce maximum time step size by "safety factor"
    maxTimeStep_ *= RealType(0.4); // CFL-number = 0.5
  } else {
    // Might happen in dry cells
    maxTimeStep_ = std::numeric_limits<RealType>::max();
  }
}

void Blocks::WavePropagationBlock::updateUnknowns(RealType dt) {
  // Update cell averages with the net-updates
  for (int i = 1; i < nx_ + 1; i++) {
    for (int j = 1; j < ny_ + 1; j++) {
      h_[i][j] -= dt / dx_ * (hNetUpdatesRight_[i - 1][j - 1] + hNetUpdatesLeft_[i][j - 1])
                  + dt / dy_ * (hNetUpdatesAbove_[i - 1][j - 1] + hNetUpdatesBelow_[i - 1][j]);
      hu_[i][j] -= dt / dx_ * (huNetUpdatesRight_[i - 1][j - 1] + huNetUpdatesLeft_[i][j - 1]);
      hv_[i][j] -= dt / dy_ * (hvNetUpdatesAbove_[i - 1][j - 1] + hvNetUpdatesBelow_[i - 1][j]);

      if (h_[i][j] < 0) {
#ifndef NDEBUG
        // Only print this warning when debug is enabled
        // Otherwise we cannot vectorize this loop
        if (h_[i][j] < -0.1) {
          std::cerr << "Warning, negative height: (i,j)=(" << i << "," << j << ")=" << h_[i][j] << std::endl;
          std::cerr << "         b: " << b_[i][j] << std::endl;
        }
#endif

        // Zero (small) negative depths
        h_[i][j] = hu_[i][j] = hv_[i][j] = RealType(0.0);
      } else if (h_[i][j] < 0.1) {             // dryTol
        hu_[i][j] = hv_[i][j] = RealType(0.0); // No water, no speed!
      }
    }
  }
}

#endif
