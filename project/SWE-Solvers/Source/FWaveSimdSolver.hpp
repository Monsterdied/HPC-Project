/**
 * FWaveSimdSolver.hpp
 *
 ****
 **** This is a SIMD C++ implementation of the F-Wave solver (FWaveSolver.hpp).
 ****
 *
 * Created on: Nov 13, 2012
 * Last Update: Dec 28, 2013
 *
 ****
 *
 *  Author: Sebastian Rettenberger
 *    Homepage: http://www5.in.tum.de/wiki/index.php/Sebastian_Rettenberger,_M.Sc.
 *    E-Mail: rettenbs AT in.tum.de
 *  Some optimzations: Michael Bader
 *    Homepage: http://www5.in.tum.de/wiki/index.php/Michael_Bader
 *    E-Mail: bader AT in.tum.de
 *
 ****
 *
 * (Main) Literature:
 *
 *   @article{bale2002wave,
 *            title={A wave propagation method for conservation laws and balance laws with spatially varying flux
 *functions}, author={Bale, D.S. and LeVeque, R.J. and Mitran, S. and Rossmanith, J.A.}, journal={SIAM Journal on
 *Scientific Computing}, volume={24}, number={3}, pages={955--978}, year={2002}}
 *
 *   @book{leveque2002finite,
 *         Author = {LeVeque, R. J.},
 *         Publisher = {Cambridge University Press},
 *         Title = {Finite Volume Methods for Hyperbolic Problems},
 *         Volume = {31},
 *         Year = {2002}}
 *
 *   @webpage{levequeclawpack,
 *            Author = {LeVeque, R. J.},
 *            Lastchecked = {January, 05, 2011},
 *            Title = {Clawpack Sofware},
 *            Url = {https://github.com/clawpack/clawpack-4.x/blob/master/geoclaw/2d/lib}}
 *
 ****
 */

#pragma once

#include <cmath>
#include <x86intrin.h>

namespace Solvers {

  template <class T>
  class FWaveSimdSolver {
  private:
    const T dryTol_;
    const T zeroTol_;
    const T halfGravity_;
    const T sqrtGravity_;

    __m512d v_zero_;
    __m512d v_dryTol_;
    __m512d v_half_;
    __m512d v_zeroTol_;
    __m512d v_neg_zeroTol_;
    __m512d v_halfGravity_;
    __m512d v_sqrtGravity_;

  public:
    /**
     * FWaveSimd Constructor, takes three problem parameters
     * @param dryTol "dry tolerance": if the water height falls below dryTol, wall boundary conditions are applied
     * (default value is 100)
     * @param gravity takes the value of the gravity constant (default value is 9.81 m/s^2)
     * @param zeroTol computed f-waves with an absolute value < zeroTol are treated as static waves (default value is
     * 10^{-7})
     */
    FWaveSimdSolver(T dryTol = T(1.0), T gravity = T(9.81), T zeroTol = T(0.0000001)):
      dryTol_(dryTol),
      zeroTol_(zeroTol),
      halfGravity_(T(0.5) * gravity),
      sqrtGravity_(std::sqrt(gravity)) {
        v_zero_ = _mm512_setzero_pd();
        v_dryTol_ = _mm512_set1_pd(dryTol_);
        v_half_ = _mm512_set1_pd(0.5);
        v_zeroTol_ = _mm512_set1_pd(zeroTol_);
        v_neg_zeroTol_ = _mm512_sub_pd(v_zero_, v_zeroTol_);
        v_halfGravity_ = _mm512_set1_pd(halfGravity_);
        v_sqrtGravity_ = _mm512_set1_pd(sqrtGravity_);
      }

    /**
     * Takes the water height, discharge and bathymatry in the left and right cell
     * and computes net updates (left and right going waves) according to the f-wave approach.
     * It also returns the maximum wave speed.
     */
    void computeNetUpdates(
      __m512d  hLeft,
      __m512d  hRight,
      __m512d  huLeft,
      __m512d  huRight,
      __m512d  bLeft,
      __m512d  bRight,
      __m512d& o_hUpdateLeft,
      __m512d& o_hUpdateRight,
      __m512d& o_huUpdateLeft,
      __m512d& o_huUpdateRight,
      __m512d& o_maxWaveSpeed
    ) const {
      // Check if left and right wet
      __mmask8 wetL = _mm512_cmp_pd_mask(hLeft, v_dryTol_, _CMP_GE_OQ);
      __mmask8 wetR = _mm512_cmp_pd_mask(hRight, v_dryTol_, _CMP_GE_OQ);
      // Check which case applies for left and right
      __mmask8 wetDry = wetL & ~wetR;
      __mmask8 dryWet = ~wetL & wetR;
      __mmask8 dryDry = ~wetL & ~wetR;

      //WetDry Case
      hRight = _mm512_mask_mov_pd(hRight, wetDry, hLeft);
      huRight = _mm512_mask_mov_pd(huRight, wetDry, _mm512_sub_pd(v_zero_, huLeft));
      bRight = _mm512_mask_mov_pd(bRight, wetDry, bLeft);

      //DryWet Case
      hLeft = _mm512_mask_mov_pd(hLeft, dryWet, hRight);
      huLeft = _mm512_mask_mov_pd(huLeft, dryWet, _mm512_sub_pd(v_zero_, huRight));
      bLeft = _mm512_mask_mov_pd(bLeft, dryWet, bRight);

      //DryDry Case
      hLeft = _mm512_mask_mov_pd(hLeft, dryDry, v_dryTol_);
      hRight = _mm512_mask_mov_pd(hRight, dryDry, v_dryTol_);

      huLeft = _mm512_mask_mov_pd(huLeft, dryDry, v_zero_);
      huRight = _mm512_mask_mov_pd(huRight, dryDry, v_zero_);

      bLeft = _mm512_mask_mov_pd(bLeft, dryDry, v_zero_);
      bRight = _mm512_mask_mov_pd(bRight, dryDry, v_zero_);

      // Velocity on the left side of the edge
      __m512d uLeft = _mm512_div_pd(huLeft ,hLeft);
      // Velocity on the right side of the edge
      __m512d uRight = _mm512_div_pd(huRight ,hRight);

      /// Wave speeds of the f-waves
      __m512d waveSpeeds0 = _mm512_setzero_pd();
      __m512d waveSpeeds1 = _mm512_setzero_pd();

      fWaveComputeWaveSpeeds(
        hLeft, hRight, huLeft, huRight, uLeft, uRight, bLeft, bRight, waveSpeeds0, waveSpeeds1
      ); // 20 FLOPs (incl. 3 sqrt, 1 div, 2 min/max)

      // Variables to store the two f-waves
      __m512d fWaves0 = _mm512_setzero_pd();
      __m512d fWaves1 = _mm512_setzero_pd();

      // Compute the decomposition into f-waves
      fWaveComputeWaveDecomposition(
        hLeft, hRight, huLeft, huRight, uLeft, uRight, bLeft, bRight, waveSpeeds0, waveSpeeds1, fWaves0, fWaves1
      ); // 23 FLOPs (incl. 1 div)

      // Compute the net-updates

      //////// 1st wave family ///////////
      __mmask8 left0 = _mm512_cmp_pd_mask(waveSpeeds0, v_neg_zeroTol_, _CMP_LT_OQ);
      __mmask8 right0 = _mm512_cmp_pd_mask(waveSpeeds0, v_zeroTol_, _CMP_GT_OQ);
      __mmask8 split0 = ~(left0 | right0);

      __m512d fw0_ws0 = _mm512_mul_pd(fWaves0, waveSpeeds0);
      __m512d half_fw0 = _mm512_mul_pd(v_half_, fWaves0);
      __m512d half_fw0_ws0 = _mm512_mul_pd(half_fw0, waveSpeeds0);
      // Left Going
      o_hUpdateLeft = _mm512_mask_add_pd(o_hUpdateLeft, left0, o_hUpdateLeft, fWaves0);
      o_huUpdateLeft = _mm512_mask_add_pd(o_huUpdateLeft, left0, o_huUpdateLeft, fw0_ws0);
      //Right Going
      o_hUpdateRight = _mm512_mask_add_pd(o_hUpdateRight, right0, o_hUpdateRight, fWaves0);
      o_huUpdateRight = _mm512_mask_add_pd(o_huUpdateRight, right0, o_huUpdateRight, fw0_ws0);
      //Split waves
      o_hUpdateLeft = _mm512_mask_add_pd(o_hUpdateLeft, split0, o_hUpdateLeft, half_fw0);
      o_huUpdateLeft = _mm512_mask_add_pd(o_huUpdateLeft, split0, o_huUpdateLeft, half_fw0_ws0);
      o_hUpdateRight = _mm512_mask_add_pd(o_hUpdateRight, split0, o_hUpdateRight, half_fw0);
      o_huUpdateRight = _mm512_mask_add_pd(o_huUpdateRight, split0, o_huUpdateRight, half_fw0_ws0);

      //////// 2nd wave family ///////////
      __mmask8 right1 = _mm512_cmp_pd_mask(waveSpeeds1, v_zeroTol_, _CMP_GT_OQ);
      __mmask8 left1 = _mm512_cmp_pd_mask(waveSpeeds1, v_neg_zeroTol_, _CMP_LT_OQ);
      __mmask8 split1 = ~(left1 | right1);

      __m512d fw1_ws1 = _mm512_mul_pd(fWaves1, waveSpeeds1);
      __m512d half_fw1 = _mm512_mul_pd(v_half_, fWaves1);
      __m512d half_fw1_ws1 = _mm512_mul_pd(half_fw1, waveSpeeds1);
      //Right Going
      o_hUpdateRight = _mm512_mask_add_pd(o_hUpdateRight, right1, o_hUpdateRight, fWaves1);
      o_huUpdateRight = _mm512_mask_add_pd(o_huUpdateRight, right1, o_huUpdateRight, fw1_ws1);
      // Left Going
      o_hUpdateLeft = _mm512_mask_add_pd(o_hUpdateLeft, left1, o_hUpdateLeft, fWaves1);
      o_huUpdateLeft = _mm512_mask_add_pd(o_huUpdateLeft, left1, o_huUpdateLeft, fw1_ws1);
      //Split waves
      o_hUpdateLeft = _mm512_mask_add_pd(o_hUpdateLeft, split1, o_hUpdateLeft, half_fw1);
      o_huUpdateLeft = _mm512_mask_add_pd(o_huUpdateLeft, split1, o_huUpdateLeft, half_fw1_ws1);
      o_hUpdateRight = _mm512_mask_add_pd(o_hUpdateRight, split1, o_hUpdateRight, half_fw1);
      o_huUpdateRight = _mm512_mask_add_pd(o_huUpdateRight, split1, o_huUpdateRight, half_fw1_ws1);

      // Compute maximum wave speed (-> CFL-condition)
      // 0x8 = clear sign bit, 0x3 = absolute max
      o_maxWaveSpeed = _mm512_range_pd(waveSpeeds0, waveSpeeds1, 0x8 | 0x3);
    }

    void fWaveComputeWaveSpeeds(
      const __m512d hLeft,
      const __m512d hRight,
      const __m512d huLeft,
      const __m512d huRight,
      const __m512d uLeft,
      const __m512d uRight,
      const __m512d bLeft,
      const __m512d bRight,
      __m512d&      o_waveSpeed0,
      __m512d&      o_waveSpeed1
    ) const {
      // Helper variables for sqrt of h:
      __m512d sqrtHLeft  = _mm512_sqrt_pd(hLeft);
      __m512d sqrtHRight = _mm512_sqrt_pd(hRight);

      // Compute eigenvalues of the jacobian matrices in states Q_{i-1} and Q_{i}
      __m512d characteristicSpeed0 = _mm512_fnmadd_pd(v_sqrtGravity_, sqrtHLeft, uLeft);
      __m512d characteristicSpeed1 = _mm512_fmadd_pd(v_sqrtGravity_, sqrtHRight, uRight);

      // Compute "Roe averages"
      __m512d hRoe = _mm512_mul_pd(v_half_, _mm512_add_pd(hRight, hLeft));
      __m512d sqrtHRoe = _mm512_sqrt_pd(hRoe);
      __m512d uRoe = _mm512_fmadd_pd(uLeft, sqrtHLeft, _mm512_mul_pd(uRight, sqrtHRight));
      uRoe = _mm512_div_pd(uRoe, _mm512_add_pd(sqrtHLeft, sqrtHRight));

      // Compute "Roe speeds" from Roe averages
      __m512d roeSpeed0 = _mm512_fnmadd_pd(v_sqrtGravity_, sqrtHRoe, uRoe);
      __m512d roeSpeed1 = _mm512_fmadd_pd(v_sqrtGravity_, sqrtHRoe, uRoe);

      // Compute Eindfeldt speeds (returned as output parameters)
      // 0x0 = Minumum, 0x4 = sign from compare result
      o_waveSpeed0 = _mm512_range_pd(characteristicSpeed0, roeSpeed0, 0x4 | 0x0);
      // 0x1 = Maximum, 0x4 = sign from compare result
      o_waveSpeed1 = _mm512_range_pd(characteristicSpeed1, roeSpeed1, 0x4 | 0x1);
    }

    void fWaveComputeWaveDecomposition(
      const __m512d hLeft,
      const __m512d hRight,
      const __m512d huLeft,
      const __m512d huRight,
      const __m512d uLeft,
      const __m512d uRight,
      const __m512d bLeft,
      const __m512d bRight,
      const __m512d waveSpeed0,
      const __m512d waveSpeed1,
      __m512d&      o_fWave0,
      __m512d&      o_fWave1
    ) const {
      // Calculate modified (bathymetry) flux difference
      // f(Q_i) - f(Q_{i-1}) -> serve as right hand sides
      __m512d fDif0 = _mm512_sub_pd(huRight, huLeft);

      __m512d hR2 = _mm512_mul_pd(hRight, hRight);
      __m512d hL2 = _mm512_mul_pd(hLeft,  hLeft);
      __m512d termR = _mm512_fmadd_pd(v_halfGravity_, hR2, _mm512_mul_pd(huRight, uRight));
      __m512d termL = _mm512_fmadd_pd(v_halfGravity_, hL2, _mm512_mul_pd(huLeft, uLeft));
      __m512d fDif1 = _mm512_sub_pd(termR, termL);

      // \delta x \Psi[2]
      __m512d hSum = _mm512_add_pd(hRight, hLeft);
      __m512d bDif = _mm512_sub_pd(bRight, bLeft);

      fDif1 = _mm512_fmadd_pd(v_halfGravity_, _mm512_mul_pd(hSum, bDif), fDif1);

      // Solve linear system of equations to obtain f-waves:
      // (       1            1      ) ( o_fWave0 ) = ( fDif0 )
      // ( waveSpeed0     waveSpeed1 ) ( o_fWave1 )   ( fDif1 )

      // Compute the inverse of the wave speed difference:
      __m512d invSpeedDiff = _mm512_div_pd(_mm512_set1_pd(1.0), _mm512_sub_pd(waveSpeed1, waveSpeed0));
      // Compute f-waves:

      o_fWave0 = _mm512_mul_pd(_mm512_fmsub_pd(waveSpeed1, fDif0, fDif1), invSpeedDiff);
      o_fWave1 = _mm512_mul_pd(_mm512_fmadd_pd(_mm512_sub_pd(_mm512_setzero_pd(), waveSpeed0), fDif0, fDif1), invSpeedDiff);
    }
  };
} // namespace Solvers
