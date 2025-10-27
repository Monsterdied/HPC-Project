/**
 * @file MatrixMultiplicationTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 17.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "assignment_2/shared_pi/HPCMath.h"
#include <cmath>
#include "gmock/gmock.h"
#include "gtest/gtest.h"

TEST(HPCMathTest, TestPi) {
    constexpr double TEST_EPSILON = 1e-10;
    constexpr double expectedPi = M_PI;
    EXPECT_NEAR(expectedPi, hpc::pi(hpc::parallel::atanCritical), TEST_EPSILON);
    EXPECT_NEAR(expectedPi, hpc::pi(hpc::parallel::atanReduction), TEST_EPSILON);
    EXPECT_NEAR(expectedPi, hpc::pi(hpc::serial::atan), TEST_EPSILON);
}