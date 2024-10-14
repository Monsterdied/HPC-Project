/**
 * @file AVXMatrixMultiplicationTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "assignment_1/matrix_multiplication/AVXMatrixMultiplication.h"
#include <sstream>
#include "common/MatrixMultiplication.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using ::testing::DoubleNear;
using ::testing::FloatNear;
using ::testing::Pointwise;

// Custom tuple for holding test parameters
using MatrixSizeTuple = std::tuple<int>;

// Test fixture for parameterized matrix multiplication tests
class AVXMatrixMultiplicationTest : public ::testing::TestWithParam<MatrixSizeTuple> {
protected:
    static constexpr double TEST_EPSILON = 1e-10;
    static constexpr double TEST_EPSILON_FLOAT = 1e-3;
    static constexpr unsigned int SEED = 42;
};

/**
 * @brief Test case to compare the outputs of standard matrix multiplication and SIMD matrix multiplication.
 *
 * This test verifies that the outputs of the standard matrix multiplication and the SIMD-optimized
 * matrix multiplication are the same for a given set of matrix dimensions and seed.
 */
TEST_P(AVXMatrixMultiplicationTest, Compare_Standard_And_SIMD_Double) {
#if defined(__x86_64__) || defined(_M_AMD64)
    const int size = std::get<0>(GetParam());

    // Initialize standard and SIMD matrix multiplication instances
    MatrixMultiplication<double> standardMatMul{size, SEED};
    AVXMatrixMultiplication<double> simdMatMul{size, SEED};

    // Perform matrix multiplications
    auto standardResult = standardMatMul();
    auto simdResult = simdMatMul();

    // Assert that the sizes of the results are the same
    ASSERT_EQ(standardResult.size(), simdResult.size()) << "Result matrices have different sizes";

    // Assert that the contents of the results are the same
    ASSERT_THAT(simdResult, Pointwise(DoubleNear(TEST_EPSILON), standardResult));
#else
    GTEST_SKIP() << "SIMD implementation not applicable for non-x86-based architecture!";
#endif
}

TEST_P(AVXMatrixMultiplicationTest, Compare_Standard_And_SIMD_Float) {
#if defined(__x86_64__) || defined(_M_AMD64)
    const int size = std::get<0>(GetParam());

    // Initialize standard and SIMD matrix multiplication instances
    MatrixMultiplication<float> standardMatMul{size, SEED};
    AVXMatrixMultiplication<float> simdMatMul{size, SEED};

    // Perform matrix multiplications
    auto standardResult = standardMatMul();
    auto simdResult = simdMatMul();

    // Assert that the sizes of the results are the same
    ASSERT_EQ(standardResult.size(), simdResult.size()) << "Result matrices have different sizes";

    // Assert that the contents of the results are the same
    ASSERT_THAT(simdResult, Pointwise(FloatNear(TEST_EPSILON_FLOAT), standardResult));
#else
    GTEST_SKIP() << "SIMD implementation not applicable for non-x86-based architecture!";
#endif
}

INSTANTIATE_TEST_SUITE_P(Matrix_16x16_to_512x512_Test, AVXMatrixMultiplicationTest,
                         ::testing::Values(16, 32, 64, 128, 256, 512),
                         [](const testing::TestParamInfo<AVXMatrixMultiplicationTest::ParamType> &info) {
                             const size_t m = std::get<0>(info.param);
                             std::stringstream text{};
                             text << m << 'x' << m;
                             return text.str();
                         });
