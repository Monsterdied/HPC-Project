/**
 * @file OMPAVXMatrixMultiplicationTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 19.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <sstream>
#include "assignment_2/matrix_multiplication/OMPLoopAVXMatrixMultiplication.h"
#include "assignment_2/matrix_multiplication/OMPTaskAVXMatrixMultiplication.h"
#include "common/MatrixMultiplication.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using ::testing::DoubleNear;
using ::testing::Pointwise;

// Custom tuple for holding test parameters
using MatrixSizeTuple = std::tuple<int>;

// Test fixture for parameterized matrix multiplication tests
class OMPAVXMatrixMultiplicationTest : public ::testing::TestWithParam<MatrixSizeTuple> {
protected:
    static constexpr double TEST_EPSILON = 1e-10;
    static constexpr unsigned int SEED = 42;
};

/**
 * @brief Test case to compare the outputs of standard matrix multiplication and SIMD matrix multiplication.
 *
 * This test verifies that the outputs of the standard matrix multiplication and the SIMD-optimized
 * matrix multiplication are the same for a given set of matrix dimensions and seed.
 */
TEST_P(OMPAVXMatrixMultiplicationTest, Compare_Standard_And_OMP_SIMD_LoopBased) {
#if defined(__x86_64__) || defined(_M_AMD64)
    const int s = std::get<0>(GetParam());

    // Initialize standard and SIMD matrix multiplication instances
    MatrixMultiplication<double> standardMatMul{s, SEED};
    OMPLoopAVXMatrixMultiplication ompLoopMatMul{s, 256, 128, 256, 2, 2, SEED};
    //OMPTaskAVXMatrixMultiplication ompTaskMatMul{s, 256, 128, 256, 2, 2, SEED};

    // Perform matrix multiplications
    auto standardResult = standardMatMul();
    auto ompLoopResult = ompLoopMatMul();
    //auto ompTaskResult = ompTaskMatMul();

    // Assert that the sizes of the results are the same
    ASSERT_EQ(standardResult.size(), ompLoopResult.size()) << "Result matrices have different sizes";

    // Assert that the contents of the results are the same
    EXPECT_THAT(ompLoopResult, Pointwise(DoubleNear(TEST_EPSILON), standardResult));
    //EXPECT_THAT(ompTaskResult, Pointwise(DoubleNear(TEST_EPSILON), standardResult));
#else
    GTEST_SKIP() << "SIMD implementation not applicable for non-x86-based architecture!";
#endif
}

INSTANTIATE_TEST_SUITE_P(Matrix_16x16_to_512x512_Test, OMPAVXMatrixMultiplicationTest,
                         ::testing::Values(16, 32, 64, 128, 256, 512),
                         [](const testing::TestParamInfo<OMPAVXMatrixMultiplicationTest::ParamType> &info) {
                             const size_t s = std::get<0>(info.param);
                             std::stringstream text{};
                             text << s << 'x' << s;
                             return text.str();
                         });
