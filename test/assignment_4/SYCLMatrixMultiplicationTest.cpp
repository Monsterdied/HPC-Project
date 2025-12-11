/**
 * @file SYCLMatrixMultiplicationTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 07.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <sstream>
#include "assignment_4/matrix_multiplication/SYCLGEMMMatrixMultiplication.h"
#include "assignment_4/matrix_multiplication/SYCLGEPPMatrixMultiplication.h"
#include "assignment_4/matrix_multiplication/SYCLGEBPMatrixMultiplication.h"
#include "common/MatrixMultiplication.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using ::testing::DoubleNear;
using ::testing::Pointwise;

// Test fixture for parameterized matrix multiplication tests
class SYCLMatrixMultiplicationTest : public ::testing::TestWithParam<int> {
public:
    static constexpr double TEST_EPSILON = 1e-10;
    static constexpr unsigned int SEED = 42;
    static constexpr std::array<int, 4> TESTING_SIZE{/*16, 32, 64,*/ 128, 256, 512, 1024};
    static inline std::array<std::vector<double, AlignedAllocator<double, 8>>, 4> EXPECTED_RESULTS{};

    static void SetUpTestSuite() {
        std::ranges::transform(TESTING_SIZE, EXPECTED_RESULTS.begin(), [](const int size) {
            MatrixMultiplication<double> standardMatMul{size, SEED};
            return standardMatMul();
        });
    }
};

TEST_P(SYCLMatrixMultiplicationTest, Compare_Standard_And_GEMM_SYCL) {
    const int index = GetParam();
    SYCLGEMMMatrixMultiplication simdMatMul{TESTING_SIZE[index], SEED};

    const auto actualResult = simdMatMul();

    ASSERT_EQ(EXPECTED_RESULTS[index].size(), actualResult.size()) << "Result matrices have different sizes";
    ASSERT_THAT(actualResult, Pointwise(DoubleNear(TEST_EPSILON), EXPECTED_RESULTS[index]));
}

TEST_P(SYCLMatrixMultiplicationTest, Compare_Standard_And_GEPP_SYCL) {
    const int index = GetParam();
    SYCLGEPPMatrixMultiplication matMul{TESTING_SIZE[index], SEED};

    const auto actualResult = matMul();

    ASSERT_EQ(EXPECTED_RESULTS[index].size(), actualResult.size()) << "Result matrices have different sizes";
    ASSERT_THAT(actualResult, Pointwise(DoubleNear(TEST_EPSILON), EXPECTED_RESULTS[index]));
}

TEST_P(SYCLMatrixMultiplicationTest, Compare_Standard_And_GEBP_SYCL) {
    const int index = GetParam();
    SYCLGEBPMatrixMultiplication matMul{TESTING_SIZE[index], SEED};

    const auto actualResult = matMul();

    ASSERT_EQ(EXPECTED_RESULTS[index].size(), actualResult.size()) << "Result matrices have different sizes";
    ASSERT_THAT(actualResult, Pointwise(DoubleNear(TEST_EPSILON), EXPECTED_RESULTS[index]));
}

INSTANTIATE_TEST_SUITE_P(Matrix_16x16_to_512x512_Test, SYCLMatrixMultiplicationTest, ::testing::Range(0, 4),
                         [](const testing::TestParamInfo<SYCLMatrixMultiplicationTest::ParamType> &info) {
                             const size_t m = SYCLMatrixMultiplicationTest::TESTING_SIZE.at(info.param);
                             std::stringstream text{};
                             text << m << 'x' << m;
                             return text.str();
                         });
