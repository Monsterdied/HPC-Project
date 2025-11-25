/**
 * @file PowerIterationTest.cpp
 * @date 01.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "assignment_4/power_iteration/PowerIteration.h"
// Eigen 3.4 also comes with SYCL support and uses the same macro name
// Hence, we need to undef the macro from SYCL before including Eigen to avoid compilation issues
#ifdef SYCL_DEVICE_ONLY
#undef SYCL_DEVICE_ONLY
#endif
#include <Eigen/Core>
#include "assignment_4/power_iteration/SYCLPowerIteration.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using ::testing::DoubleNear;

template <PowerIterationType PowerIteration>
class PowerIterationTest : public testing::Test {
protected:
    static constexpr double TEST_EPSILON = 1e-3;
    static constexpr unsigned long TEST_SEED = 42;
    static constexpr size_t MAX_ITERATIONS = 10000;
};

TYPED_TEST_SUITE_P(PowerIterationTest);

TYPED_TEST_P(PowerIterationTest, EigenvalueComputation) {
    constexpr auto size = 5;

    // Instantiate the PowerIteration class
    TypeParam powerIteration{size, PowerIterationTest<TypeParam>::TEST_SEED};

    // Retrieve the matrix and convert it to Eigen::MatrixXd
    const auto &matrix = powerIteration.getMatrix();
    Eigen::MatrixXd eigenMatrix(size, size);
    for (size_t j = 0; j < size; ++j) {
        for (size_t i = 0; i < size; ++i) {
            eigenMatrix(i, j) = matrix[j * size + i];
        }
    }

    // Compute the reference eigenvalue using Eigen
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigenSolver(eigenMatrix);
    ASSERT_EQ(eigenSolver.info(), Eigen::Success) << "Eigen decomposition failed.";
    const double expectedEigenvalue = eigenSolver.eigenvalues().maxCoeff();

    // Compute the eigenvalue using the PowerIteration class
    const double actualEigenvalue = powerIteration(PowerIterationTest<TypeParam>::MAX_ITERATIONS);

    // Compare the computed eigenvalue with the reference eigenvalue
    EXPECT_NEAR(actualEigenvalue, expectedEigenvalue, PowerIterationTest<TypeParam>::TEST_EPSILON)
        << "Computed eigenvalue is not close to the reference eigenvalue.";
}

// List of PowerIteration types to test
using PowerIterationTypes = ::testing::Types<PowerIteration, SYCLPowerIteration>;

REGISTER_TYPED_TEST_SUITE_P(PowerIterationTest, EigenvalueComputation);

// Register the type-parameterized test case "PowerIterationTest"
INSTANTIATE_TYPED_TEST_SUITE_P(MyPowerIterationTests, PowerIterationTest, PowerIterationTypes);