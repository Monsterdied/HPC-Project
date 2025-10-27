/**
 * @file QuicksortTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 17.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "assignment_2/quicksort/Quicksort.h"
#include <algorithm>
#include <random>
#include <vector>
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using ::testing::DoubleEq;
using ::testing::Eq;
using ::testing::Pointwise;

/**
 * @class QuicksortTest
 * @brief Test fixture for the quicksort tests.
 *
 * The QuicksortTest class is a test fixture for setting up and tearing down the environment for quicksort tests.
 * It includes setup for generating random data for both integers and doubles.
 */
class QuicksortTest : public ::testing::Test {

protected:
    /**
     * Random seed for generating test data.
     */
    static constexpr unsigned long SEED = 42;

    /**
     * Number of elements to generate for testing.
     */
    static constexpr unsigned long NUM_ELEMENTS = 1000000;

    /**
     * Vector of double values to be sorted.
     */
    std::vector<double> valuesDouble;

    /**
     * Vector of integer values to be sorted.
     */
    std::vector<int> valuesInt;

    /**
     * @brief Sets up the test environment.
     *
     * Generates random data for both integers and doubles to be used in the tests.
     */
    void SetUp() override {
        valuesDouble.resize(NUM_ELEMENTS, 0.0);
        valuesInt.resize(NUM_ELEMENTS, 0);
        std::mt19937 gen{SEED};
        std::uniform_real_distribution<double> dis{0.0, 1000.0};

        std::generate_n(valuesDouble.begin(), NUM_ELEMENTS, [&dis, &gen]() { return dis(gen); });
        std::generate_n(valuesInt.begin(), NUM_ELEMENTS, [&dis, &gen]() { return static_cast<int>(dis(gen)); });
    }
};

/**
 * @brief Tests quicksort for integer values.
 *
 * This test generates a vector of random integers, sorts it using both std::sort and the implemented quicksort,
 * and asserts that the sorted vectors are equivalent.
 */
TEST_F(QuicksortTest, Test_Int) {
    std::vector<int> expectedVector = valuesInt;
    std::sort(expectedVector.begin(), expectedVector.end());
    hpc::quicksort(valuesInt);
    ASSERT_THAT(expectedVector, testing::Pointwise(Eq(), valuesInt));
}

/**
 * @brief Tests quicksort for double values.
 *
 * This test generates a vector of random doubles, sorts it using both std::sort and the implemented quicksort,
 * and asserts that the sorted vectors are equivalent.
 */
TEST_F(QuicksortTest, Test_Double) {
    std::vector<double> expectedVector = valuesDouble;
    std::sort(expectedVector.begin(), expectedVector.end());
    hpc::quicksort(valuesDouble);
    ASSERT_THAT(expectedVector, testing::Pointwise(DoubleEq(), valuesDouble));
}