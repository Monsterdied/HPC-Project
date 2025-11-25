/**
 * @file HeatEquationTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include "assignment_4/heat_equation/Strategies.h"

using ::testing::DoubleNear;

class HeatEquationTest : public testing::TestWithParam<hpc::heat::MODE> {
protected:
    static constexpr double TEST_EPSILON = 1e-3;
    static constexpr unsigned long TEST_SEED = 42;
    static constexpr size_t CELLS = 10;
    static constexpr hpc::heat::TemperatureData EXPECTED_INITIAL_TEMPERATURE_DATA{1.12559, 1.00004, 1.8825, 0.153438};
    static constexpr hpc::heat::TemperatureData EXPECTED_FINAL_TEMPERATURE_DATA{1.12559, 1.1188, 1.13255, 0.00288857};
};

TEST_P(HeatEquationTest, Test10) {
    using namespace hpc::heat;
    const MODE mode = GetParam();
    const auto heatSimulation = make_strategy(mode, CELLS, DEFAULT_DOMAIN_SIZE, DEFAULT_DOMAIN_OFFSET,
                                              DEFAULT_DIFFUSIVITY, DEFAULT_T_END, DEFAULT_DT, false);
    heatSimulation->initialize();

    const auto [actualInitAvg, actualInitMin, actualInitMax, actualInitMean] = heatSimulation->getTemperatureData();
    ASSERT_NEAR(actualInitAvg, EXPECTED_INITIAL_TEMPERATURE_DATA.averageTemperature, TEST_EPSILON);
    ASSERT_NEAR(actualInitMin, EXPECTED_INITIAL_TEMPERATURE_DATA.minTemperature, TEST_EPSILON);
    ASSERT_NEAR(actualInitMax, EXPECTED_INITIAL_TEMPERATURE_DATA.maxTemperature, TEST_EPSILON);
    ASSERT_NEAR(actualInitMean, EXPECTED_INITIAL_TEMPERATURE_DATA.meanDeviation, TEST_EPSILON);

    heatSimulation->run();

    const auto [actualFinalAvg, actualFinalMin, actualFinalMax, actualFinalMean] = heatSimulation->getTemperatureData();
    EXPECT_NEAR(actualFinalAvg, EXPECTED_FINAL_TEMPERATURE_DATA.averageTemperature, TEST_EPSILON);
    EXPECT_NEAR(actualFinalMin, EXPECTED_FINAL_TEMPERATURE_DATA.minTemperature, TEST_EPSILON);
    EXPECT_NEAR(actualFinalMax, EXPECTED_FINAL_TEMPERATURE_DATA.maxTemperature, TEST_EPSILON);
    EXPECT_NEAR(actualFinalMean, EXPECTED_FINAL_TEMPERATURE_DATA.meanDeviation, TEST_EPSILON);
}

INSTANTIATE_TEST_SUITE_P(Parallelization_Mode_Test, HeatEquationTest,
                         ::testing::Values(hpc::heat::MODE::OpenMP, hpc::heat::MODE::SYCL_Naive,
                                           hpc::heat::MODE::SYCL_Optimized),
                         [](const testing::TestParamInfo<HeatEquationTest::ParamType> &info) {
                             std::string str = hpc::heat::to_string(info.param);
                             std::replace(str.begin(), str.end(), '-', '_');
                             return str;
                         });