/**
 * @file ConvolutionTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "assignment_1/image_convolution/GaussianFilter.h"
#include "assignment_1/image_convolution/Image.h"
#include "assignment_1/image_convolution/Kernels.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

using ::testing::FloatEq;
using ::testing::Pointwise;

TEST(ConvolutionTest, SIMDandDefaultImplementationProduceSameResults) {
#if defined(__x86_64__) || defined(_M_AMD64)
    ImageRGB input_image = ImageRGB::fromBMP("resources/input.bmp");
    ImageRGB output_default{input_image.get_width(), input_image.get_height()};
    ImageRGB output_simd{input_image.get_width(), input_image.get_height()};
    GaussianFilter gaussian_filter{3, 3};
    int repetitions = 100;

    // Apply default kernel
    conv::apply_default(input_image, gaussian_filter, output_default, repetitions);

    // Apply SIMD kernel
    conv::apply_simd_intrinsics(input_image, gaussian_filter, output_simd, repetitions);

    // Compare the results
    ASSERT_THAT(output_default.get_green(), Pointwise(FloatEq(), output_simd.get_green()));
    ASSERT_THAT(output_default.get_red(), Pointwise(FloatEq(), output_simd.get_red()));
    ASSERT_THAT(output_default.get_blue(), Pointwise(FloatEq(), output_simd.get_blue()));
#else
    GTEST_SKIP() << "SIMD implementation not applicable for non-x86-based architecture!";
#endif
}