/**
 * @file Kernels.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#pragma once

#include <chrono>
#include <map>
#include <stdexcept>
#include <string>
#if defined(__x86_64__) || defined(_M_AMD64)
#include <immintrin.h>
#endif

#include "GaussianFilter.h"
#include "Image.h"
#include "common/Logger.h"

namespace conv {

    /**
     * @brief A registry for kernel functions.
     *
     * This map holds the different implementations of the convolution functions,
     * which are used for applying Gaussian filters on images. Each implementation
     * can be accessed using a string key.
     */
    const extern std::map<std::string,
                          std::function<void(ImageRGB &, const GaussianFilter &, ImageRGB &, const size_t &)>>
        KERNEL_REGISTRY;

    /**
     * @brief Applies the default convolution method.
     *
     * This function applies the Gaussian filter to the input image and stores the result
     * in the output image. The operation is repeated a specified number of times.
     *
     * @param input The input image.
     * @param filter The Gaussian filter to apply.
     * @param output The output image to store the result.
     * @param repetitions The number of times to repeat the operation.
     */
    void apply_default(ImageRGB &input, const GaussianFilter &filter, ImageRGB &output, const size_t &repetitions);

    /**
     * @brief Applies the convolution method using SIMD intrinsics.
     *
     * This function applies the Gaussian filter to the input image and stores the result
     * in the output image using SIMD intrinsics for improved performance. The operation
     * is repeated a specified number of times.
     *
     * @param input The input image.
     * @param filter The Gaussian filter to apply.
     * @param output The output image to store the result.
     * @param repetitions The number of times to repeat the operation.
     */
    void apply_simd_intrinsics(ImageRGB &input, const GaussianFilter &filter, ImageRGB &output,
                               const size_t &repetitions);

    /**
     * @brief Applies the convolution method using assembly.
     *
     * This function applies the Gaussian filter to the input image and stores the result
     * in the output image using assembly code for optimized performance. The operation
     * is repeated a specified number of times.
     *
     * @param input The input image.
     * @param filter The Gaussian filter to apply.
     * @param output The output image to store the result.
     * @param repetitions The number of times to repeat the operation.
     */
    void apply_asm(ImageRGB &input, const GaussianFilter &filter, ImageRGB &output, const size_t &repetitions);
} // namespace conv