/**
 * @file Kernels.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "Kernels.h"

namespace conv {

    const std::map<std::string, std::function<void(ImageRGB &, const GaussianFilter &, ImageRGB &, const size_t &)>>
        KERNEL_REGISTRY{{"default", apply_default}, {"simd", apply_simd_intrinsics}, {"asm", apply_asm}};

    void apply_default(ImageRGB &input, const GaussianFilter &filter, ImageRGB &output, const size_t &repetitions) {
        if (input != output) {
            throw std::invalid_argument("Input and output dimensions do not match");
        }
        const float *i_channels[ImageRGB::NUMBER_CHANNELS] = {input.get_red_data(), input.get_green_data(),
                                                              input.get_blue_data()};
        float *o_channels[ImageRGB::NUMBER_CHANNELS] = {output.get_red_data(), output.get_green_data(),
                                                        output.get_blue_data()};
        const float *filter_data = filter.get_data();

        const int k_half_width = filter.get_half_width();
        const int k_half_height = filter.get_half_height();

        const auto start = std::chrono::high_resolution_clock::now();
        for (size_t repeat = 0; repeat < repetitions; ++repeat) {
            for (size_t channel = 0; channel < ImageRGB::NUMBER_CHANNELS; ++channel) {
                for (size_t y = 0; y < input.get_height(); ++y) {
                    for (size_t x = 0; x < input.get_width(); ++x) {

                        float value = 0.0f;
                        for (int yy = -k_half_height; yy <= k_half_height; ++yy) {
                            for (int xx = -k_half_width; xx <= k_half_width; ++xx) {

                                value += (i_channels[channel][input.get_index(x + xx, y + yy)] *
                                          filter_data[filter.get_rel_index(xx, yy)]);
                            }
                        }
                        o_channels[channel][output.get_index(x, y)] = value;
                    }
                }
            }
        }
        const auto end = std::chrono::high_resolution_clock::now();
        const std::chrono::duration<double> elapse_time = end - start;
        LOG_INFO("Time spent in Computation Kernel: {} sec", elapse_time.count());
    }

    void apply_simd_intrinsics(ImageRGB &input, const GaussianFilter &filter, ImageRGB &output,
                               const size_t &repetitions) {
        if (input != output) {
            throw std::invalid_argument("Input and output dimensions do not match");
        }
        const float *i_channels[ImageRGB::NUMBER_CHANNELS] = {input.get_red_data(), input.get_green_data(),
                                                              input.get_blue_data()};
        float *o_channels[ImageRGB::NUMBER_CHANNELS] = {output.get_red_data(), output.get_green_data(),
                                                        output.get_blue_data()};
        const float *filter_data = filter.get_data();

        const int k_half_width = filter.get_half_width();
        const int k_half_height = filter.get_half_height();

        const auto start = std::chrono::high_resolution_clock::now();
        for (size_t repeat = 0; repeat < repetitions; ++repeat) {
            for (size_t channel = 0; channel < ImageRGB::NUMBER_CHANNELS; ++channel) {
                for (size_t y = 0; y < input.get_height(); ++y) {
                    for (size_t x = 0; x < input.get_width(); x += 8) {

                        //float value = 0.0f;
                        __m256 result = _mm256_setzero_ps();

                        for (int yy = -k_half_height; yy <= k_half_height; ++yy) {
                            for (int xx = -k_half_width; xx <= k_half_width; ++xx) {
                                __m256 coeff = _mm256_set1_ps(filter_data[filter.get_rel_index(xx, yy)]);
                                __m256 input_simd = _mm256_loadu_ps(&i_channels[channel][input.get_index(x + xx, y + yy)]);
                                result = _mm256_fmadd_ps(input_simd, coeff, result);

                                //value += (i_channels[channel][input.get_index(x + xx, y + yy)] *
                                //          filter_data[filter.get_rel_index(xx, yy)]);
                            }
                        }
                        _mm256_storeu_ps(&o_channels[channel][output.get_index(x, y)], result);
                        //o_channels[channel][output.get_index(x, y)] = value;
                    }
                }
            }
        }
        const auto end = std::chrono::high_resolution_clock::now();
        const std::chrono::duration<double> elapse_time = end - start;
        LOG_INFO("Time spent in Computation Kernel: {} sec", elapse_time.count());
    }

    void apply_asm(ImageRGB &input, const GaussianFilter &filter, ImageRGB &output, const size_t &repetitions) {
        if (input != output) {
            throw std::invalid_argument("Input and output dimensions do not match");
        }
        const float *i_channels[ImageRGB::NUMBER_CHANNELS] = {input.get_red_data(), input.get_green_data(),
                                                              input.get_blue_data()};
        float *o_channels[ImageRGB::NUMBER_CHANNELS] = {output.get_red_data(), output.get_green_data(),
                                                        output.get_blue_data()};
        const float *filter_data = filter.get_data();

        const int k_half_width = filter.get_half_width();
        const int k_half_height = filter.get_half_height();

        const auto start = std::chrono::high_resolution_clock::now();
        for (size_t repeat = 0; repeat < repetitions; ++repeat) {
            for (size_t channel = 0; channel < ImageRGB::NUMBER_CHANNELS; ++channel) {
                for (size_t y = 0; y < input.get_height(); ++y) {
                    for (size_t x = 0; x < input.get_width(); x += 8) {

                        //float value = 0.0f;
                        __m256 result;
                        asm("vxorps %0, %0, %0" : "=x"(result));

                        for (int yy = -k_half_height; yy <= k_half_height; ++yy) {
                            for (int xx = -k_half_width; xx <= k_half_width; ++xx) {
                                float coeff_single = filter_data[filter.get_rel_index(xx, yy)];
                                __m256 coeff;
                                asm("vbroadcastss %1, %0" : "=x"(coeff) : "m"(coeff_single));

                                const float *input_ptr = &i_channels[channel][input.get_index(x + xx, y + yy)];

                                __m256 input_simd;
                                asm("vmovups %1, %0" : "=x"(input_simd) : "m"(*input_ptr));
                                asm("vfmadd231ps %1, %2, %0": "+x"(result): "x"(input_simd), "x"(coeff));

                                //value += (i_channels[channel][input.get_index(x + xx, y + yy)] *
                                //          filter_data[filter.get_rel_index(xx, yy)]);
                            }
                        }

                        float *output_ptr = &o_channels[channel][output.get_index(x, y)];
                        asm volatile("vmovups %1, %0" : "=m"(*output_ptr) : "x"(result));
                        //o_channels[channel][output.get_index(x, y)] = value;
                    }
                }
            }
        }
        const auto end = std::chrono::high_resolution_clock::now();
        const std::chrono::duration<double> elapse_time = end - start;
        LOG_INFO("Time spent in Computation Kernel: {} sec", elapse_time.count());
    }
} // namespace conv
