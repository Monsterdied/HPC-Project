/**
 * @file Definitions.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 10.10.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <array>
#include <map>
#include <string>

#include "common/AlignedAllocator.h"
#include "common/ContainerUtility.h"

namespace hpc::heat {

    /**
     * @brief Default end time for the heat diffusion simulation.
     *
     * This constant defines the default time (in seconds) at which
     * the heat diffusion simulation will end.
     */
    constexpr double DEFAULT_T_END = 1.0;

    /**
     * @brief Default time interval for plotting.
     *
     * This constant defines the default time interval (in seconds)
     * between successive plots of the heat diffusion results.
     */
    constexpr double DEFAULT_DT = DEFAULT_T_END / 10;

    /**
     * @brief Default thermal diffusivity of the material.
     *
     * This constant defines the default thermal diffusivity, which
     * is a measure of the rate at which heat spreads through the material.
     */
    constexpr double DEFAULT_DIFFUSIVITY = 0.1;

    /**
     * @brief Default domain size for the simulation.
     *
     * This constant defines the default size of the simulation domain
     * in the x and y dimensions respectively.
     */
    constexpr std::array<double, 2> DEFAULT_DOMAIN_SIZE = {1.0, 1.0};

    /**
     * @brief Default domain offset for the simulation.
     *
     * This constant defines the default offset (origin) of the simulation domain
     * in the x and y dimensions respectively.
     */
    constexpr std::array<double, 2> DEFAULT_DOMAIN_OFFSET = {-0.5, -0.5};

    /**
     * @brief Alignment boundary for memory allocation.
     *
     * This constant specifies the alignment requirement (in bytes) for
     * memory allocation of simulation data structures.
     */
    constexpr size_t ALIGNMENT = 32;

    /**
     * @brief Type alias for a vector of doubles with a specific alignment.
     *
     * This type alias defines a vector of double-precision floats that
     * utilizes the aligned allocator with specified alignment.
     */
    using vector_type = aligned_vector<double, ALIGNMENT>;
    using vector_type_float = aligned_vector<float, ALIGNMENT>;

    /** The enum Mode determines the computation kernel in the main method */
    enum class MODE : char {
        /** Use the existing OpenMP backend */
        OpenMP,
        /** Use the naive SYCL implementation */
        SYCL_Naive,
        /** Use the optimized SYCL implementation */
        SYCL_Optimized,
        SYCL_Optimized_float
    };

    /** Mapping from string to enum mode */
    static inline const std::map<std::string, MODE> stringToMode{
        {"open-mp", MODE::OpenMP},
        {"sycl-naive", MODE::SYCL_Naive},
        {"sycl-optimized", MODE::SYCL_Optimized},
        {"sycl-optimized-float", MODE::SYCL_Optimized_float},
    };

    /** Mapping from enum mode to string */
    static inline const std::map<MODE, std::string> modeToString{
        {MODE::OpenMP, "open-mp"},
        {MODE::SYCL_Naive, "sycl-naive"},
        {MODE::SYCL_Optimized, "sycl-optimized"},
        {MODE::SYCL_Optimized_float, "sycl-optimized-float"},
    };

    /**
     * @brief Parses a string to convert it into a MODE enum value.
     *
     * @param str The string to be converted. Expected values are "open-mp", "sycl-naive", "sycl-optimized".
     * @return The corresponding MODE enum value.
     * @throws std::invalid_argument if the string does not correspond to any MODE enum value.
     */
    inline MODE parse_mode(const std::string &str) {
        try {
            return stringToMode.at(str);
        } catch (const std::out_of_range &) {
            std::stringstream msg{};
            msg << "Unknown mode '" << str << "' is not contained in [ open-mp, sycl-naive, sycl-optimized , sycl-optimized-float]";
            throw std::invalid_argument{msg.str()};
        }
    }

    /**
     * @brief Converts a MODE enum value to its corresponding string representation.
     *
     * @param mode The MODE enum value to be converted.
     * @return The corresponding string representation of the MODE enum value.
     * @throws std::invalid_argument if the MODE enum value does not have a corresponding string.
     */
    inline std::string to_string(const MODE mode) {
        try {
            return modeToString.at(mode);
        } catch (const std::out_of_range &) {
            throw std::invalid_argument{"Unknown mode"};
        }
    }

} // namespace hpc::heat
