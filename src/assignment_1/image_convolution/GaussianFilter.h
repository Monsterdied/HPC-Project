/**
 * @file Filter.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#pragma once

#include <cmath>
#include <exception>
#include <stdexcept>
#include <vector>
#include "common/AlignedAllocator.h"

/**
 * @class GaussianFilter
 * @brief A class to represent a 2D filter which can be initialized using a Gaussian distribution.
 */
class GaussianFilter {
    /** Alignment size for memory allocation. */
    constexpr static size_t ALIGNMENT{64};

    /** The width of the filter. */
    size_t _width;

    /** The height of the filter. */
    size_t _height;

    /** Half of the filter width. */
    size_t _half_width;

    /** Half of the filter height. */
    size_t _half_height;

    /** Storage for the filter data with alignment. */
    std::vector<float, AlignedAllocator<float, ALIGNMENT>> _imageData;

public:
    /**
     * Constructs a Filter with specified width and height.
     * @param width The width of the filter. Must be an odd number.
     * @param height The height of the filter. Must be an odd number.
     * @throws std::invalid_argument if width or height is not an odd number.
     */
    GaussianFilter(const size_t &width, const size_t &height);

    /**
     * Gets the linear index from 2D coordinates.
     * @param x The x-coordinate.
     * @param y The y-coordinate.
     * @return The linear index in the filter data.
     */
    [[nodiscard]] size_t get_index(size_t x, size_t y) const;

    /**
     * Gets the linear index from relative 2D coordinates centered on the filter.
     * @param x The x-coordinate relative to the center.
     * @param y The y-coordinate relative to the center.
     * @return The linear index in the filter data.
     */
    [[nodiscard]] size_t get_rel_index(int x, int y) const;

    /**
     * Gets the total size of the filter (width * height).
     * @return The total number of elements in the filter.
     */
    [[nodiscard]] size_t get_total_size() const;

    /**
     * Gets the width of the filter.
     * @return The width of the filter.
     */
    [[nodiscard]] size_t get_width() const;

    /**
     * Gets the height of the filter.
     * @return The height of the filter.
     */
    [[nodiscard]] size_t get_height() const;

    /**
     * Gets half of the width of the filter.
     * @return Half of the width of the filter.
     */
    [[nodiscard]] size_t get_half_width() const;

    /**
     * Gets half of the height of the filter.
     * @return Half of the height of the filter.
     */
    [[nodiscard]] size_t get_half_height() const;

    /**
     * Gets a pointer to the filter data.
     * @return A constant pointer to the filter data.
     */
    [[nodiscard]] const float *get_data() const;

private:
    /**
     * Initializes the filter data using a Gaussian distribution.
     */
    void init_with_gaussian();
};