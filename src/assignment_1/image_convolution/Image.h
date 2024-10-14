/**
 * @file Image.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#pragma once

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "common/Logger.h"

/**
 * @class ImageRGB
 * @brief Class for handling RGB images with optional padding.
 */
class ImageRGB {
    /** The width of the original image. */
    size_t _width;

    /** The height of the original image. */
    size_t _height;

    /** The padding in the X direction. */
    size_t _padX;

    /** The padding in the Y direction. */
    size_t _padY;

    /** The width of the padded image. */
    size_t _padWitdh;

    /** The height of the padded image. */
    size_t _padHeight;

    /**The red channel of the image. */
    std::vector<float> _red;

    /** The green channel of the image. */
    std::vector<float> _green;

    /** The blue channel of the image.*/
    std::vector<float> _blue;

    /** Type alias */
    using byte = unsigned char;

    /** Header size in bytes */
    constexpr static unsigned int BMP_HEADER_SIZE = 54;

public:
    /** Number of color channels in the image (RGB). */
    constexpr static short NUMBER_CHANNELS = 3;

    /**
     * @brief Constructor for ImageRGB class.
     * @param width The width of the original image.
     * @param height The height of the original image.
     * @param pad_x Optional padding in the X direction.
     * @param pad_y Optional padding in the Y direction.
     */
    ImageRGB(const size_t &width, const size_t &height, const size_t &pad_x = 0, const size_t &pad_y = 0);

    /**
     * Creates a new image from a BMP files given a filepath and optionally padding values.
     * @param path the path to the BMP file
     * @param pad_x Optional padding in the X direction.
     * @param pad_y Optional padding in the Y direction.s
     * @return ImageRGB instance
     */
    static ImageRGB fromBMP(const std::string &path, size_t pad_x = 0, size_t pad_y = 0);

    /**
     * @brief Equality operator.
     * @param rhs The other ImageRGB object to compare with.
     * @return True if the images are equal, false otherwise.
     */
    bool operator==(const ImageRGB &rhs) const;

    /**
     * @brief Inequality operator.
     * @param rhs The other ImageRGB object to compare with.
     * @return True if the images are not equal, false otherwise.
     */
    bool operator!=(const ImageRGB &rhs) const;

    /**
     * @brief Get the width of the original image.
     * @return Width of the original image.
     */
    [[nodiscard]] size_t get_width() const;

    /**
     * @brief Get the height of the original image.
     * @return Height of the original image.
     */
    [[nodiscard]] size_t get_height() const;

    /**
     * @brief Get the height of the padded image.
     * @return Height of the padded image.
     */
    [[nodiscard]] size_t get_pad_height() const;

    /**
     * @brief Get the width of the padded image.
     * @return Width of the padded image.
     */
    [[nodiscard]] size_t get_pad_width() const;

    /**
     * @brief Get the pointer to the red channel data.
     * @note Using a const version of this method causes Qt to display the image in grayscale.
     * @return Pointer to the red channel data.
     */
    [[nodiscard]] float *get_red_data();

    /**
     * @brief Get the pointer to the green channel data.
     * @note Using a const version of this method causes Qt to display the image in grayscale.
     * @return Pointer to the green channel data.
     */
    [[nodiscard]] float *get_green_data();

    /**
     * @brief Get the pointer to the green channel data.
     * @note Using a const version of this method causes Qt to display the image in grayscale.
     * @return Pointer to the green channel data.
     */
    [[nodiscard]] float *get_blue_data();

    /**
     * @brief Get the vector to the red channel data.
     * @return vector of the red channel data.
     */
    [[nodiscard]] std::vector<float> &get_red();

    /**
     * @brief Get the vector to the blue channel data.
     * @return vector of the blue channel data.
     */
    [[nodiscard]] std::vector<float> &get_green();

    /**
     * @brief Get the vector to the blue channel data.
     * @return vector of the blue channel data.
     */
    [[nodiscard]] std::vector<float> &get_blue();

    /**
     * @brief Get the index for the padded image data.
     * @param x The x-coordinate in the original image.
     * @param y The y-coordinate in the original image.
     * @return Index in the padded image data.
     */
    [[nodiscard]] size_t get_index(size_t x, size_t y) const;

    /**
     * @brief Get the index for the real (non-padded) image data.
     * @param x The x-coordinate in the padded image.
     * @param y The y-coordinate in the padded image.
     * @return Index in the real (non-padded) image data.
     */
    [[nodiscard]] size_t get_real_index(size_t x, size_t y) const;

    /**
     * @brief Get the total area of the original image.
     * @return Total area of the original image.
     */
    [[nodiscard]] size_t get_total_area() const { return _height * _width; }

    /**
     * @brief Get the total area of the padded image.
     * @return Total area of the padded image.
     */
    [[nodiscard]] size_t get_real_total_area() const;
};