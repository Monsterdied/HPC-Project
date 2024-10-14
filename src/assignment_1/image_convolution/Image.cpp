/**
 * @file Image.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "Image.h"

ImageRGB::ImageRGB(const size_t &width, const size_t &height, const size_t &pad_x, const size_t &pad_y)
    : _width{width},
      _height{height},
      _padX{pad_x},
      _padY{pad_y},
      _padWitdh{width + 2 * pad_x},
      _padHeight{height + 2 * pad_y},
      _red(get_real_total_area()),
      _green(get_real_total_area()),
      _blue(get_real_total_area()) {}

ImageRGB ImageRGB::fromBMP(const std::string &path, size_t pad_x, size_t pad_y) {
    // Check if file exists
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("File does not exist: " + path);
    }

    // Open the file
    std::fstream file(path, std::ios::in | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open the file: " + path);
    }

    // Read header
    byte header[BMP_HEADER_SIZE];
    file.read(reinterpret_cast<char *>(header), BMP_HEADER_SIZE);

    // Check if the file is a BMP
    if (header[0] != 'B' || header[1] != 'M') {
        throw std::runtime_error("File is not a BMP format: " + path);
    }

    // Check if the BMP file is compressed
    const unsigned compression = *reinterpret_cast<unsigned *>(header + 30);
    if (compression) {
        throw std::runtime_error("Compressed BMP files are not supported: " + path);
    }

    // Check if the image is 24-bit color format (8 bits per channel)
    const unsigned bits_per_pixel = *reinterpret_cast<short *>(header + 28);
    if (bits_per_pixel != (8 * NUMBER_CHANNELS)) {
        throw std::runtime_error("Image is not encoded in 24-bit color format: " + path);
    }

    // Retrieve info from the header
    const unsigned pixel_array_offset = *reinterpret_cast<unsigned *>(header + 10);
    const unsigned image_size = *reinterpret_cast<unsigned *>(header + 34);
    const unsigned height = *reinterpret_cast<unsigned *>(header + 22);
    const unsigned width = *reinterpret_cast<unsigned *>(header + 18);
    const unsigned padded_width = image_size / (3 * height);

    ImageRGB image(width, height, pad_x, pad_y);
    float *red = image.get_red_data();
    float *green = image.get_green_data();
    float *blue = image.get_blue_data();

    // Move the file cursor to the pixel array offset
    file.seekg(pixel_array_offset, std::fstream::beg);

    // Read pixel array
    const size_t pixel_array_size = NUMBER_CHANNELS * image.get_total_area();
    byte pixel_array[pixel_array_size];
    file.read(reinterpret_cast<char *>(pixel_array), pixel_array_size);

    // Close the file
    file.close();

    // Load pixel data into the image channels
    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            const size_t data_index = NUMBER_CHANNELS * (x + y * padded_width);
            const size_t image_index = image.get_index(x, y);

            blue[image_index] = static_cast<float>(pixel_array[data_index]) / 255.0f;
            green[image_index] = static_cast<float>(pixel_array[data_index + 1]) / 255.0f;
            red[image_index] = static_cast<float>(pixel_array[data_index + 2]) / 255.0f;
        }
    }

    LOG_DEBUG("Offset to PixelArray: {}", pixel_array_offset);
    LOG_DEBUG("Image width: {}", image.get_width());
    LOG_DEBUG("Padded width: {}", padded_width);
    LOG_DEBUG("Image height: {}", image.get_height());
    LOG_DEBUG("Image size: {}", image_size);
    LOG_DEBUG("Color planes: {}", *reinterpret_cast<short *>(header + 26));
    LOG_DEBUG("Bits per pixel: {}", bits_per_pixel);
    LOG_DEBUG("Image size: {}", *reinterpret_cast<unsigned *>(header + 34));
    LOG_DEBUG("Compression: {}", *reinterpret_cast<unsigned *>(header + 30));
    return image;
}

bool ImageRGB::operator==(const ImageRGB &rhs) const {
    return (_width == rhs._width) && (_height == rhs._height) && (_padWitdh == rhs._padWitdh) &&
           (_padHeight == rhs._padHeight);
}

bool ImageRGB::operator!=(const ImageRGB &rhs) const { return !((*this) == rhs); }

size_t ImageRGB::get_width() const { return _width; }

size_t ImageRGB::get_height() const { return _height; }

size_t ImageRGB::get_pad_height() const { return _padHeight; }

size_t ImageRGB::get_pad_width() const { return _padWitdh; }

float *ImageRGB::get_red_data() { return _red.data(); }

float *ImageRGB::get_green_data() { return _green.data(); }

float *ImageRGB::get_blue_data() { return _blue.data(); }

std::vector<float> &ImageRGB::get_red() { return _red; }

std::vector<float> &ImageRGB::get_green() { return _green; }

std::vector<float> &ImageRGB::get_blue() { return _blue; }

size_t ImageRGB::get_index(size_t x, size_t y) const { return (_padX + x) + (_padY + y) * _padWitdh; }

size_t ImageRGB::get_real_index(size_t x, size_t y) const { return x + y * _padWitdh; }

size_t ImageRGB::get_real_total_area() const { return _padHeight * _padWitdh; }
