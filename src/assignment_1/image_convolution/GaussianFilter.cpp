/**
 * @file Filter.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 13.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "GaussianFilter.h"

GaussianFilter::GaussianFilter(const size_t &width, const size_t &height)
    : _width{width},
      _height{height},
      _half_width{width >> 1},
      _half_height{height >> 1},
      _imageData(width * height, 0.0f) {
    if (_width % 2 != 1 || _height % 2 != 1) {
        throw std::invalid_argument("Filter width and height must be an odd number");
    }
    this->init_with_gaussian();
}

void GaussianFilter::init_with_gaussian() {
    const auto deviation_x = static_cast<float>(_half_width * _half_width);
    const auto deviation_y = static_cast<float>(_half_height * _half_height);

    float sum = 0.0f;
    for (size_t y = 0; y < _height; ++y) {
        for (size_t x = 0; x < _width; ++x) {
            const auto shift_x = static_cast<float>((_half_width - x) * (_half_width - x));
            const auto shift_y = static_cast<float>((_half_height - y) * (_half_height - y));

            const float value = std::exp(-0.5 * ((shift_x / deviation_x) + (shift_y / deviation_y)));
            _imageData[get_index(x, y)] = value;
            sum += value;
        }
    }

    // Normalization i.e. sum over domain is equal to 1
    for (size_t y = 0; y < _height; ++y) {
        for (size_t x = 0; x < _width; ++x) {
            _imageData[get_index(x, y)] /= sum;
        }
    }
}

size_t GaussianFilter::get_index(size_t x, size_t y) const { return x + y * _width; }

size_t GaussianFilter::get_rel_index(int x, int y) const {
    // x and y are coordinates relative to the centre of a filter
    return get_index(_half_width + x, _half_height + y);
}

size_t GaussianFilter::get_total_size() const { return _width * _height; }

size_t GaussianFilter::get_width() const { return _width; }

size_t GaussianFilter::get_height() const { return _height; }

size_t GaussianFilter::get_half_width() const { return _half_width; }

size_t GaussianFilter::get_half_height() const { return _half_height; }

const float *GaussianFilter::get_data() const { return _imageData.data(); }
