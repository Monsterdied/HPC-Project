/**
 * @file Graphics.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#include "Graphics.h"

Graphics *Graphics::_instance = nullptr;
Graphics *Graphics::init_graphics(int argc, char **argv) {
    if (_instance == nullptr) {
        _instance = new Graphics(argc, argv);
    }
    return _instance;
}

int Graphics::finish_graphics() {
    if (_instance != nullptr) {
        delete _instance;
    }
    return 0;
}

Graphics::Graphics(int argc, char **argv) {
#ifdef GRAPHICS
    _app = reinterpret_cast<void *>(new QApplication(argc, argv));
#endif
}

Graphics::~Graphics() {
#ifdef GRAPHICS
    if (_instance != nullptr) {
        delete reinterpret_cast<QApplication *>(_app);
    }
#endif
}

void Graphics::display_window(ImageRGB &img) {
#ifdef GRAPHICS
    QImage myImage(img.get_pad_width(), img.get_pad_height(), QImage::Format_RGB32);

    const float *red = img.get_red_data();
    const float *green = img.get_green_data();
    const float *blue = img.get_blue_data();

    QColor color;
    for (int y = 0; y < img.get_pad_height(); ++y) {
        for (int x = 0; x < img.get_pad_width(); ++x) {
            const size_t coord = img.get_real_index(x, y);
            color.setRgb(static_cast<int>(red[coord] * 255), static_cast<int>(green[coord] * 255),
                         static_cast<int>(blue[coord] * 255));
            myImage.setPixel(x, img.get_pad_height() - y - 1, color.rgba());
        }
    }

    QLabel myLabel;
    myLabel.setPixmap(QPixmap::fromImage(myImage));

    myLabel.show();

    reinterpret_cast<QApplication *>(_app)->exec();
#endif
}