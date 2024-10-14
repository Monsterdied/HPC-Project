/**
 * @file Graphics.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 16.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 * Adapted and Modernized based on the version by Ravil Dorozhinski (ravil.dorozhinskii@tum.de)
 */

#pragma once

#include <string>
#include <vector>

#ifdef GRAPHICS
#include <QApplication>
#include <QLabel>
#include <QPushButton>
#endif

#include "Image.h"

/**
 * A class to manage and display graphical content using Qt.
 * The class itself manages a singletone instance of the QApplication class.
 * @note The display output is only enabled when compiled with `GRAPHICS`.
 */
class Graphics {
public:
    /**
     * @brief Destructor for the Graphics class.
     */
    ~Graphics();

    /**
     * @brief Initializes the Graphics instance.
     *
     * @param argc Argument count.
     * @param argv Argument values.
     * @return A pointer to the Graphics instance.
     */
    static Graphics *init_graphics(int argc, char **argv);

    /**
     * @brief Finishes the Graphics instance and cleans up.
     *
     * @return An integer denoting the status.
     */
    static int finish_graphics();

    /**
     * @brief Displays a window with the given image.
     *
     * @param image The image to be displayed.
     */
    void display_window(ImageRGB &image);

private:
    /**
     * @brief Private constructor for the Graphics class.
     *
     * @param argc Argument count.
     * @param argv Argument values.
     */
    Graphics(int argc, char **argv);

    /** Pointer to the Graphics singleton instance. */
    static Graphics *_instance;

    /** Pointer to the QApplication instance, stored as a void pointer. */
    void *_app;
};