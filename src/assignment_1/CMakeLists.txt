# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

####################################################################################
# Overall Assignment 1 - Library
####################################################################################
set(ASSIGNMENT_1_SRC
        matrix_multiplication/AVXMatrixMultiplication.h
        matrix_multiplication/AVXMatrixMultiplication.cpp
        image_convolution/GaussianFilter.h
        image_convolution/GaussianFilter.cpp
        image_convolution/Graphics.cpp
        image_convolution/Graphics.h
        image_convolution/Image.h
        image_convolution/Image.cpp
        image_convolution/Kernels.cpp
        image_convolution/Kernels.h
)
add_library(assignment_1_lib STATIC ${ASSIGNMENT_1_SRC})
target_include_directories(assignment_1_lib
        PUBLIC
        ..
)
target_link_libraries(assignment_1_lib
        PUBLIC
        common_utility
        benchmark::benchmark
        $<$<BOOL:${ASSIGNMENT_1_GRAPHICS}>:Qt5::Widgets>
)
if(${HPCLab_ASSIGNMENT_1_GRAPHICS})
    target_compile_definitions(assignment_1_lib PRIVATE GRAPHICS)
endif()
# Enable AVX and AVX2 compiler flags
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # March Native simply enables everything that is available on this processor.
    # Here we would require the subsets: -mavx, -mavx2 and -mfma
    target_compile_options(assignment_1_lib PRIVATE -march=native)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(assignment_1_lib PRIVATE /arch:AVX /arch:AVX2)
endif()

####################################################################################
# Exercise 3 - Vectorization of 2D image convolution using AVX2 Intel Intrinsic
####################################################################################
add_executable(assignment_1_convolution image_convolution/main.cpp)
target_link_libraries(assignment_1_convolution
        PRIVATE
        assignment_1_lib
        argparse::argparse
)
file(COPY "${PROJECT_SOURCE_DIR}/resources/input.bmp" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
####################################################################################
# Exercise 4 - The perfect DGEMM micro-kernel
####################################################################################

find_path(LIKWID_INCLUDE_DIR likwid-marker.h)
find_library(LIKWID_LIBRARY likwid)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
add_definitions(-DLIKWID_PERFMON)

add_executable(assignment_1_matrixMul matrix_multiplication/main.cpp)
target_include_directories(assignment_1_matrixMul PRIVATE ${LIKWID_INCLUDE_DIR})
target_link_libraries(assignment_1_matrixMul
        PRIVATE
        assignment_1_lib
        benchmark::benchmark_main
        ${LIKWID_LIBRARY}
)
####################################################################################
# Exercise 5 - Analyzing with a simple Physics Simulation with Likwid-perfctr
####################################################################################
find_path(LIKWID_INCLUDE_DIR likwid-marker.h)
find_library(LIKWID_LIBRARY likwid)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
add_definitions(-DLIKWID_PERFMON)

if (NOT LIKWID_INCLUDE_DIR OR NOT LIKWID_LIBRARY)
    message(FATAL_ERROR "LIKWID not found. Set CMAKE_PREFIX_PATH or provide LIKWID_INCLUDE_DIR/LIKWID_LIBRARY.")
endif()

add_executable(assignment_1_game likwid/main.cpp)
target_include_directories(assignment_1_game PRIVATE ${LIKWID_INCLUDE_DIR})
target_link_libraries(assignment_1_game
        PRIVATE
        assignment_1_lib
        ${LIKWID_LIBRARY}
        Threads::Threads
)
