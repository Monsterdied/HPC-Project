# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

####################################################################################
# Overall Assignment 2 - Library
####################################################################################
set(ASSIGNMENT_2_SRC
        shared_pi/HPCMath.h
        shared_pi/HPCMath.cpp
        matrix_multiplication/OMPLoopAVXMatrixMultiplication.h
        matrix_multiplication/OMPLoopAVXMatrixMultiplication.cpp
        matrix_multiplication/OMPTaskAVXMatrixMultiplication.h
        matrix_multiplication/OMPTaskAVXMatrixMultiplication.cpp
        matrix_multiplication/OMPMatrixMultiplication.h
        matrix_multiplication/OMPMatrixMultiplication.cpp
        quicksort/Quicksort.h
)
add_library(assignment_2_lib STATIC ${ASSIGNMENT_2_SRC})
target_include_directories(assignment_2_lib
        PUBLIC
        ..
)
target_link_libraries(assignment_2_lib
        PUBLIC
        common_utility
        benchmark::benchmark
        OpenMP::OpenMP_CXX
)
# Enable AVX and AVX2 compiler flags
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    # March Native simply enables everything that is available on this processor.
    # Here we would require the subsets: -mavx, -mavx2 and -mfma
    target_compile_options(assignment_2_lib PRIVATE -march=native)
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(assignment_2_lib PRIVATE /arch:AVX /arch:AVX2)
endif()
####################################################################################
# Exercise 1 - Shared Memory Calculation of Pi
####################################################################################
add_executable(assignment_2_shared_pi shared_pi/main.cpp)
target_link_libraries(assignment_2_shared_pi
        PRIVATE
        assignment_2_lib
        benchmark::benchmark_main
)
####################################################################################
# Exercise 2 - The perfect Matrix Multiplication
####################################################################################
add_executable(assignment_2_matrixMul matrix_multiplication/main.cpp)
target_link_libraries(assignment_2_matrixMul
        PRIVATE
        assignment_2_lib
        benchmark::benchmark_main
)
####################################################################################
# Exercise 3 - Quicksort
####################################################################################
add_executable(assignment_2_quicksort quicksort/main.cpp)
target_link_libraries(assignment_2_quicksort
        PRIVATE
        assignment_2_lib
        benchmark::benchmark_main
)