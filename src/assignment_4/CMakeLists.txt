# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

####################################################################################
# Overall Assignment 4 - Library
####################################################################################
set(ASSIGNMENT_4_SRC
    power_iteration/PowerIteration.cpp
    power_iteration/PowerIteration.h
    power_iteration/SYCLPowerIteration.cpp
    power_iteration/SYCLPowerIteration.h
    matrix_multiplication/SYCLGEMMMatrixMultiplication.cpp
    matrix_multiplication/SYCLGEMMMatrixMultiplication.h
    matrix_multiplication/SYCLGEPPMatrixMultiplication.cpp
    matrix_multiplication/SYCLGEPPMatrixMultiplication.h
    matrix_multiplication/SYCLGEBPMatrixMultiplication.cpp
    matrix_multiplication/SYCLGEBPMatrixMultiplication.h
    heat_equation/Scenario.cpp
    heat_equation/Scenario.h
    heat_equation/Solver.cpp
    heat_equation/Solver.h
    heat_equation/Definitions.h
    heat_equation/Utility.cpp
    heat_equation/Utility.h
    heat_equation/Strategies.cpp
    heat_equation/Strategies.h
)
add_library(assignment_4_lib STATIC ${ASSIGNMENT_4_SRC})
add_sycl_to_target(TARGET assignment_4_lib)
target_include_directories(assignment_4_lib
        PUBLIC
        ..
)
target_link_libraries(assignment_4_lib
        PUBLIC
        common_utility
        benchmark::benchmark
        OpenMP::OpenMP_CXX
)
####################################################################################
# Exercise 2 - Power Iteration with SYCL
####################################################################################
add_executable(assignment_4_powerIteration power_iteration/main.cpp)
add_sycl_to_target(TARGET assignment_4_powerIteration)
target_link_libraries(assignment_4_powerIteration
        PRIVATE
        assignment_4_lib
        benchmark::benchmark_main
)
####################################################################################
# Exercise 3 - Matrix Multiplication with SYCL
####################################################################################
add_executable(assignment_4_matrixMul matrix_multiplication/main.cpp)
add_sycl_to_target(TARGET assignment_4_matrixMul)
target_link_libraries(assignment_4_matrixMul
        PRIVATE
        assignment_4_lib
        benchmark::benchmark_main
)
####################################################################################
# Exercise 4 - Heat Equation
####################################################################################
add_executable(assignment_4_heat heat_equation/main.cpp)
add_sycl_to_target(TARGET assignment_4_heat)
target_link_libraries(assignment_4_heat
        PRIVATE
        assignment_4_lib
        argparse::argparse
)