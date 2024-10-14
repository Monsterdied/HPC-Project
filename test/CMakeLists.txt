# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

# Recursively collects all the test files from Assignment 1 to 3 in the test Directory
foreach(i RANGE 1 3)
    if(${HPCLab_BUILD_ASSIGNMENT_${i}})
        file(GLOB_RECURSE ASSIGNMENT_TEST_SRC
                "${CMAKE_CURRENT_SOURCE_DIR}/assignment_${i}/*.cpp"
                "${CMAKE_CURRENT_SOURCE_DIR}/assignment_${i}/*.h"
        )
        list(APPEND TEST_SRC ${ASSIGNMENT_TEST_SRC})
    endif()
endforeach()
file(GLOB_RECURSE COMMON_TEST_SRC
        "${CMAKE_CURRENT_SOURCE_DIR}/common/*.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/common/*.h"
)
list(APPEND TEST_SRC ${COMMON_TEST_SRC})

find_mpi_files(TEST_SRC MPI_TEST_SRC NORMAL_TEST_SRC)

set(COMMON_TEST_LIBRARIES
        GTest::gtest
        GTest::gmock
        common_utility
        $<$<BOOL:${HPCLab_BUILD_ASSIGNMENT_1}>:assignment_1_lib>
        $<$<BOOL:${HPCLab_BUILD_ASSIGNMENT_2}>:assignment_2_lib>
        $<$<BOOL:${HPCLab_BUILD_ASSIGNMENT_3}>:assignment_3_lib>
)

# Creates the Normal Test Target
add_executable(test_hpc ${NORMAL_TEST_SRC})
target_link_libraries(test_hpc PRIVATE ${COMMON_TEST_LIBRARIES} GTest::gtest_main)
message(STATUS "HPCLab: Creating Test Executable")
# Creates the SYCL Test Target (i.e. Assignment 4 Stuff)
if(${HPCLab_BUILD_ASSIGNMENT_4})
    file(GLOB_RECURSE ASSIGNMENT_4_TEST_SRC
            "${CMAKE_CURRENT_SOURCE_DIR}/assignment_4/*.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/assignment_4/*.h"
    )
    add_executable(test_sycl_hpc ${ASSIGNMENT_4_TEST_SRC})
    target_link_libraries(test_sycl_hpc PRIVATE
            GTest::gtest_main
            GTest::gtest
            GTest::gmock
            common_utility
            assignment_4_lib
    )
    add_sycl_to_target(TARGET test_sycl_hpc)
    message(STATUS "HPCLab: Creating SYCL Test Executable")
else ()
    message(STATUS "HPCLab: Creating no SYCL Test Executable since Assignment 4 is disabled")
endif ()

# Creates the MPI Test Target if not empty
if(NOT "${MPI_TEST_SRC}" STREQUAL "")
    add_executable(test_mpi_hpc MPITestMain.cpp ${MPI_TEST_SRC})
    target_link_libraries(test_mpi_hpc ${COMMON_TEST_LIBRARIES})
    message(STATUS "HPCLab: Creating MPI Test Executable")
else()
    message(STATUS "HPCLab: Creating no MPI Test Executable since no MPI assignments are built")
endif()

# Copies the test resources into a directory next to the test executable
file(COPY "${PROJECT_SOURCE_DIR}/resources" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")

# Adds the Tests to CTest by querying the test target executable
# MPI Tests are not included here
include(GoogleTest)
# When we have tests running on the GPU: POST_BUILD as DISCOVERY_MODE might not be placeable due to
# code not yet being generated (ACPP's JIT compilation!)
gtest_discover_tests(test_hpc DISCOVERY_MODE PRE_TEST)