# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

####################################################################################
# Common Utility Library
####################################################################################
file(GLOB_RECURSE UTILITY_SRC
        "${CMAKE_CURRENT_SOURCE_DIR}/*.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")

find_path(LIKWID_INCLUDE_DIR likwid-marker.h)
find_library(LIKWID_LIBRARY likwid)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
add_definitions(-DLIKWID_PERFMON)

add_library(common_utility INTERFACE ${UTILITY_SRC})
target_link_libraries(common_utility
        INTERFACE
        spdlog::spdlog
        Eigen3::Eigen
        ${LIKWID_LIBRARY}
)
target_include_directories(common_utility
        INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/..
        ${LIKWID_INCLUDE_DIR}
)
