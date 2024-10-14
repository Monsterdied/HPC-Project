# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

include(FetchContent)

message(STATUS "Setting up Eigen3 Library")
set(EIGEN_VERSION 3.4.0)

find_package(Eigen3 ${EIGEN_VERSION} QUIET)

if(${Eigen3_FOUND})
    message(STATUS "Found existing Eigen3 Library: ${Eigen3_DIR}")
else()
    message(STATUS "Using Eigen3 Library from GitHub Release ${EIGEN_VERSION}")
    FetchContent_Declare(eigen
            GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
            GIT_TAG ${EIGEN_VERSION}
    )
    FetchContent_MakeAvailable(eigen)
endif()