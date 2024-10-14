# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

include(FetchContent)

message(STATUS "Setting up Boost")

set(BOOST_VERSION 1.85.0)

find_package(Boost)

if(${Boost_FOUND})
    message(STATUS "Found existing boost libraries: ${Boost_DIR}")
    set(BOOST_DOWNLOADED False)
else()
    message(STATUS "Using Boost from GitHub Release ${BOOST_VERSION}")
    include(FetchContent)
    FetchContent_Declare(
            Boost
            URL https://github.com/boostorg/boost/releases/download/boost-${BOOST_VERSION}/boost-${BOOST_VERSION}-cmake.tar.gz
    )
    FetchContent_MakeAvailable(Boost)
    set(Boost_ROOT ${Boost_SOURCE_DIR})
endif()