# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

include(FetchContent)

message(STATUS "Setting up Argparse Library")
set(ARGPARSE_VERSION 3.1)

find_package(argparse "${ARGPARSE_VERSION}.0" QUIET)

if(${argparse_FOUND})
    message(STATUS "Found existing Argparse Library: ${argparse_DIR}")
else()
    message(STATUS "Using Argparse Library from GitHub Release ${ARGPARSE_VERSION}")

    FetchContent_Declare(argparse
            GIT_REPOSITORY https://github.com/p-ranav/argparse.git
            GIT_TAG v${ARGPARSE_VERSION}
    )
    set(ARGPARSE_BUILD_TESTS OFF CACHE BOOL "Disable argparse testing" FORCE)
    FetchContent_MakeAvailable(argparse)
endif()