# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

cmake_minimum_required(VERSION 3.20)
project(HPCLab_Group2 VERSION 1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
# Avoid standard decay
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Don't use any compiler specific shenanigans
set(CMAKE_CXX_EXTENSIONS OFF)
# Generate position independent code
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

#######################################################
# Build Type of the Application
#######################################################
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build (Debug, Release, MinSizeRel, or RelWithDebInfo)" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()
message(STATUS "CMAKE_BUILD_TYPE set to ${CMAKE_BUILD_TYPE}")


#######################################################
# Logging Level of Spdlog
#######################################################
set(HPCLab_LOGGING_LEVEL_LIST "TRACE" "DEBUG" "INFO" "WARN" "ERROR" "CRITICAL" "OFF")

# Define a cache variable for logging level as a string
set(HPCLab_LOGGING_LEVEL "INFO" CACHE STRING "Set the Logging level, default (INFO), available options: TRACE, DEBUG, INFO, WARN, ERROR, CRITICAL, OFF")
set_property(CACHE HPCLab_LOGGING_LEVEL PROPERTY STRINGS ${HPCLab_LOGGING_LEVEL_LIST})
# Convert the logging level string to its corresponding number
list(FIND HPCLab_LOGGING_LEVEL_LIST ${HPCLab_LOGGING_LEVEL} HPCLab_LOGGING_LEVEL_INDEX)
if(${HPCLab_LOGGING_LEVEL_INDEX} EQUAL -1)
    message(FATAL_ERROR "HPCLab: Invalid logging level: ${HPCLab_LOGGING_LEVEL}")
endif()
add_compile_definitions(SPDLOG_ACTIVE_LEVEL=${HPCLab_LOGGING_LEVEL_INDEX})
message(STATUS "HPCLab: Logging level set to ${HPCLab_LOGGING_LEVEL} (=${HPCLab_LOGGING_LEVEL_INDEX})")

# add_compile_options(-fsanitize=address)
# add_link_options(-fsanitize=address)

#######################################################
# Project Specific Options
#######################################################
option(HPCLab_BUILD_ASSIGNMENT_1 "Build Assignment 1 and Dependencies" OFF)
option(HPCLab_BUILD_ASSIGNMENT_2 "Build Assignment 2 and Dependencies" OFF)
option(HPCLab_BUILD_ASSIGNMENT_3 "Build Assignment 3 and Dependencies" OFF)
option(HPCLab_BUILD_ASSIGNMENT_4 "Build Assignment 4 and Dependencies" OFF)
option(HPCLab_BUILD_TESTS "Build Tests for enabled Assignments" OFF)

option(HPCLab_ASSIGNMENT_1_GRAPHICS "Enable rendering of images. Requires Qt5Base Library. Install it using `apt install qtbase5-dev`." OFF)


#######################################################
# Inclusion of General Dependencies
#######################################################
# Appends the the module path to contain additional CMake modules for this project
# and include everything necessary
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)


# CMake file to setup Google Benchmark Library
include(gbench)
include(argparse)
include(spdlog)
include(eigen)
include(functions)
include(clang_format)

#######################################################
# Inclusion of Assignment Specific Dependencies
#######################################################
if(${HPCLab_ASSIGNMENT_1_GRAPHICS})
    find_package(Qt5Widgets QUIET)
    if(NOT ${Qt5Widgets_FOUND})
        set(ASSIGNMENT_1_GRAPHICS OFF CACHE BOOL "Forced OFF" FORCE)
        message(WARNING "HPCLab: Qt5Widgets was not found, but ASSIGNMENT_1_GRAPHICS was set to ON. Forcing ASSIGNMENT_1_GRAPHICS to be OFF")
    endif()
    message(STATUS "HPCLab: Assignment 1 - Graphical Output ENABLED")
else()
    message(STATUS "HPCLab: Assignment 1 - Graphical Output DISABLED")
endif()

if(${HPCLab_BUILD_ASSIGNMENT_2} OR ${HPCLab_BUILD_ASSIGNMENT_3} OR ${HPCLab_BUILD_ASSIGNMENT_4})
    find_package(OpenMP REQUIRED)
endif()

if(${HPCLab_BUILD_ASSIGNMENT_3})
    find_package(MPI REQUIRED)
endif()

if(${HPCLab_BUILD_ASSIGNMENT_4})
    include(adaptive_cpp)
endif()

#######################################################
# Build Assignments, Common Library, and Tests
#######################################################
add_subdirectory(src)

if(${HPCLab_BUILD_TESTS})
    message(STATUS "HPCLab: Building the HPCLab Test Cases")
    # CMake file to setup Google Testing Library
    include(gtest)
    enable_testing()
    add_subdirectory(test)
endif()

