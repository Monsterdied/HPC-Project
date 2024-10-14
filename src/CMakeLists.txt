# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

add_subdirectory(common)

foreach(i RANGE 1 4)
    if(${HPCLab_BUILD_ASSIGNMENT_${i}})
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/assignment_${i})
            message(STATUS "HPCLab: Enabling Assignment ${i}")
            add_subdirectory(assignment_${i})
        else()
            message(FATAL_ERROR "HPCLab: Directory assignment_${i} does not exist!")
        endif()
    endif()
endforeach()
