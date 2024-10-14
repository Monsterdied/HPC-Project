# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 24.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.


# Function: find_mpi_files
#
# Splits an input list of file paths into two lists based on the presence of "MPI" in their filenames.
#
# Parameters:
#     - input_list (string): Name of the input list of file paths.
#     - mpi_files (string): Name of the output list that will store file paths containing "MPI" in the filename.
#     - non_mpi_files (string): Name of the output list that will store file paths that do not contain "MPI" in the filename.
#
# Description:
#     This function iterates over all file paths provided in the `input_list`.
#     It checks each file path to see if it contains the substring "MPI".
#     If the "MPI" substring is found within the file path, then the file path
#     is added to the list named `mpi_files`. Otherwise, the file path is added
#     to the list named `non_mpi_files`. The resulting lists are set in the parent scope.
#
# Example usage:
#     set(TEST_SRC
#         "assignment_1/testMPI.cpp"
#         "assignment_1/test.cpp"
#         "assignment_2/exampleMPI.h"
#         "assignment_2/example.h"
#     )
#
#     find_mpi_files(TEST_SRC MPI_FILES NON_MPI_FILES)
#
#     message(STATUS "Files containing MPI: ${MPI_FILES}")
#     message(STATUS "Non-MPI files: ${NON_MPI_FILES}")
#
# Notes:
#     - Ensure the lists passed as `input_list`, `mpi_files`, and `non_mpi_files` are defined
#       in the parent scope where you expect the result to be utilized.
function(find_mpi_files input_list mpi_files non_mpi_files)
    # Initialize output lists
    set(${mpi_files} "")
    set(${non_mpi_files} "")

    foreach(file ${${input_list}})
        if("${file}" MATCHES "MPI")
            list(APPEND ${mpi_files} ${file})
        else()
            list(APPEND ${non_mpi_files} ${file})
        endif()
    endforeach()

    # Return values
    set(${mpi_files} ${${mpi_files}} PARENT_SCOPE)
    set(${non_mpi_files} ${${non_mpi_files}} PARENT_SCOPE)
endfunction()