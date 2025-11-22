# @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
# @date 13.9.2024
# @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.

####################################################################################
# Overall Assignment 3 - Library
####################################################################################
set(ASSIGNMENT_3_SRC
        broadcast/AbstractBroadcast.cpp
        broadcast/AbstractBroadcast.h
        broadcast/LinearBroadcast.cpp
        broadcast/LinearBroadcast.h
        broadcast/TreeBroadcast.cpp
        broadcast/TreeBroadcast.h
        broadcast/MPIBroadcast.cpp
        broadcast/MPIBroadcast.h
        broadcast/ONBroadcast.cpp
        broadcast/ONBroadcast.h
        conjugate_gradient/ConjugateGradient.cpp
        conjugate_gradient/ConjugateGradient.h
        conjugate_gradient/MPIConjugateGradient.cpp
        conjugate_gradient/MPIConjugateGradient.h
)
add_library(assignment_3_lib STATIC ${ASSIGNMENT_3_SRC})
target_include_directories(assignment_3_lib
        PUBLIC
        ..
)
target_link_libraries(assignment_3_lib
        PUBLIC
        common_utility
        benchmark::benchmark
        OpenMP::OpenMP_CXX
        MPI::MPI_CXX
)
####################################################################################
# Exercise 2 - Process Pinning within a Compute Node
####################################################################################
add_executable(assignment_3_pinning pinning/main.cpp)
target_link_libraries(assignment_3_pinning
        PRIVATE
        assignment_3_lib
)
####################################################################################
# Exercise 3 - Broadcast
####################################################################################
add_executable(assignment_3_broadcast broadcast/main.cpp)
target_link_libraries(assignment_3_broadcast
        PRIVATE
        assignment_3_lib
)
####################################################################################
# Exercise 4 - Parallel Conjugate Gradient Method
####################################################################################
add_executable(assignment_3_conjugateGradient conjugate_gradient/main.cpp)
target_link_libraries(assignment_3_conjugateGradient
        PRIVATE
        assignment_3_lib
        argparse::argparse
)
####################################################################################
# Exercise 5 - Scorep/ Scalasca
####################################################################################
# TODO Do magic with assignment_3_conjugateGradient to enable profiling with scalasca/ scorep
