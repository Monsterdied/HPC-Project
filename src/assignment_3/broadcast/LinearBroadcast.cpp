/**
 * @file LinearBroadcast.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 23.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "LinearBroadcast.h"

void LinearBroadcast::execute(std::vector<double> &data) {
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  if (rank == 0){
    MPI_Request requests[size-1];
    for(int i = 1; i < size; i++){
      MPI_Isend(data.data(), data.size(), MPI_DOUBLE, i, 0, MPI_COMM_WORLD, &requests[i-1]);
    }
  } else {
    MPI_Status status;
    MPI_Recv(data.data(), data.size(), MPI_DOUBLE, 0, 0, MPI_COMM_WORLD, &status);
  }
  MPI_Barrier(MPI_COMM_WORLD);
}
