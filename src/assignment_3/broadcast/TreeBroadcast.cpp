/**
 * @file TreeBroadcast.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 23.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "TreeBroadcast.h"
#include <iostream>

void TreeBroadcast::execute(std::vector<double> &data) {
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  int s = size;
  int r = 0;
  while (s >>= 1){
    r++;
  }
  int lowest_non_zero_bit = r+1;
  if (rank != 0){
    for (int i = 0; i < 31; i++){
      if ((rank & (1 << i)) != 0){
        lowest_non_zero_bit = i;
        break;
      }
    }
    int receive_from = rank ^ (1 << lowest_non_zero_bit);
    // std::cout << "Rank: " << rank << " with lowest nz bit: " << lowest_non_zero_bit << " trying to receive from " << receive_from << std::endl;
    MPI_Recv(data.data(), data.size(), MPI_DOUBLE, receive_from, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  }

  int targetting_bit = (1 << lowest_non_zero_bit);
  MPI_Request request;
  while(targetting_bit > 1){
    targetting_bit = targetting_bit >> 1;
    int next_target = rank + targetting_bit;
    // std::cout << "Rank: " << rank << " trying to send to " << next_target << std::endl;
    if (next_target < size)
      MPI_Isend(data.data(), data.size(), MPI_DOUBLE, next_target, 0, MPI_COMM_WORLD, &request);
  }
  // std::cout << "Rank: " << rank << " is done" << std::endl;
  MPI_Barrier(MPI_COMM_WORLD);
}
