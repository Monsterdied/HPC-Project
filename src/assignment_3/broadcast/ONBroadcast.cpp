#include "ONBroadcast.h"
#include <iostream>

void ONBroadcast::execute(std::vector<double> &data) {
  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  //Cheat a little by making the number of elements evenly divisible between nodes
  const int ORIGINAL_SIZE = data.size();
  data.resize(ORIGINAL_SIZE + (size - (ORIGINAL_SIZE % size)));

  int chunk_size = data.size() / size;

  //SCATTER PHASE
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
    int data_size = chunk_size * (1 << lowest_non_zero_bit);
    int data_start = rank * chunk_size;
    MPI_Recv(&data.at(data_start), data_size, MPI_DOUBLE, receive_from, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  }

  int targetting_bit = (1 << lowest_non_zero_bit);
  MPI_Request request;
  while(targetting_bit > 1){
    targetting_bit = targetting_bit >> 1;
    int next_target = rank + targetting_bit;
    int data_size = chunk_size * targetting_bit;
    int data_start = chunk_size * next_target;
    if (next_target < size)
      MPI_Isend(&data.at(data_start), data_size, MPI_DOUBLE, next_target, 0, MPI_COMM_WORLD, &request);
  }

  //GATHER PHASE
  int left  = (rank - 1 + size) % size;
  int right = (rank + 1) % size;

  for (int step = 0; step < size - 1; ++step) {

      // Which chunk do we send this round?
      int send_index = (rank - step + size) % size;

      // Which chunk will we receive this round?
      int recv_index = (rank - step - 1 + size) % size;

      MPI_Request rq;
      MPI_Isend(&data.at(send_index * chunk_size), chunk_size, MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &rq);
      MPI_Recv(&data.at(recv_index * chunk_size), chunk_size, MPI_DOUBLE, left, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  }

  data.resize(ORIGINAL_SIZE);
  MPI_Barrier(MPI_COMM_WORLD);
}
