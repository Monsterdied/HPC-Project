#include "MPIBroadcast.h"

void MPIBroadcast::execute(std::vector<double> &data) {
  MPI_Bcast(data.data(), data.size(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Barrier(MPI_COMM_WORLD);
}
