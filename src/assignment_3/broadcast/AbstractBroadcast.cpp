#include "AbstractBroadcast.h"
#include "stdexcept"

AbstractBroadcast::AbstractBroadcast() {
    MPI_Comm_rank(MPI_COMM_WORLD, &_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &_mpiSize);
}

void AbstractBroadcast::sendData(const int to_rank, const std::vector<double> &array) {
    // TODO: Your task to implement a simple send method using MPI_Send
}

std::vector<double> AbstractBroadcast::recvData(const int from_rank, const size_t amount) {
    std::vector<double> array(amount, 0.0);
    // TODO: Your task to implement a simple receive method using MPI_Recv
    return array;
}
