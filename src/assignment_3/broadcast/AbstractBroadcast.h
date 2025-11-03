#pragma once

#include <concepts>
#include <vector>
#include "mpi.h"

/**
 * @class AbstractBroadcast
 * @brief An abstract class defining the interface for various broadcast implementations.
 *
 * This class provides the basic structure for different strategies to broadcast data
 * using MPI to multiple processes.
 *
 * @note This class should not be instantiated directly. Instead, use a derived class.
 */
class AbstractBroadcast {

protected:
    /** The rank of the current MPI process. */
    int _rank{-1};
    /** The total number of MPI processes. */
    int _mpiSize{-1};

public:
    /**
     * @brief Constructor, initializes the rank and the number of processes.
     */
    AbstractBroadcast();

    /**
     * @brief Virtual destructor.
     */
    virtual ~AbstractBroadcast() = default;

    /**
     * @brief Executes the broadcast of the given data.
     *
     * This method must be overridden in the derived class.
     *
     * @param data A vector containing the data to be sent/ received via Broadcast
     */
    virtual void execute(std::vector<double> &data) = 0;

protected:
    /**
     * @brief Sends data to a specific rank.
     *
     * This method uses MPI_Send to send data to the specified rank.
     *
     * @param to_rank The target rank to which the data should be sent.
     * @param array A vector that contains the data to be sent.
     */
    static void sendData(int to_rank, const std::vector<double> &array);

    /**
     * @brief Receives data from a specific rank.
     *
     * This method uses MPI_Recv to receive data from the specified rank.
     *
     * @param from_rank The rank from which the data should be received.
     * @param amount The number of elements to be received.
     * @return A vector containing the received data.
     */
    static std::vector<double> recvData(int from_rank, size_t amount);
};

/**
 * @brief A concept to ensure that a type inherits from AbstractBroadcast.
 *
 * This concept is used to ensure that only classes inheriting from AbstractBroadcast
 * can be used as BroadcastType.
 */
template <typename T>
concept BroadcastType = requires(T t) { std::derived_from<T, AbstractBroadcast>; };