/**
 * @file LinearBroadcast.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 23.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include "AbstractBroadcast.h"

/**
 * @class LinearBroadcast
 * @brief A concrete class implementing linear broadcast using MPI.
 *
 * This class implements a simple linear broadcast where the root process
 * (process with rank 0) sends data to all other processes in a sequential manner.
 */
class LinearBroadcast final : public AbstractBroadcast {
public:
    /**
     * @brief Inherits the constructor from AbstractBroadcast.
     */
    using AbstractBroadcast::AbstractBroadcast;

    /**
     * @brief Executes the linear broadcast of the given data.
     *
     * The root process (rank 0) sends the data to all other processes sequentially.
     * Other processes receive the data from the root.
     *
     * @param data A vector containing the data to be broadcast.
     */
    void execute(std::vector<double> &data) override;
};