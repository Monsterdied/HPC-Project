/**
 * @file TreeBroadcast.h
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 23.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once
#include <algorithm>
#include <cmath>
#include "AbstractBroadcast.h"

/**
 * @class TreeBroadcast
 * @brief A concrete class implementing tree-based broadcast using MPI.
 *
 * This class implements a hierarchical broadcast where the data is transferred
 * in a tree-structured manner. This type of broadcast can improve scalability
 * over linear broadcast for large numbers of processes.
 */
class TreeBroadcast final : public AbstractBroadcast {

public:
    using AbstractBroadcast::AbstractBroadcast;

    /**
     * @brief Executes the tree-based broadcast of the given data.
     *
     * Root process sends data recursively following a tree structure.
     * Non-root processes either send or receive based on their position
     * in the tree.
     *
     * @param data A vector containing the data to be broadcast.
     */
    void execute(std::vector<double> &data) override;
};