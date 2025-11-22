/**
 * @file MPIBroadcastTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 25.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include <numeric>
#include "assignment_3/broadcast/AbstractBroadcast.h"
#include "assignment_3/broadcast/LinearBroadcast.h"
#include "assignment_3/broadcast/TreeBroadcast.h"
#include "assignment_3/broadcast/MPIBroadcast.h"
#include "assignment_3/broadcast/ONBroadcast.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mpi.h"

using ::testing::DoubleNear;
using ::testing::Pointwise;

template <BroadcastType Broadcast>
class MPIBroadcastTest : public ::testing::Test {
protected:
    static constexpr double TEST_EPSILON = 1e-10;

    void RunBroadcastTest() {
        int rank, size;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        constexpr size_t sizeData{1024 * 1024 * 16};
        std::vector<double> data(sizeData, 0.0);

        if (rank == 0) {
            std::iota(data.begin(), data.end(), 0.0);
        }

        Broadcast broadcast{};
        MPI_Barrier(MPI_COMM_WORLD);
        broadcast.execute(data);

        // Testing using Google Mock matchers
        if (rank != 0) {
            std::vector<double> expectedData(sizeData);
            std::iota(expectedData.begin(), expectedData.end(), 0.0);
            ASSERT_THAT(data, Pointwise(DoubleNear(TEST_EPSILON), expectedData));
        }
    }
};

// List of Broadcast types to test
typedef ::testing::Types<LinearBroadcast, TreeBroadcast, MPIBroadcast, ONBroadcast> BroadcastTypes;

// Registering the type-parameterized test case "BroadcastTest"
TYPED_TEST_SUITE(MPIBroadcastTest, BroadcastTypes);

TYPED_TEST(MPIBroadcastTest, BroadcastExecution) { this->RunBroadcastTest(); }
