/**
 * @file AlignedAllocatorTest.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 23.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#include "common/AlignedAllocator.h"
#include <numeric>
#include <type_traits>
#include <vector>
#include "gmock/gmock.h"
#include "gtest/gtest.h"

TEST(AlignedAllocatorTest, AllocationDeallocation) {
    constexpr size_t ALIGNMENT = 64;
    constexpr size_t FINAL_SIZE = 10;
    std::vector<int, AlignedAllocator<int, ALIGNMENT>> vec;

    // Check initial size and capacity
    ASSERT_EQ(vec.size(), 0);
    ASSERT_EQ(vec.capacity(), 0);

    // Resize the vector
    vec.resize(FINAL_SIZE);

    // Check size and capacity after resize
    ASSERT_EQ(vec.size(), FINAL_SIZE);
    ASSERT_GE(vec.capacity(), FINAL_SIZE);

    // check alignment
    ASSERT_EQ(reinterpret_cast<uintptr_t>(vec.data()) % ALIGNMENT, 0) << "Data is not aligned as specified";

    // Fill the vector
    std::iota(vec.begin(), vec.end(), 0);

    // Verify contents
    for (int i = 0; i < FINAL_SIZE; ++i) {
        ASSERT_EQ(vec[i], i);
    }
}

TEST(AlignedAllocatorTest, Rebind) {
    constexpr size_t ALIGNMENT = 64;
    // Create an allocator and rebind it
    AlignedAllocator<int, ALIGNMENT> alloc;
    typename AlignedAllocator<int, ALIGNMENT>::template rebind<double>::other rebAlloc;

    // Ensure the types are aligned correctly
    ASSERT_TRUE((std::is_same<decltype(rebAlloc), AlignedAllocator<double, ALIGNMENT>>::value));
}
