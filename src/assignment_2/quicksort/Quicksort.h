/**
 * @file Quicksort.cpp
 * @author Jonas Schuhmacher (jonas.schuhmacher@tum.de)
 * @date 17.9.2024
 *
 * @remark This file is part of the HPC Lab at the Chair of Scientific Computing, Technical University of Munich.
 */

#pragma once

#include <optional>
#include <utility>
#include <vector>
#include "common/TypeDefinitions.h"
#include "omp.h"

namespace hpc {

    /**
     * @brief Minimum default task size for parallel processing.
     */
    constexpr size_t MIN_DEFAULT_TASK_SIZE = 1000;

    /**
     * @brief Performs an in-place quicksort on a vector of elements.
     *
     * The elements in the vector must satisfy the Comparable concept, ensuring they
     * can be compared using the <=> operator. The quicksort algorithm is used, which has an average
     * time complexity of O(n log n). The sorting is parallelized using OpenMP for improved performance
     * on multi-core processors.
     *
     * @tparam Element The type of elements in the vector. Must satisfy the Comparable concept.
     * @param vector The vector of elements to be sorted.
     * @param minTaskSize The minimal task size to spawn new OpenMP tasks,
     *      if std::nullopt no parallelization is used at all (defaults to 1000)
     */
    template <Comparable Element>
    void quicksort(std::vector<Element> &vector,
                   const std::optional<long> &minTaskSize = std::make_optional(MIN_DEFAULT_TASK_SIZE)) {
        // TODO: Implement Quicksort using OpenMP task parallelization. You may use helper methods (also recommended)
        throw std::runtime_error("TODO: Your task :)");
    }

} // namespace hpc
