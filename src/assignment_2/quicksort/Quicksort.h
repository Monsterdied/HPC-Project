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
#include <iostream>
#include <climits>

namespace hpc {

    /**
     * @brief Minimum default task size for parallel processing.
     */
    constexpr size_t MIN_DEFAULT_TASK_SIZE = 1000;
    template <Comparable Element>
    int partition(std::vector<Element> &arr, int low, int pivot_index) {
    
        // choose the pivot
        Element pivot = arr[pivot_index];
        // initialize index of smaller element
        int i = low - 1;

        for (int j = low; j <= pivot_index - 1; j++) {
            if (arr[j] < pivot) {
                i++;
                std::swap(arr[i], arr[j]);
            }
        }
        
        // move pivot after smaller elements and return index
        std::swap(arr[i + 1], arr[pivot_index]);  
        return i + 1;
    }

    // the Recursive quicksort
    template <Comparable Element>
    void quickSortRecursive(std::vector<Element>& arr, int low, int pivot_index,long minTaskSize) {
        //std::cout << "low: " << low << " pivot_index: " << pivot_index << minTaskSize<< std::endl;
        if (low < pivot_index) {
            // pivot_index is the partition return index of new_pivot
            int new_pi  = partition(arr, low, pivot_index);

            #pragma omp task shared(arr) final(new_pi - low < minTaskSize)
            quickSortRecursive(arr, low, new_pi - 1,minTaskSize);

            #pragma omp task shared(arr) final(pivot_index - new_pi < minTaskSize)
            quickSortRecursive(arr, new_pi + 1, pivot_index,minTaskSize);
        }
    }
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
            long minTaskSizeValue = 0;
            if (std::nullopt == minTaskSize) {
                minTaskSizeValue = LONG_MAX -1;
            }else{
                minTaskSizeValue = minTaskSize.value();
                int nThreads = omp_get_max_threads();
                //std::cout << "nCores: " << nCores << std::endl;
                int bestClause = (vector.size())/(nThreads)*0.2;
                minTaskSizeValue = bestClause;
            }
            //std::cout << "minTaskSizeValue: " << minTaskSizeValue << std::endl;
            #pragma omp parallel
            {
                #pragma omp single nowait
                quickSortRecursive(vector, 0, vector.size() - 1, minTaskSizeValue);
                //#pragma omp taskwait
            }
    }


} // namespace hpc
