#pragma once
#include <sycl/sycl.hpp>
#include <limits>
#include <new>

template <typename T>
class USMAllocator {
public:
    using value_type = T;

    USMAllocator() noexcept = default;

    template <typename U>
    USMAllocator(const USMAllocator<U>&) noexcept {}

    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_alloc();

        // default queue used
        sycl::queue q;
        if (auto p = sycl::malloc_shared<T>(n, q)) {
            return p;
        }
        
        throw std::bad_alloc();
    }

    void deallocate(T* p, std::size_t) noexcept {
        sycl::queue q;
        sycl::free(p, q);
    }
};


//stateless so all instances can be treated equally
template <typename T, typename U>
bool operator==(const USMAllocator<T>&, const USMAllocator<U>&) { return true; }

template <typename T, typename U>
bool operator!=(const USMAllocator<T>&, const USMAllocator<U>&) { return false; }