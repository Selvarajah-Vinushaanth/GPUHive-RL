#include "memory_pool.h"
#include <cstdlib>

namespace gpuhive {

HostBufferPool& HostBufferPool::instance() {
    static HostBufferPool pool;
    return pool;
}

HostBufferPool::~HostBufferPool() {
    clear();
}

void* HostBufferPool::acquire(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = free_blocks_.find(bytes);
    if (it != free_blocks_.end() && !it->second.empty()) {
        void* ptr = it->second.back();
        it->second.pop_back();
        return ptr;
    }
    // Allocate 64-byte aligned memory for vectorization
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 64, bytes) != 0) {
        return malloc(bytes);
    }
    return ptr;
}

void HostBufferPool::release(void* ptr, size_t bytes) {
    if (!ptr) return;
    std::lock_guard<std::mutex> lock(mutex_);
    // Limit cache per size to 4 blocks
    if (free_blocks_[bytes].size() < 4) {
        free_blocks_[bytes].push_back(ptr);
    } else {
        free(ptr);
    }
}

void HostBufferPool::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& pair : free_blocks_) {
        for (void* ptr : pair.second) {
            free(ptr);
        }
    }
    free_blocks_.clear();
}

} // namespace gpuhive
