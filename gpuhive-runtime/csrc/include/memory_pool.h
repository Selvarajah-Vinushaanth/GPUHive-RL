#ifndef GPUHIVE_MEMORY_POOL_H
#define GPUHIVE_MEMORY_POOL_H

#include <stddef.h>
#include <unordered_map>
#include <vector>
#include <mutex>

namespace gpuhive {

class HostBufferPool {
public:
    static HostBufferPool& instance();

    void* acquire(size_t bytes);
    void release(void* ptr, size_t bytes);
    void clear();

private:
    HostBufferPool() = default;
    ~HostBufferPool();
    std::mutex mutex_;
    std::unordered_map<size_t, std::vector<void*>> free_blocks_;
};

} // namespace gpuhive

#endif // GPUHIVE_MEMORY_POOL_H
