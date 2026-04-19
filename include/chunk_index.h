#pragma once
#include <atomic>
#include <cstdint>
#include <iostream>

// ------------------------------------------------------------
// ChunkIndex
//
// A thread-safe, lock-free counter that hands out unique
// chunk numbers to competing client handler threads.
//
// Every call to next() returns a different chunk number.
// When the dataset is exhausted, next() returns -1.
//
// Why atomic and not mutex?
//   - fetch_add is a single CPU instruction (lock xadd)
//   - no thread ever blocks — just increments and moves on
//   - perfect for this use case: many threads, tiny critical section
//
// Usage:
//   ChunkIndex idx(1000);       // 1000 total chunks in dataset
//   int64_t chunk = idx.next(); // returns 0, 1, 2 ... 999, then -1
// ------------------------------------------------------------
class ChunkIndex
{
public:
    explicit ChunkIndex(int64_t total_chunks)
        : total_chunks_(total_chunks)
        , counter_(0)
    {
        std::cout << "[ChunkIndex] Dataset has "
                  << total_chunks << " chunks total\n";
    }

    // Returns next chunk number, or -1 if dataset exhausted
    int64_t next()
    {
        int64_t chunk = counter_.fetch_add(1, std::memory_order_relaxed);
        if (chunk >= total_chunks_)
            return -1;
        return chunk;
    }

    // How many chunks have been assigned so far
    int64_t assigned() const
    {
        int64_t val = counter_.load(std::memory_order_relaxed);
        return val < total_chunks_ ? val : total_chunks_;
    }

    // How many chunks remain
    int64_t remaining() const
    {
        return total_chunks_ - assigned();
    }

    int64_t total() const { return total_chunks_; }

private:
    int64_t              total_chunks_;
    std::atomic<int64_t> counter_;
};