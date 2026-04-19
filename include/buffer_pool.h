#pragma once

#include "buffer.h"

#include <cuda_runtime.h>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <iostream>

class BufferPool
{
public:

    BufferPool(int count, size_t size)
    {
        buffer_size = size;

        for (int i = 0; i < count; i++)
        {
            Buffer buf;

            if (cudaHostAlloc((void**)&buf.data, size, cudaHostAllocDefault) != cudaSuccess)
            {
                std::cerr << "Pinned memory allocation failed\n";
                exit(1);
            }

            buf.size = size;

            free_buffers.push(buf);
        }
    }

    ~BufferPool()
    {
        std::unique_lock<std::mutex> lock(mutex);

        while (!free_buffers.empty())
        {
            Buffer buf = free_buffers.front();
            cudaFreeHost(buf.data);
            free_buffers.pop();
        }
    }

    Buffer acquire()
    {
        std::unique_lock<std::mutex> lock(mutex);

        cond.wait(lock, [&] { return !free_buffers.empty(); });

        Buffer buf = free_buffers.front();
        free_buffers.pop();

        return buf;
    }

    void release(Buffer buf)
    {
        std::unique_lock<std::mutex> lock(mutex);

        free_buffers.push(buf);

        cond.notify_one();
    }

private:

    std::queue<Buffer> free_buffers;

    std::mutex mutex;

    std::condition_variable cond;

    size_t buffer_size;
};
