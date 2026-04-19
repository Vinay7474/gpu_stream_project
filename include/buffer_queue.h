#pragma once
#include "buffer.h"
#include <queue>
#include <mutex>
#include <condition_variable>

class BufferQueue
{
public:
    void push(Buffer buf)
    {
        std::unique_lock<std::mutex> lock(mutex);
        queue.push(buf);
        cond.notify_one();
    }

    Buffer pop()
    {
        std::unique_lock<std::mutex> lock(mutex);
        cond.wait(lock, [&] { return !queue.empty(); });
        Buffer buf = queue.front();
        queue.pop();
        return buf;
    }

    // Non-blocking try_pop — used during graceful shutdown
    bool try_pop(Buffer& buf)
    {
        std::unique_lock<std::mutex> lock(mutex);
        if (queue.empty()) return false;
        buf = queue.front();
        queue.pop();
        return true;
    }

private:
    std::queue<Buffer>      queue;
    std::mutex              mutex;
    std::condition_variable cond;
};
