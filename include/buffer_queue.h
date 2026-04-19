#pragma once

#include "buffer.h"

#include <queue>
#include <mutex>
#include <condition_variable>

class BufferQueue
{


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

private:

    std::queue<Buffer> queue;

    std::mutex mutex;

    std::condition_variable cond;
};
