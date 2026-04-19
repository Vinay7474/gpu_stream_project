#include <iostream>
#include <thread>
#include <arpa/inet.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include "../include/buffer.h"
#include "../include/buffer_pool.h"
#include "../include/buffer_queue.h"

#define PORT 8080
#define CHUNK_SIZE (1024 * 1024)


// ------------------------------------------------------------
// CUDA Kernel (process entire buffer)
// ------------------------------------------------------------

__global__ void process(char* data, int size)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;

    for (int i = idx; i < size; i += stride)
    {
        data[i] = data[i] + 1;
    }
}


// ------------------------------------------------------------
// Producer Thread (network receiver)
// ------------------------------------------------------------

void producer(int sock, BufferPool& pool, BufferQueue& queue)
{
    while (true)
    {
        Buffer buf = pool.acquire();

        int total_bytes = 0;

        while (total_bytes < CHUNK_SIZE)
        {
            int bytes = recv(sock,
                             buf.data + total_bytes,
                             CHUNK_SIZE - total_bytes,
                             0);

            if (bytes <= 0)
            {
                std::cout << "Connection closed\n";
                exit(0);
            }

            total_bytes += bytes;
        }

        std::cout << "Producer received " << total_bytes << " bytes\n";

        queue.push(buf);
    }
}


// ------------------------------------------------------------
// Consumer Thread (GPU processing)
// ------------------------------------------------------------

void consumer(BufferPool& pool, BufferQueue& queue)
{
    char* gpu_mem;

    if (cudaMalloc(&gpu_mem, CHUNK_SIZE) != cudaSuccess)
    {
        std::cerr << "GPU allocation failed\n";
        exit(1);
    }

    while (true)
    {
        Buffer buf = queue.pop();

        cudaMemcpy(gpu_mem,
                   buf.data,
                   CHUNK_SIZE,
                   cudaMemcpyHostToDevice);

        process<<<256,256>>>(gpu_mem, CHUNK_SIZE);

        cudaDeviceSynchronize();

        std::cout << "Consumer processed buffer on GPU\n";

        pool.release(buf);
    }

    cudaFree(gpu_mem);
}


// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main()
{
    int sock;

    sockaddr_in server;

    sock = socket(AF_INET, SOCK_STREAM, 0);

    if (sock < 0)
    {
        std::cerr << "Socket creation failed\n";
        return -1;
    }

    server.sin_family = AF_INET;
    server.sin_port = htons(PORT);
    inet_pton(AF_INET, "127.0.0.1", &server.sin_addr);

    if (connect(sock, (sockaddr*)&server, sizeof(server)) < 0)
    {
        std::cerr << "Connection failed\n";
        return -1;
    }

    std::cout << "Connected to server\n";

    BufferPool pool(4, CHUNK_SIZE);

    BufferQueue queue;

    std::thread producer_thread(producer,
                                sock,
                                std::ref(pool),
                                std::ref(queue));

    std::thread consumer_thread(consumer,
                                std::ref(pool),
                                std::ref(queue));

    producer_thread.join();
    consumer_thread.join();

    close(sock);

    return 0;
}
