#include <iostream>
#include <thread>
#include <atomic>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <arpa/inet.h>
#include <unistd.h>
#include <cuda_runtime.h>

#include "../include/buffer.h"
#include "../include/buffer_pool.h"
#include "../include/buffer_queue.h"
#include "../include/benchmark.h"
#include "../include/cuda_stream_consumer.h"

#define PORT       8080
#define CHUNK_SIZE (1024 * 1024)
#define POOL_SIZE  4

// ------------------------------------------------------------
// ClientHandshake — must match definition in data_server.cpp
// ------------------------------------------------------------
struct ClientHandshake
{
    uint32_t client_id;
    uint32_t gpu_id;
};

// ------------------------------------------------------------
// Identity — set via environment variables before running:
//   CLIENT_ID=0 GPU_ID=0 ./build/client_pipeline
//   CLIENT_ID=1 GPU_ID=1 ./build/client_pipeline
// Defaults to 0 if not set.
// ------------------------------------------------------------
static uint32_t get_env_uint(const char* name, uint32_t default_val)
{
    const char* val = std::getenv(name);
    if (val == nullptr) return default_val;
    return (uint32_t)std::atoi(val);
}

// ------------------------------------------------------------
// Global shutdown flag
// ------------------------------------------------------------
static std::atomic<bool> g_running(true);
static int               g_sock = -1;

void signal_handler(int)
{
    std::cout << "\n[Main] Caught signal, shutting down...\n";
    g_running.store(false);
    if (g_sock >= 0) ::close(g_sock);
}

// ------------------------------------------------------------
// CUDA Kernel — forward declared in cuda_stream_consumer.h
// Placeholder: increment every byte by 1
// Replace with real preprocessing (normalize, cast, etc.)
// ------------------------------------------------------------
__global__ void process(char* data, int size)
{
    int idx    = threadIdx.x + blockIdx.x * blockDim.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = idx; i < size; i += stride)
        data[i] = data[i] + 1;
}

// ============================================================
// OPTIMIZED PRODUCER
// recv() directly into pinned memory — no pageable copy.
// NIC → kernel socket buffer → pinned memory → GPU (2 copies)
// ============================================================
void producer_optimized(int sock, BufferPool& pool, BufferQueue& queue)
{
    std::cout << "[Producer][OPTIMIZED] Starting — recv() into pinned memory\n";

    while (g_running.load())
    {
        Buffer buf = pool.acquire();

        if (!g_running.load())
        {
            pool.release(buf);
            break;
        }

        int  total_bytes   = 0;
        bool connection_ok = true;

        // recv() writes directly into cudaHostAlloc pinned memory.
        // No intermediate malloc — one copy eliminated vs baseline.
        while (total_bytes < CHUNK_SIZE)
        {
            int bytes = recv(sock,
                             buf.data + total_bytes,
                             CHUNK_SIZE - total_bytes,
                             0);
            if (bytes <= 0)
            {
                std::cout << "[Producer][OPTIMIZED] Server closed connection\n";
                g_running.store(false);
                connection_ok = false;
                break;
            }
            total_bytes += bytes;
        }

        if (!connection_ok)
        {
            pool.release(buf);
            break;
        }

        int64_t chunk_num = 0;
        memcpy(&chunk_num, buf.data, sizeof(chunk_num));
        std::cout << "[Producer][OPTIMIZED] Received chunk " << chunk_num
                  << "  (" << total_bytes << " bytes)\n";

        queue.push(buf);
    }

    Buffer sentinel;
    queue.push(sentinel);

    std::cout << "[Producer][OPTIMIZED] Exiting\n";
}

// ============================================================
// BASELINE PRODUCER
// recv() into pageable heap (malloc), then copy to pinned.
// NIC → kernel socket buffer → pageable heap → pinned → GPU
// This is the naive path — 3 copies total, what most code does.
// ============================================================
void producer_baseline(int sock, BufferPool& pool, BufferQueue& queue)
{
    std::cout << "[Producer][BASELINE] Starting — recv() into pageable heap\n";

    // Pageable staging buffer — what naive code would use
    char* pageable = (char*)malloc(CHUNK_SIZE);
    if (!pageable)
    {
        std::cerr << "[Producer][BASELINE] malloc failed\n";
        Buffer sentinel;
        queue.push(sentinel);
        return;
    }

    while (g_running.load())
    {
        // --- Copy 1: NIC → kernel socket buffer → pageable heap ---
        int  total_bytes   = 0;
        bool connection_ok = true;

        while (total_bytes < CHUNK_SIZE)
        {
            int bytes = recv(sock,
                             pageable + total_bytes,
                             CHUNK_SIZE - total_bytes,
                             0);
            if (bytes <= 0)
            {
                std::cout << "[Producer][BASELINE] Server closed connection\n";
                g_running.store(false);
                connection_ok = false;
                break;
            }
            total_bytes += bytes;
        }

        if (!connection_ok) break;

        // Acquire a pinned buffer from the pool
        Buffer buf = pool.acquire();

        if (!g_running.load())
        {
            pool.release(buf);
            break;
        }

        // --- Copy 2: pageable heap → pinned memory ---
        // This is the extra copy that the optimized path eliminates.
        memcpy(buf.data, pageable, CHUNK_SIZE);

        int64_t chunk_num = 0;
        memcpy(&chunk_num, buf.data, sizeof(chunk_num));
        std::cout << "[Producer][BASELINE] Received chunk " << chunk_num
                  << "  (" << total_bytes << " bytes)\n";

        queue.push(buf);
    }

    free(pageable);

    Buffer sentinel;
    queue.push(sentinel);

    std::cout << "[Producer][BASELINE] Exiting\n";
}

// ============================================================
// CONSUMER — same for both modes
// CudaStreamConsumer handles the pinned → GPU transfer
// with double-buffered CUDA streams.
// ============================================================
void consumer(BufferPool& pool, BufferQueue& queue, bool baseline_mode)
{
    const char* tag = baseline_mode ? "[Consumer][BASELINE]" : "[Consumer][OPTIMIZED]";
    std::cout << tag << " Starting\n";

    CudaStreamConsumer gpu_consumer(CHUNK_SIZE, /*report_every=*/50);

    while (true)
    {
        Buffer buf = queue.pop();

        if (buf.data == nullptr)   // sentinel = producer done
            break;

        gpu_consumer.submit(buf, pool);

        std::cout << tag << " Submitted buffer to GPU\n";
    }

    gpu_consumer.flush();

    // Final summary with mode label
    const BenchmarkStats& s = gpu_consumer.get_stats();
    printf("\n");
    printf("╔══════════════════════════════════════════╗\n");
    printf("║         FINAL BENCHMARK RESULTS          ║\n");
    printf("║  Mode: %-34s║\n", baseline_mode ? "BASELINE (3 copies)" : "OPTIMIZED (2 copies)");
    printf("╠══════════════════════════════════════════╣\n");
    printf("║  Buffers processed : %-20ld║\n", s.buffers_processed);
    printf("║  Avg memcpy time   : %-17.3f ms ║\n", s.avg_memcpy_ms());
    printf("║  Avg kernel time   : %-17.3f ms ║\n", s.avg_kernel_ms());
    printf("║  H->D Throughput   : %-15.3f GB/s ║\n", s.throughput_GBs());
    printf("╚══════════════════════════════════════════╝\n\n");

    std::cout << tag << " Exiting\n";
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------
int main(int argc, char* argv[])
{
    std::signal(SIGINT,  signal_handler);
    std::signal(SIGTERM, signal_handler);

    // --baseline flag check
    bool baseline_mode = false;
    for (int i = 1; i < argc; i++)
    {
        if (std::string(argv[i]) == "--baseline")
        {
            baseline_mode = true;
            break;
        }
    }

    // Read identity from environment
    uint32_t client_id = get_env_uint("CLIENT_ID", 0);
    uint32_t gpu_id    = get_env_uint("GPU_ID",    0);

    printf("\n");
    printf("╔══════════════════════════════════════════╗\n");
    printf("║           GPU STREAM CLIENT              ║\n");
    printf("║  Mode   : %-31s║\n", baseline_mode ? "BASELINE (pageable + memcpy)" : "OPTIMIZED (direct pinned)");
    printf("║  Client : %-31u║\n", client_id);
    printf("║  GPU    : %-31u║\n", gpu_id);
    printf("╚══════════════════════════════════════════╝\n\n");

    if (baseline_mode)
    {
        std::cout << "[Main] BASELINE MODE: recv() → pageable → pinned → GPU (3 copies)\n";
        std::cout << "[Main] This is what naive code does. Run without --baseline to see improvement.\n\n";
    }
    else
    {
        std::cout << "[Main] OPTIMIZED MODE: recv() → pinned → GPU (2 copies)\n";
        std::cout << "[Main] One pageable-heap copy eliminated vs baseline.\n\n";
    }

    // --- Socket setup ---
    sockaddr_in server{};
    g_sock = socket(AF_INET, SOCK_STREAM, 0);
    if (g_sock < 0)
    {
        std::cerr << "[Main] Socket creation failed\n";
        return -1;
    }

    server.sin_family = AF_INET;
    server.sin_port   = htons(PORT);
    inet_pton(AF_INET, "127.0.0.1", &server.sin_addr);

    if (connect(g_sock, (sockaddr*)&server, sizeof(server)) < 0)
    {
        std::cerr << "[Main] Connection failed — is the server running?\n";
        return -1;
    }

    std::cout << "[Main] Connected to server\n";

    // --- Send handshake ---
    ClientHandshake hs{};
    hs.client_id = client_id;
    hs.gpu_id    = gpu_id;

    if (send(g_sock, &hs, sizeof(hs), 0) != sizeof(hs))
    {
        std::cerr << "[Main] Handshake send failed\n";
        return -1;
    }

    std::cout << "[Main] Handshake sent  (client_id=" << client_id
              << "  gpu_id=" << gpu_id << ")\n\n";

    // --- Pipeline setup ---
    BufferPool  pool(POOL_SIZE, CHUNK_SIZE);
    BufferQueue queue;

    // Launch the correct producer based on mode
    std::thread producer_thread(
        baseline_mode ? producer_baseline : producer_optimized,
        g_sock,
        std::ref(pool),
        std::ref(queue)
    );

    std::thread consumer_thread(consumer,
                                std::ref(pool),
                                std::ref(queue),
                                baseline_mode);

    producer_thread.join();
    consumer_thread.join();

    close(g_sock);
    g_sock = -1;

    std::cout << "[Main] Clean shutdown complete\n";
    return 0;
}
