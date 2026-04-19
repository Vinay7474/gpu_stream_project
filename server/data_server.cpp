#include <iostream>
#include <cstring>
#include <cstdlib>
#include <csignal>
#include <unistd.h>
#include <arpa/inet.h>
#include <thread>
#include <vector>
#include <mutex>
#include <chrono>
#include <atomic>

#include "../include/chunk_index.h"

#define PORT         8080
#define CHUNK_SIZE   (1024 * 1024)   // 1 MB per chunk
#define TOTAL_CHUNKS 1000            // simulated dataset (1000 MB total)
#define TARGET_MBPS  200.0           // send rate per client in MB/s

// ------------------------------------------------------------
// ClientHandshake
// First message every client sends after connecting.
// Fixed size struct — no serialization library needed.
// ------------------------------------------------------------
struct ClientHandshake
{
    uint32_t client_id;   // logical client number (0, 1, 2 ...)
    uint32_t gpu_id;      // which GPU this client is using
};

// ------------------------------------------------------------
// Globals
// ------------------------------------------------------------
static int               g_server_fd = -1;
static std::atomic<bool> g_running(true);
static std::mutex        g_print_mutex;

// Thread-safe logging — prevents interleaved output from threads
#define SERVER_LOG(msg)                                          \
    do {                                                         \
        std::lock_guard<std::mutex> _lg(g_print_mutex);         \
        std::cout << msg << "\n";                                \
    } while(0)

void signal_handler(int)
{
    std::cout << "\n[Server] Caught signal, shutting down...\n";
    g_running.store(false);
    if (g_server_fd >= 0) close(g_server_fd);
    std::exit(0);
}

// ------------------------------------------------------------
// send_all — retry until all bytes are sent
// ------------------------------------------------------------
bool send_all(int sock, const char* data, int size)
{
    int total = 0;
    while (total < size)
    {
        int bytes = send(sock, data + total, size - total, 0);
        if (bytes <= 0) return false;
        total += bytes;
    }
    return true;
}

// ------------------------------------------------------------
// RateLimiter — one instance per client thread
// Controls how fast this thread sends to its client.
// ------------------------------------------------------------
struct RateLimiter
{
    double target_bps;         // bytes per second
    double bytes_sent = 0.0;
    std::chrono::steady_clock::time_point window_start;

    explicit RateLimiter(double mbps)
        : target_bps(mbps * 1024.0 * 1024.0)
        , window_start(std::chrono::steady_clock::now())
    {}

    void throttle()
    {
        if (target_bps <= 0.0) return;

        auto   now     = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(
                             now - window_start).count();
        double allowed = target_bps * elapsed;

        if (bytes_sent > allowed)
        {
            double sleep_sec = (bytes_sent - allowed) / target_bps;
            std::this_thread::sleep_for(
                std::chrono::duration<double>(sleep_sec));
        }

        // Reset window every 5 seconds to prevent float drift
        if (elapsed > 5.0)
        {
            window_start = std::chrono::steady_clock::now();
            bytes_sent   = 0.0;
        }
    }

    void record(size_t bytes) { bytes_sent += bytes; }
};

// ------------------------------------------------------------
// simulate_chunk
//
// Fills buf with data representing chunk_num.
// First 8 bytes = chunk number so client can verify shard.
// Rest = repeating fill based on chunk number.
//
// REPLACE THIS with fread() from a real dataset file later.
// Everything else in the server stays the same.
// ------------------------------------------------------------
void simulate_chunk(char* buf, int64_t chunk_num)
{
    memcpy(buf, &chunk_num, sizeof(chunk_num));
    memset(buf + sizeof(chunk_num),
           (int)(chunk_num % 256),
           CHUNK_SIZE - sizeof(chunk_num));
}

// ------------------------------------------------------------
// handle_client
//
// Runs in its own thread — one per connected client.
//
// Flow:
//   1. Read handshake  → know who this client is
//   2. Loop:
//        ask ChunkIndex for next chunk number
//        if -1 → dataset done, close connection
//        simulate (or read) that chunk
//        throttle if needed
//        send chunk to client
//   3. Cleanup
// ------------------------------------------------------------
void handle_client(int sock, ChunkIndex& chunk_index)
{
    // --- Step 1: handshake ---
    ClientHandshake hs{};
    int n = recv(sock, &hs, sizeof(hs), MSG_WAITALL);
    if (n != (int)sizeof(hs))
    {
        SERVER_LOG("[Server] Bad handshake, dropping connection");
        close(sock);
        return;
    }

    SERVER_LOG("[Server] Client " << hs.client_id
               << " connected  (GPU " << hs.gpu_id << ")");

    // --- Step 2: allocate per-thread resources ---
    char*       send_buf = new char[CHUNK_SIZE];
    RateLimiter rate(TARGET_MBPS);
    long        chunks_sent = 0;

    // --- Step 3: send loop ---
    while (g_running.load())
    {
        int64_t chunk_num = chunk_index.next();

        if (chunk_num == -1)
        {
            // Dataset fully distributed to all clients
            SERVER_LOG("[Server] Client " << hs.client_id
                       << " — dataset exhausted, closing connection");
            break;
        }

        simulate_chunk(send_buf, chunk_num);

        rate.throttle();

        if (!send_all(sock, send_buf, CHUNK_SIZE))
        {
            SERVER_LOG("[Server] Client " << hs.client_id
                       << " disconnected at chunk " << chunk_num);
            break;
        }

        rate.record(CHUNK_SIZE);
        chunks_sent++;

        SERVER_LOG("[Server] Client " << hs.client_id
                   << " → chunk "    << chunk_num
                   << "  (sent "     << chunks_sent << " total)"
                   << "  ["          << chunk_index.remaining()
                   << " remaining]");
    }

    // --- Step 4: cleanup ---
    SERVER_LOG("[Server] Client " << hs.client_id
               << " finished. Sent " << chunks_sent << " chunks.");

    delete[] send_buf;
    close(sock);
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------
int main()
{
    std::signal(SIGINT,  signal_handler);
    std::signal(SIGTERM, signal_handler);

    // One shared ChunkIndex — all client threads pull from this
    ChunkIndex chunk_index(TOTAL_CHUNKS);

    // --- Socket setup ---
    sockaddr_in address{};
    g_server_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (g_server_fd < 0)
    {
        std::cerr << "[Server] Socket creation failed\n";
        return -1;
    }

    int opt = 1;
    setsockopt(g_server_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    address.sin_family      = AF_INET;
    address.sin_addr.s_addr = INADDR_ANY;
    address.sin_port        = htons(PORT);

    if (bind(g_server_fd, (sockaddr*)&address, sizeof(address)) < 0)
    {
        std::cerr << "[Server] Bind failed\n";
        return -1;
    }

    if (listen(g_server_fd, 8) < 0)
    {
        std::cerr << "[Server] Listen failed\n";
        return -1;
    }

    SERVER_LOG("[Server] Listening on port " << PORT);
    SERVER_LOG("[Server] Dataset  : " << TOTAL_CHUNKS << " chunks ("
               << TOTAL_CHUNKS << " MB simulated)");
    SERVER_LOG("[Server] Rate     : " << TARGET_MBPS << " MB/s per client");
    SERVER_LOG("[Server] Waiting for clients to connect...");

    // --- Accept loop ---
    // Runs forever, spawns one thread per connecting client.
    // All threads share chunk_index — atomic counter inside
    // guarantees no two threads get the same chunk number.
    std::vector<std::thread> client_threads;

    while (g_running.load())
    {
        sockaddr_in client_addr{};
        socklen_t   addr_len = sizeof(client_addr);

        int client_sock = accept(g_server_fd,
                                 (sockaddr*)&client_addr,
                                 &addr_len);
        if (client_sock < 0)
        {
            if (g_running.load())
                std::cerr << "[Server] Accept error\n";
            break;
        }

        char ip[INET_ADDRSTRLEN];
        inet_ntop(AF_INET, &client_addr.sin_addr, ip, sizeof(ip));
        SERVER_LOG("[Server] New TCP connection from " << ip);

        // Spawn a thread for this client
        // chunk_index passed by ref — safe because it outlives all threads
        client_threads.emplace_back(handle_client,
                                    client_sock,
                                    std::ref(chunk_index));
    }

    // Wait for all client threads to finish cleanly
    for (auto& t : client_threads)
        if (t.joinable()) t.join();

    SERVER_LOG("[Server] All clients done. Exiting.");
    close(g_server_fd);
    return 0;
}
