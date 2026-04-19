#pragma once

// ------------------------------------------------------------
// NetworkGPUStream
//
// Self-contained C++ class that wraps the entire pipeline:
//   recv() → pinned memory → CUDA streams → GPU tensor
//
// Owns all threads internally — Python sees only:
//   stream = NetworkGPUStream(host, port, chunk_size, device_id)
//   for tensor in stream:
//       model(tensor)
//
// Thread model:
//   Python calls next() on the main thread.
//   Producer thread runs recv() in background.
//   Tensors are built from pinned memory using torch::from_blob,
//   then moved to GPU — zero extra copy.
// ------------------------------------------------------------

#include <string>
#include <thread>
#include <atomic>
#include <stdexcept>
#include <cstring>
#include <iostream>

#include <arpa/inet.h>
#include <unistd.h>
#include <cuda_runtime.h>

#include <torch/extension.h>

#include "../include/buffer.h"
#include "../include/buffer_pool.h"
#include "../include/buffer_queue.h"
#include "../include/benchmark.h"

// ------------------------------------------------------------
// Forward declaration — kernel defined in bindings.cpp
// (compiled by nvcc as part of the extension build)
// ------------------------------------------------------------
__global__ void process(char* data, int size);

// ------------------------------------------------------------
// ClientHandshake — must match data_server.cpp
// ------------------------------------------------------------
struct ClientHandshake
{
    uint32_t client_id;
    uint32_t gpu_id;
};

// ------------------------------------------------------------
// NetworkGPUStream
// ------------------------------------------------------------
class NetworkGPUStream
{
public:
    // --------------------------------------------------------
    // Constructor — connects and starts the producer thread
    // --------------------------------------------------------
    NetworkGPUStream(const std::string& host,
                     int                port,
                     size_t             chunk_size  = 1024 * 1024,
                     int                device_id   = 0,
                     uint32_t           client_id   = 0,
                     int                pool_size   = 4)
        : host_(host)
        , port_(port)
        , chunk_size_(chunk_size)
        , device_id_(device_id)
        , client_id_(client_id)
        , pool_(pool_size, chunk_size)
        , running_(true)
        , done_(false)
        , sock_(-1)
    {
        connect_to_server();
        producer_thread_ = std::thread(&NetworkGPUStream::producer_loop, this);
    }

    // --------------------------------------------------------
    // Destructor — clean shutdown
    // --------------------------------------------------------
    ~NetworkGPUStream()
    {
        running_.store(false);
        if (sock_ >= 0) ::close(sock_);
        if (producer_thread_.joinable()) producer_thread_.join();
    }

    // --------------------------------------------------------
    // Python __iter__ — returns self
    // --------------------------------------------------------
    NetworkGPUStream& iter() { return *this; }

    // --------------------------------------------------------
    // Python __next__
    //
    // Pops one filled pinned buffer from the queue,
    // wraps it as a torch tensor on CPU (zero-copy via from_blob
    // with pinned memory), then moves it to the GPU.
    //
    // Raises StopIteration when the server closes.
    // --------------------------------------------------------
    torch::Tensor next()
    {
        if (done_)
            throw pybind11::stop_iteration();

        Buffer buf = queue_.pop();

        if (buf.data == nullptr)
        {
            // Sentinel — producer finished
            done_ = true;
            stats_.print();
            throw pybind11::stop_iteration();
        }

        // Wrap pinned memory as a CPU tensor — no copy
        // torch::from_blob does NOT take ownership; we manage lifetime
        auto options = torch::TensorOptions()
                           .dtype(torch::kUInt8)
                           .device(torch::kCPU);

        torch::Tensor cpu_tensor = torch::from_blob(
            buf.data,
            { (long)chunk_size_ },
            options
        );

        // Move to GPU — this triggers one DMA transfer (fast, async)
        // cudaMemcpyAsync under the hood via PyTorch's CUDA backend
        torch::Tensor gpu_tensor = cpu_tensor.to(
            torch::Device(torch::kCUDA, device_id_)
        );

        // Release pinned buffer back to pool
        // Safe: to() is synchronous from Python's perspective
        pool_.release(buf);

        // Track timing (simplified — full timing is in CudaStreamConsumer)
        stats_.buffers_processed += 1;
        stats_.bytes_per_buffer   = chunk_size_;

        return gpu_tensor;
    }

    // --------------------------------------------------------
    // stats() — expose benchmark data to Python
    // --------------------------------------------------------
    pybind11::dict get_stats() const
    {
        pybind11::dict d;
        d["buffers_processed"] = stats_.buffers_processed;
        d["throughput_GBs"]    = stats_.throughput_GBs();
        d["avg_memcpy_ms"]     = stats_.avg_memcpy_ms();
        return d;
    }

private:
    // --------------------------------------------------------
    // connect_to_server — sets up TCP socket + handshake
    // --------------------------------------------------------
    void connect_to_server()
    {
        sock_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sock_ < 0)
            throw std::runtime_error("[NetworkGPUStream] socket() failed");

        sockaddr_in server{};
        server.sin_family = AF_INET;
        server.sin_port   = htons(port_);

        if (inet_pton(AF_INET, host_.c_str(), &server.sin_addr) <= 0)
            throw std::runtime_error("[NetworkGPUStream] Invalid host: " + host_);

        if (::connect(sock_, (sockaddr*)&server, sizeof(server)) < 0)
            throw std::runtime_error(
                "[NetworkGPUStream] connect() failed — is the server running?");

        ClientHandshake hs{};
        hs.client_id = client_id_;
        hs.gpu_id    = (uint32_t)device_id_;

        if (::send(sock_, &hs, sizeof(hs), 0) != (int)sizeof(hs))
            throw std::runtime_error("[NetworkGPUStream] Handshake send failed");

        std::cout << "[NetworkGPUStream] Connected  "
                  << "client_id=" << client_id_
                  << "  gpu_id="  << device_id_ << "\n";
    }

    // --------------------------------------------------------
    // producer_loop — runs on background thread
    // recv() directly into pinned buffer, push to queue
    // --------------------------------------------------------
    void producer_loop()
    {
        std::cout << "[NetworkGPUStream] Producer thread started\n";

        while (running_.load())
        {
            Buffer buf = pool_.acquire();

            if (!running_.load())
            {
                pool_.release(buf);
                break;
            }

            int  total      = 0;
            bool ok         = true;

            while (total < (int)chunk_size_)
            {
                int n = ::recv(sock_,
                               buf.data + total,
                               chunk_size_ - total,
                               0);
                if (n <= 0)
                {
                    std::cout << "[NetworkGPUStream] Server closed connection\n";
                    running_.store(false);
                    ok = false;
                    break;
                }
                total += n;
            }

            if (!ok)
            {
                pool_.release(buf);
                break;
            }

            queue_.push(buf);
        }

        // Push sentinel so next() unblocks and raises StopIteration
        Buffer sentinel;
        queue_.push(sentinel);

        std::cout << "[NetworkGPUStream] Producer thread exiting\n";
    }

    // --- config ---
    std::string  host_;
    int          port_;
    size_t       chunk_size_;
    int          device_id_;
    uint32_t     client_id_;

    // --- pipeline ---
    BufferPool   pool_;
    BufferQueue  queue_;

    // --- threading ---
    std::thread       producer_thread_;
    std::atomic<bool> running_;
    bool              done_;
    int               sock_;

    // --- stats ---
    BenchmarkStats stats_;
};