#pragma once
#include "buffer.h"
#include "buffer_pool.h"
#include "benchmark.h"
#include <cuda_runtime.h>
#include <iostream>
#include <cstdio>

// ------------------------------------------------------------
// Forward declaration of the processing kernel
// Defined in client_pipeline.cu
// ------------------------------------------------------------
__global__ void process(char* data, int size);


// ------------------------------------------------------------
// CudaStreamConsumer
//
// Owns 2 CUDA streams and one GPU buffer per stream.
// While stream 0 runs the kernel, stream 1 is already copying
// the next buffer. GPU stays busy continuously.
//
// Host buffer release strategy:
//   cudaMemcpyAsync with pinned src only ENQUEUES the DMA.
//   The DMA engine handles the actual transfer independently.
//   Once enqueued, the CPU does not need to hold the source
//   pointer — so we release the host buffer back to the pool
//   IMMEDIATELY after the enqueue call.
//   This breaks the deadlock where the pool runs dry because
//   buffers were held until the next submit() call.
// ------------------------------------------------------------
class CudaStreamConsumer
{
public:
    static constexpr int NUM_STREAMS = 2;

    CudaStreamConsumer(size_t chunk_size, int report_every = 100)
        : chunk_size_(chunk_size)
        , report_every_(report_every)
        , current_slot_(0)
    {
        stats_.bytes_per_buffer = chunk_size;

        for (int i = 0; i < NUM_STREAMS; i++)
        {
            slot_in_use_[i] = false;

            if (cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking)
                    != cudaSuccess)
            {
                std::cerr << "[CudaStreamConsumer] Stream creation failed slot "
                          << i << "\n";
                std::exit(1);
            }

            if (cudaMalloc(&gpu_mem_[i], chunk_size) != cudaSuccess)
            {
                std::cerr << "[CudaStreamConsumer] GPU malloc failed slot "
                          << i << "\n";
                std::exit(1);
            }

            cudaEventCreate(&ev_memcpy_start_[i]);
            cudaEventCreate(&ev_memcpy_stop_[i]);
            cudaEventCreate(&ev_kernel_start_[i]);
            cudaEventCreate(&ev_kernel_stop_[i]);
            cudaEventCreate(&ev_slot_done_[i]);
        }
    }

    ~CudaStreamConsumer()
    {
        for (int i = 0; i < NUM_STREAMS; i++)
        {
            if (slot_in_use_[i])
                cudaEventSynchronize(ev_slot_done_[i]);

            cudaFree(gpu_mem_[i]);
            cudaStreamDestroy(streams_[i]);

            cudaEventDestroy(ev_memcpy_start_[i]);
            cudaEventDestroy(ev_memcpy_stop_[i]);
            cudaEventDestroy(ev_kernel_start_[i]);
            cudaEventDestroy(ev_kernel_stop_[i]);
            cudaEventDestroy(ev_slot_done_[i]);
        }
    }

    // --------------------------------------------------------
    // submit(buf, pool)
    //
    // Step 1 — If slot was in use, wait for its kernel to
    //           finish and collect timing.
    //           (host buffer was already released earlier)
    // Step 2 — Enqueue async memcpy pinned host → GPU
    // Step 3 — Release host buffer back to pool immediately
    //           (safe: DMA engine owns transfer from here)
    // Step 4 — Launch kernel on same stream after the copy
    // Step 5 — Record events, mark slot in use
    // --------------------------------------------------------
    void submit(Buffer buf, BufferPool& pool)
    {
        int slot      = current_slot_;
        current_slot_ = (current_slot_ + 1) % NUM_STREAMS;

        // --------------------------------------------------
        // Step 1: wait for previous kernel on this slot +
        //         collect its timing
        // --------------------------------------------------
        if (slot_in_use_[slot])
        {
            cudaEventSynchronize(ev_slot_done_[slot]);

            float memcpy_ms = 0.0f, kernel_ms = 0.0f;
            cudaEventElapsedTime(&memcpy_ms,
                                 ev_memcpy_start_[slot],
                                 ev_memcpy_stop_[slot]);
            cudaEventElapsedTime(&kernel_ms,
                                 ev_kernel_start_[slot],
                                 ev_kernel_stop_[slot]);

            stats_.total_memcpy_ms   += memcpy_ms;
            stats_.total_kernel_ms   += kernel_ms;
            stats_.buffers_processed += 1;

            if (stats_.buffers_processed % report_every_ == 0)
                stats_.print();

            slot_in_use_[slot] = false;
        }

        // --------------------------------------------------
        // Step 2: enqueue async memcpy on this slot's stream
        // --------------------------------------------------
        cudaEventRecord(ev_memcpy_start_[slot], streams_[slot]);

        cudaMemcpyAsync(gpu_mem_[slot],
                        buf.data,
                        chunk_size_,
                        cudaMemcpyHostToDevice,
                        streams_[slot]);

        cudaEventRecord(ev_memcpy_stop_[slot], streams_[slot]);

        // --------------------------------------------------
        // Step 3: release host buffer back to pool NOW
        // The DMA engine has the transfer queued — CPU is
        // free to reuse this pinned buffer for the next recv()
        // --------------------------------------------------
        pool.release(buf);

        // --------------------------------------------------
        // Step 4: kernel runs after memcpy (same stream)
        // --------------------------------------------------
        cudaEventRecord(ev_kernel_start_[slot], streams_[slot]);

        int threads = 256;
        int blocks  = ((int)chunk_size_ + threads - 1) / threads;
        process<<<blocks, threads, 0, streams_[slot]>>>(
                gpu_mem_[slot], (int)chunk_size_);

        cudaEventRecord(ev_kernel_stop_[slot], streams_[slot]);
        cudaEventRecord(ev_slot_done_[slot],   streams_[slot]);

        slot_in_use_[slot] = true;
    }

    // --------------------------------------------------------
    // flush() — drain all in-flight GPU work after main loop
    // --------------------------------------------------------
    void flush()
    {
        for (int i = 0; i < NUM_STREAMS; i++)
        {
            if (!slot_in_use_[i]) continue;

            cudaEventSynchronize(ev_slot_done_[i]);

            float memcpy_ms = 0.0f, kernel_ms = 0.0f;
            cudaEventElapsedTime(&memcpy_ms,
                                 ev_memcpy_start_[i],
                                 ev_memcpy_stop_[i]);
            cudaEventElapsedTime(&kernel_ms,
                                 ev_kernel_start_[i],
                                 ev_kernel_stop_[i]);

            stats_.total_memcpy_ms   += memcpy_ms;
            stats_.total_kernel_ms   += kernel_ms;
            stats_.buffers_processed += 1;

            slot_in_use_[i] = false;
        }

        stats_.print();
    }

    const BenchmarkStats& get_stats() const { return stats_; }

private:
    size_t chunk_size_;
    int    report_every_;
    int    current_slot_;

    cudaStream_t streams_[NUM_STREAMS];
    char*        gpu_mem_[NUM_STREAMS];

    cudaEvent_t  ev_memcpy_start_[NUM_STREAMS];
    cudaEvent_t  ev_memcpy_stop_[NUM_STREAMS];
    cudaEvent_t  ev_kernel_start_[NUM_STREAMS];
    cudaEvent_t  ev_kernel_stop_[NUM_STREAMS];
    cudaEvent_t  ev_slot_done_[NUM_STREAMS];

    bool           slot_in_use_[NUM_STREAMS];
    BenchmarkStats stats_;
};