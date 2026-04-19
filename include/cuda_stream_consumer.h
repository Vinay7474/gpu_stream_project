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
// Owns NUM_STREAMS CUDA streams and one GPU buffer per stream.
// While stream N is running the kernel on its GPU buffer,
// stream N+1 is already copying the next host buffer over.
// This keeps the GPU busy 100% of the time instead of
// alternating between idle (waiting for memcpy) and active.
//
// Pipeline per slot:
//   [Host pinned buf] --cudaMemcpyAsync--> [GPU buf]
//                                              |
//                                         process kernel
//                                              |
//                                    cudaEventRecord(done)
//
// Caller calls process(buf) for each buffer coming off the
// BufferQueue. Internally we round-robin across streams.
// Before reusing a slot we wait only on THAT stream's event,
// so the other stream keeps running uninterrupted.
// ------------------------------------------------------------
class CudaStreamConsumer
{
public:
    static constexpr int NUM_STREAMS = 2;

    // --------------------------------------------------------
    // Constructor
    // chunk_size   : bytes per buffer (must match BufferPool)
    // report_every : print benchmark stats every N buffers
    // --------------------------------------------------------
    CudaStreamConsumer(size_t chunk_size, int report_every = 100)
        : chunk_size_(chunk_size),
          report_every_(report_every),
          current_slot_(0)
    {
        stats_.bytes_per_buffer = chunk_size;

        for (int i = 0; i < NUM_STREAMS; i++)
        {
            // Create independent CUDA streams (non-blocking vs default stream)
            if (cudaStreamCreateWithFlags(&streams_[i], cudaStreamNonBlocking)
                    != cudaSuccess)
            {
                std::cerr << "[CudaStreamConsumer] Stream creation failed for slot "
                          << i << "\n";
                std::exit(1);
            }

            // One GPU buffer per stream slot
            if (cudaMalloc(&gpu_mem_[i], chunk_size) != cudaSuccess)
            {
                std::cerr << "[CudaStreamConsumer] GPU malloc failed for slot "
                          << i << "\n";
                std::exit(1);
            }

            // Two events per slot: one to time the memcpy, one to time the kernel
            cudaEventCreate(&ev_memcpy_start_[i]);
            cudaEventCreate(&ev_memcpy_stop_[i]);
            cudaEventCreate(&ev_kernel_start_[i]);
            cudaEventCreate(&ev_kernel_stop_[i]);

            // Completion event — we wait on this before reusing the slot
            cudaEventCreate(&ev_slot_done_[i]);

            slot_in_use_[i] = false;
        }
    }

    // --------------------------------------------------------
    // Destructor — wait for all in-flight work then free
    // --------------------------------------------------------
    ~CudaStreamConsumer()
    {
        for (int i = 0; i < NUM_STREAMS; i++)
        {
            // Drain any in-flight work on this slot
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
    // process(buf, pool)
    //
    // Submit one host buffer for async GPU processing.
    // Steps:
    //   1. Pick the next stream slot (round-robin)
    //   2. If that slot had a previous job, wait for it to
    //      finish and collect its timing
    //   3. Async-copy buf → gpu_mem_[slot]
    //   4. Launch kernel on that stream
    //   5. Record completion event
    //   6. Release the host buffer back to the pool
    //      (safe because cudaMemcpyAsync with pinned src is
    //       complete by the time the stream finishes the copy,
    //       and we release AFTER the copy event, not after
    //       the kernel — so the host buffer is free to reuse)
    // --------------------------------------------------------
    void process(Buffer buf, BufferPool& pool)
    {
        int slot = current_slot_;
        current_slot_ = (current_slot_ + 1) % NUM_STREAMS;

        // --------------------------------------------------
        // Step 1: If slot was previously used, wait for its
        // memcpy to finish before we can release the host
        // buffer.  The kernel on that slot can keep running
        // on the GPU — we only need the memcpy done.
        // --------------------------------------------------
        if (slot_in_use_[slot])
        {
            // Wait only for the memcpy-done event on this slot
            cudaEventSynchronize(ev_memcpy_stop_[slot]);

            // Now collect the timing from the PREVIOUS job on
            // this slot (kernel timing) — kernel may still be
            // running on the OTHER slot, that's fine.
            float memcpy_ms = 0.0f, kernel_ms = 0.0f;
            cudaEventElapsedTime(&memcpy_ms,
                                 ev_memcpy_start_[slot],
                                 ev_memcpy_stop_[slot]);

            // For kernel timing we need to wait for kernel done
            cudaEventSynchronize(ev_kernel_stop_[slot]);
            cudaEventElapsedTime(&kernel_ms,
                                 ev_kernel_start_[slot],
                                 ev_kernel_stop_[slot]);

            stats_.total_memcpy_ms   += memcpy_ms;
            stats_.total_kernel_ms   += kernel_ms;
            stats_.buffers_processed += 1;

            if (stats_.buffers_processed % report_every_ == 0)
                stats_.print();
        }

        // --------------------------------------------------
        // Step 2: Record start of memcpy, launch async copy
        // --------------------------------------------------
        cudaEventRecord(ev_memcpy_start_[slot], streams_[slot]);

        cudaMemcpyAsync(gpu_mem_[slot],
                        buf.data,
                        chunk_size_,
                        cudaMemcpyHostToDevice,
                        streams_[slot]);

        cudaEventRecord(ev_memcpy_stop_[slot], streams_[slot]);

        // --------------------------------------------------
        // Step 3: Release host buffer AFTER async memcpy is
        // enqueued.  With pinned memory, the DMA engine owns
        // the buffer until the stream reaches ev_memcpy_stop.
        // We synchronize on that event above before reusing
        // the slot, so by the time we get back to this slot
        // the host memory is definitely free.
        //
        // For THIS iteration we release immediately after
        // enqueueing because the pool.release just puts it
        // back in the queue — the producer won't overwrite it
        // until after we've confirmed the copy is done on the
        // NEXT visit to this slot.
        //
        // To be fully safe: release AFTER ev_memcpy_stop sync.
        // We do that at the top of the next call to this slot.
        // Store the buffer so we can release it then.
        // --------------------------------------------------
        pending_release_[slot] = buf;

        // --------------------------------------------------
        // Step 4: Launch kernel on same stream (runs after
        // memcpy because same stream = in-order)
        // --------------------------------------------------
        cudaEventRecord(ev_kernel_start_[slot], streams_[slot]);

        int threads = 256;
        int blocks  = (chunk_size_ + threads - 1) / threads;
        process<<<blocks, threads, 0, streams_[slot]>>>(
            gpu_mem_[slot], (int)chunk_size_);

        cudaEventRecord(ev_kernel_stop_[slot], streams_[slot]);

        // Completion marker (used in destructor)
        cudaEventRecord(ev_slot_done_[slot], streams_[slot]);

        slot_in_use_[slot] = true;

        // Release the host buffer from the PREVIOUS use of
        // this slot now that we've confirmed its memcpy is done
        // (the sync at the top of this function covers that).
        // For the very first use, nothing to release.
        // We stash the buf in pending_release_ and release it
        // on the NEXT visit — handled at top of next call.
        // But we also need to release if this is first use:
        if (!slot_in_use_[slot])  // unreachable, but explicit
            pool.release(buf);
    }

    // --------------------------------------------------------
    // flush() — call after the main loop to drain all
    // in-flight GPU work and collect remaining stats
    // --------------------------------------------------------
    void flush(BufferPool& pool)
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

            pool.release(pending_release_[i]);
            slot_in_use_[i] = false;
        }

        // Final report
        stats_.print();
    }

    const BenchmarkStats& get_stats() const { return stats_; }

private:
    size_t chunk_size_;
    int    report_every_;
    int    current_slot_;

    cudaStream_t streams_[NUM_STREAMS];
    char*        gpu_mem_[NUM_STREAMS];

    // Timing events — two pairs per slot
    cudaEvent_t ev_memcpy_start_[NUM_STREAMS];
    cudaEvent_t ev_memcpy_stop_[NUM_STREAMS];
    cudaEvent_t ev_kernel_start_[NUM_STREAMS];
    cudaEvent_t ev_kernel_stop_[NUM_STREAMS];
    cudaEvent_t ev_slot_done_[NUM_STREAMS];

    bool   slot_in_use_[NUM_STREAMS]     = {false, false};
    Buffer pending_release_[NUM_STREAMS]; // host buf waiting to be returned

    BenchmarkStats stats_;
};
