#pragma once
#include <cstddef>
#include <cstdio>

// ------------------------------------------------------------
// Holds cumulative timing data collected by CudaStreamConsumer
// ------------------------------------------------------------
struct BenchmarkStats
{
    double total_memcpy_ms    = 0.0;
    double total_kernel_ms    = 0.0;
    long   buffers_processed  = 0;
    size_t bytes_per_buffer   = 0;

    // Derived metrics
    double avg_memcpy_ms() const
    {
        if (buffers_processed == 0) return 0.0;
        return total_memcpy_ms / buffers_processed;
    }

    double avg_kernel_ms() const
    {
        if (buffers_processed == 0) return 0.0;
        return total_kernel_ms / buffers_processed;
    }

    // Throughput based on memcpy time (host→device transfer rate)
    double throughput_GBs() const
    {
        if (total_memcpy_ms == 0.0) return 0.0;
        double total_bytes = (double)buffers_processed * bytes_per_buffer;
        double total_sec   = total_memcpy_ms / 1000.0;
        return (total_bytes / (1024.0 * 1024.0 * 1024.0)) / total_sec;
    }

    void print() const
    {
        printf("\n========== Benchmark Report ==========\n");
        printf("  Buffers processed : %ld\n",    buffers_processed);
        printf("  Avg memcpy time   : %.3f ms\n", avg_memcpy_ms());
        printf("  Avg kernel time   : %.3f ms\n", avg_kernel_ms());
        printf("  H->D Throughput   : %.3f GB/s\n", throughput_GBs());
        printf("======================================\n\n");
    }

    void reset()
    {
        total_memcpy_ms   = 0.0;
        total_kernel_ms   = 0.0;
        buffers_processed = 0;
    }
};
