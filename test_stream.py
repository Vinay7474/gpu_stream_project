"""
test_stream.py — verifies the faststream Python extension works.

Run from project root AFTER building:
    cd python && python3 setup.py build_ext --inplace && cd ..
    python3 test_stream.py

Start the server first:
    ./build/data_server
"""

import sys
import os

# Add python/ directory to path so faststream.so is always found
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "python"))

import torch
import faststream
import time

def main():
    print("=" * 50)
    print("faststream Python API test")
    print("=" * 50)

    stream = faststream.NetworkGPUStream(
        host       = "127.0.0.1",
        port       = 8080,
        chunk_size = 1024 * 1024,
        device_id  = 0,
        client_id  = 0,
    )

    print(f"[test] CUDA available : {torch.cuda.is_available()}")
    print(f"[test] GPU            : {torch.cuda.get_device_name(0)}")
    print()

    count      = 0
    start_time = time.perf_counter()

    for batch in stream:
        assert batch.device.type == "cuda", "Tensor not on GPU!"
        assert batch.shape[0] == 1024 * 1024

        count += 1
        if count % 100 == 0:
            elapsed = time.perf_counter() - start_time
            gb      = count * 1024 * 1024 / (1024**3)
            print(f"[test] {count:>5} batches  |  "
                  f"{gb:.2f} GB received  |  "
                  f"{gb/elapsed:.3f} GB/s")

    elapsed = time.perf_counter() - start_time
    gb      = count * 1024 * 1024 / (1024**3)

    print()
    print("=" * 50)
    print(f"  Batches received : {count}")
    print(f"  Total data       : {gb:.2f} GB")
    print(f"  Wall time        : {elapsed:.2f} s")
    print(f"  Throughput       : {gb/elapsed:.3f} GB/s")
    print()

    stats = stream.get_stats()
    print(f"  C++ stats:")
    print(f"    buffers_processed : {stats['buffers_processed']}")
    print(f"    throughput_GBs    : {stats['throughput_GBs']:.3f}")
    print(f"    avg_memcpy_ms     : {stats['avg_memcpy_ms']:.3f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
