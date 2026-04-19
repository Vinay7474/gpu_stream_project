# faststream

Zero-copy network-to-GPU data pipeline for ML training.

Eliminates redundant CPU memory copies when streaming training data from a network server to a GPU. No RDMA hardware required — pure software optimization.

## The problem

Standard data ingestion makes 3 memory copies before data reaches the GPU:

```
NIC → Kernel Socket Buffer → Pageable Heap → Pinned Memory → GPU
                copy 1            copy 2          copy 3 (DMA)
```

Each copy burns CPU cycles and stalls the GPU waiting for data.

## What faststream does

By calling `recv()` directly into pinned (page-locked) memory, one copy is eliminated:

```
NIC → Kernel Socket Buffer → Pinned Memory → GPU
                copy 1          copy 2 (DMA)
```

Combined with double-buffered CUDA streams, the GPU never idles waiting for a transfer.

## Benchmark results

Tested on NVIDIA RTX 3050 Laptop GPU, 1000 × 1MB buffers:

| Mode | H→D Throughput | Avg memcpy | Avg kernel |
|------|---------------|------------|------------|
| **Optimized** (2 copies) | **4.585 GB/s** | 0.213 ms | 0.126 ms |
| Baseline (3 copies) | 3.897 GB/s | 0.251 ms | 0.141 ms |

**17.7% throughput improvement** with zero hardware changes.

Python API sustained throughput: **1.703 GB/s** (RTX 3050 Laptop, PCIe).

## Requirements

- Linux (tested on Ubuntu 22.04)
- CUDA 11.5+
- Python 3.8+
- GCC with C++17 support
- PyTorch (installed automatically by `install.sh`)

## Installation

```bash
git clone https://github.com/yourusername/gpu_stream_project
cd gpu_stream_project
bash install.sh
source venv/bin/activate
```

## Quick start

**Terminal 1 — start the data server:**
```bash
./build/data_server
```

**Terminal 2 — run the Python test:**
```bash
source venv/bin/activate
python3 test_stream.py
```

Expected output:
```
faststream Python API test
==================================================
[NetworkGPUStream] Connected  client_id=0  gpu_id=0
[test] CUDA available : True
[test] GPU            : NVIDIA GeForce RTX 3050 Laptop GPU

[test]   100 batches  |  0.10 GB received  |  0.367 GB/s
[test]   500 batches  |  0.49 GB received  |  1.258 GB/s
[test]  1000 batches  |  0.98 GB received  |  1.818 GB/s

  Batches received : 1000
  Total data       : 0.98 GB
  Wall time        : 0.57 s
  Throughput       : 1.703 GB/s
```

## Python API

```python
import faststream

stream = faststream.NetworkGPUStream(
    host       = "127.0.0.1",
    port       = 8080,
    chunk_size = 1024 * 1024,  # must match server
    device_id  = 0,            # GPU index
    client_id  = 0,            # unique per client in multi-GPU setups
)

for batch in stream:
    # batch is a torch.Tensor already on the GPU
    x = batch.float() / 255.0
    loss = model(x)
    loss.backward()

stats = stream.get_stats()
print(stats["throughput_GBs"])
```

## Multi-GPU / multi-machine

The server assigns data shards atomically — no two clients ever receive the same chunk.

```bash
# Server machine
./build/data_server

# Machine 1, GPU 0
CLIENT_ID=0 GPU_ID=0 python3 test_stream.py

# Machine 2, GPU 0  (change host to server IP)
CLIENT_ID=1 GPU_ID=0 python3 test_stream.py

# Machine 3, GPU 0
CLIENT_ID=2 GPU_ID=0 python3 test_stream.py
```

Each client gets a unique shard. Faster clients automatically receive more chunks — natural load balancing with no fixed assignment.

## Run the C++ benchmark directly

To reproduce the baseline vs optimized numbers:

```bash
# Terminal 1
./build/data_server

# Terminal 2 — optimized path (2 copies)
CLIENT_ID=0 GPU_ID=0 ./build/client_pipeline

# Restart server, then run baseline
CLIENT_ID=0 GPU_ID=0 ./build/client_pipeline --baseline
```

## Project structure

```
gpu_stream_project/
├── include/
│   ├── buffer.h               # pinned memory buffer struct
│   ├── buffer_pool.h          # pre-allocated pool with backpressure
│   ├── buffer_queue.h         # thread-safe producer-consumer queue
│   ├── chunk_index.h          # lock-free atomic shard counter
│   ├── cuda_stream_consumer.h # double-buffered CUDA stream pipeline
│   └── benchmark.h            # timing and throughput stats
├── client/
│   └── client_pipeline.cu     # C++ client with --baseline flag
├── server/
│   └── data_server.cpp        # multi-client TCP server
├── python/
│   ├── network_gpu_stream.h   # C++ wrapper class
│   ├── bindings.cpp           # pybind11 module
│   ├── kernels.cu             # CUDA preprocessing kernel
│   └── setup.py               # builds the Python extension
├── test_stream.py             # end-to-end Python test
├── install.sh                 # one-command setup
└── Makefile
```

## How it works

**Buffer pool** — `cudaHostAlloc` pre-allocates N pinned buffers at startup. The producer acquires a buffer, calls `recv()` directly into it, and pushes it to a queue. The consumer pops it and submits it to the GPU pipeline.

**Early release** — the host buffer is released back to the pool immediately after `cudaMemcpyAsync` is enqueued, not after the kernel finishes. The DMA engine owns the transfer from that point. This prevents pool starvation when GPU processing is slower than network ingestion.

**Double-buffered CUDA streams** — two streams alternate: while stream 0 runs the preprocessing kernel on buffer A, stream 1 is already transferring buffer B. The GPU is never idle waiting for a transfer to complete.

**Atomic shard assignment** — `ChunkIndex` uses a single `std::atomic<int64_t>` counter. Each client thread calls `fetch_add` independently — one CPU instruction, no mutex, no two clients ever get the same chunk.

## Target audience

- Researchers training on mid-range GPUs without RDMA
- Engineers bottlenecked on data ingestion, not compute
- Anyone doing distributed training over standard TCP
