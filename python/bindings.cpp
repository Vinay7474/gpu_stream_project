// ------------------------------------------------------------
// bindings.cpp
//
// Pure C++ — compiled by gcc.
// CUDA kernel lives in kernels.cu (compiled by nvcc).
// ------------------------------------------------------------

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include "network_gpu_stream.h"

namespace py = pybind11;

// ------------------------------------------------------------
// Module definition
// ------------------------------------------------------------
PYBIND11_MODULE(faststream, m)
{
    m.doc() = "faststream — zero-copy network-to-GPU data pipeline";

    py::class_<NetworkGPUStream>(m, "NetworkGPUStream")

        // ctor
        .def(py::init<const std::string&,  // host
                      int,                 // port
                      size_t,              // chunk_size  (default 1MB)
                      int,                 // device_id   (default 0)
                      uint32_t,            // client_id   (default 0)
                      int>(),              // pool_size   (default 4)
             py::arg("host"),
             py::arg("port"),
             py::arg("chunk_size") = 1024 * 1024,
             py::arg("device_id")  = 0,
             py::arg("client_id")  = 0,
             py::arg("pool_size")  = 4,
             R"(
Connect to a faststream data server and stream chunks directly to GPU.

Args:
    host        : server IP address (e.g. "127.0.0.1")
    port        : server port       (e.g. 8080)
    chunk_size  : bytes per chunk   (must match server, default 1MB)
    device_id   : CUDA device index (default 0)
    client_id   : logical client ID for multi-client setups (default 0)
    pool_size   : number of pinned buffers to pre-allocate (default 4)

Example:
    stream = faststream.NetworkGPUStream("127.0.0.1", 8080)
    for batch in stream:
        loss = model(batch.float() / 255.0)
        loss.backward()
             )")

        // iterator protocol
        .def("__iter__", &NetworkGPUStream::iter,
             py::return_value_policy::reference)

        .def("__next__", &NetworkGPUStream::next,
             R"(
Returns the next chunk as a torch.Tensor on the GPU.
Raises StopIteration when the server has sent all chunks.
             )")

        // stats
        .def("get_stats", &NetworkGPUStream::get_stats,
             R"(
Returns a dict with benchmark stats:
    buffers_processed : int
    throughput_GBs    : float
    avg_memcpy_ms     : float
             )");
}