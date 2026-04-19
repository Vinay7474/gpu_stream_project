#pragma once

#include <cstddef>

// Represents one pinned memory buffer used in the pipeline
struct Buffer
{
    char* data;     // pointer to pinned host memory
    size_t size;    // buffer size (bytes)

    Buffer() : data(nullptr), size(0) {}
};
