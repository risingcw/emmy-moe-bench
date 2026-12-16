// Parallel permanent-residency counts for every prefix of an expert order.
// Temporal slot hits still require chronological replay in the C reference.
#include "pager.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
struct DeviceBuffer {
    T *ptr = nullptr;
    explicit DeviceBuffer(size_t n) { check(cudaMalloc(&ptr, n * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

__global__ void histogram(const uint16_t *positions, size_t count, unsigned *totals) {
    __shared__ unsigned local[MAX_EXPERTS];
    const unsigned i = threadIdx.x;
    local[i] = 0;
    __syncthreads();
    for (size_t j = blockIdx.x * blockDim.x + i; j < count; j += gridDim.x * blockDim.x)
        atomicAdd(&local[positions[j]], 1u);
    __syncthreads();
    if (local[i])
        atomicAdd(&totals[i], local[i]);
}

__global__ void inclusive_scan(unsigned *totals) {
    __shared__ unsigned counts[MAX_EXPERTS];
    const unsigned i = threadIdx.x;
    counts[i] = totals[i];
    __syncthreads();
    for (unsigned stride = 1; stride < MAX_EXPERTS; stride <<= 1) {
        const unsigned add = i >= stride ? counts[i - stride] : 0u;
        __syncthreads();
        counts[i] += add;
        __syncthreads();
    }
    totals[i] = counts[i];
}
} // namespace

std::vector<uint64_t> gpu_coverage(const std::vector<uint16_t>& positions, unsigned n) {
    if (!n || n > MAX_EXPERTS || positions.empty() || positions.size() > (1u << 24) ||
        *std::max_element(positions.begin(), positions.end()) >= n)
        throw std::invalid_argument("invalid physical positions");
    DeviceBuffer<uint16_t> input(positions.size());
    DeviceBuffer<unsigned> sums(MAX_EXPERTS);
    check(cudaMemcpy(input.ptr, positions.data(), positions.size() * sizeof(uint16_t),
                     cudaMemcpyHostToDevice));
    check(cudaMemset(sums.ptr, 0, MAX_EXPERTS * sizeof(unsigned)));
    const auto blocks = std::min<size_t>(1024, (positions.size()+MAX_EXPERTS-1)/MAX_EXPERTS);
    histogram<<<blocks, MAX_EXPERTS>>>(input.ptr, positions.size(), sums.ptr);
    check(cudaGetLastError());
    inclusive_scan<<<1, MAX_EXPERTS>>>(sums.ptr);
    check(cudaGetLastError());
    std::vector<unsigned> raw(n);
    check(cudaMemcpy(raw.data(), sums.ptr, n * sizeof(unsigned), cudaMemcpyDeviceToHost));
    std::vector<uint64_t> prefix{0};
    prefix.insert(prefix.end(), raw.begin(), raw.end());
    return prefix;
}
