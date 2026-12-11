#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// CUDA error checking

inline void checkCuda(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error(
            std::string("CUDA error: ") +
            cudaGetErrorString(status)
        );
    }
}

// Vector view

template <typename T>
struct VectorView
{
    T* data;
    std::size_t size;

    __host__ __device__
    T& operator[](std::size_t index) const
    {
        return data[index];
    }
};

// Vector

template <typename T>
class Vector
{
private:

    T* data_ = nullptr;
    std::size_t size_ = 0;

public:

    explicit Vector(std::size_t size)
        : size_(size)
    {
        if (size_ > 0)
        {
            checkCuda(cudaMalloc(
                reinterpret_cast<void**>(&data_),
                size_ * sizeof(T)
            ));
        }
    }

    ~Vector()
    {
        if (data_ != nullptr)
        {
            cudaFree(data_);
        }
    }

    // Disable copying

    Vector(const Vector&) = delete;

    Vector& operator=(const Vector&) = delete;

    // Move constructor

    Vector(Vector&& other) noexcept
        : data_(other.data_),
          size_(other.size_)
    {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    // Move assignment

    Vector& operator=(Vector&& other) noexcept
    {
        if (this != &other)
        {
            if (data_ != nullptr)
            {
                cudaFree(data_);
            }

            data_ = other.data_;
            size_ = other.size_;

            other.data_ = nullptr;
            other.size_ = 0;
        }

        return *this;
    }

    // Vector size

    std::size_t size() const
    {
        return size_;
    }

    // Device pointer

    T* data()
    {
        return data_;
    }

    const T* data() const
    {
        return data_;
    }

    // Vector view

    VectorView<T> view()
    {
        return {data_, size_};
    }

    VectorView<const T> view() const
    {
        return {data_, size_};
    }

    // Copy from CPU to GPU

    void copyFromHost(const std::vector<T>& host)
    {
        if (host.size() != size_)
        {
            throw std::invalid_argument(
                "Vector size mismatch"
            );
        }

        if (size_ == 0)
        {
            return;
        }

        checkCuda(cudaMemcpy(
            data_,
            host.data(),
            size_ * sizeof(T),
            cudaMemcpyHostToDevice
        ));
    }

    // Copy from GPU to CPU

    std::vector<T> copyToHost() const
    {
        std::vector<T> host(size_);

        if (size_ > 0)
        {
            checkCuda(cudaMemcpy(
                host.data(),
                data_,
                size_ * sizeof(T),
                cudaMemcpyDeviceToHost
            ));
        }

        return host;
    }
};
// Reduction without register broadcasting

__global__ void kernel_vecred_nobr(
    VectorView<const float> vector,
    float* result
)
{
    extern __shared__ float shared[];

    const unsigned int tid = threadIdx.x;

    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) *
        blockDim.x * 2 + tid;

    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) *
        blockDim.x * 2;

    float sum = 0.0f;

    // Accumulate elements in registers

    for (std::size_t i = index;
         i < vector.size;
         i += stride)
    {
        sum += vector[i];

        if (i + blockDim.x < vector.size)
        {
            sum += vector[i + blockDim.x];
        }
    }

    // Store partial sums in shared memory

    shared[tid] = sum;

    __syncthreads();

    // Parallel block reduction

    for (unsigned int offset = blockDim.x / 2;
         offset > 0;
         offset >>= 1)
    {
        if (tid < offset)
        {
            shared[tid] += shared[tid + offset];
        }

        __syncthreads();
    }

    // Accumulate the block result

    if (tid == 0)
    {
        atomicAdd(result, shared[0]);
    }
}

// Warp-level reduction

__device__ __forceinline__
float warpReduceSum(float sum)
{
    for (int offset = warpSize / 2;
         offset > 0;
         offset >>= 1)
    {
        sum += __shfl_down_sync(
            0xffffffff,
            sum,
            offset
        );
    }

    return sum;
}

// Reduction with register broadcasting

__global__ void kernel_vecred_br(
    VectorView<const float> vector,
    float* result
)
{
    extern __shared__ float shared[];

    const unsigned int tid = threadIdx.x;

    const unsigned int lane = tid % warpSize;
    const unsigned int warp = tid / warpSize;

    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) *
        blockDim.x * 2 + tid;

    const std::size_t stride =
        static_cast<std::size_t>(gridDim.x) *
        blockDim.x * 2;

    float sum = 0.0f;

    // Accumulate elements in registers

    for (std::size_t i = index;
         i < vector.size;
         i += stride)
    {
        sum += vector[i];

        if (i + blockDim.x < vector.size)
        {
            sum += vector[i + blockDim.x];
        }
    }

    // Reduce within each warp

    sum = warpReduceSum(sum);

    // Store partial warp sums

    if (lane == 0)
    {
        shared[warp] = sum;
    }

    __syncthreads();

    // Reduce partial sums in the first warp

    if (warp == 0)
    {
        const unsigned int warpCount =
            blockDim.x / warpSize;

        sum = (lane < warpCount)
            ? shared[lane]
            : 0.0f;

        sum = warpReduceSum(sum);

        // Accumulate the block result

        if (lane == 0)
        {
            atomicAdd(result, sum);
        }
    }
}

// Reduction configuration

constexpr unsigned int REDUCTION_BLOCK_SIZE = 256;
constexpr unsigned int REDUCTION_MAX_BLOCKS = 1024;
constexpr unsigned int REDUCTION_WARP_SIZE = 32;

// Calculate grid size

inline unsigned int reductionGridSize(std::size_t n)
{
    const std::size_t elementsPerBlock =
        REDUCTION_BLOCK_SIZE * 2;

    std::size_t blocks =
        n / elementsPerBlock +
        (n % elementsPerBlock != 0);

    if (blocks == 0)
    {
        blocks = 1;
    }

    if (blocks > REDUCTION_MAX_BLOCKS)
    {
        blocks = REDUCTION_MAX_BLOCKS;
    }

    return static_cast<unsigned int>(blocks);
}

// Launch reduction without broadcasting

inline void launch_vecred_nobr(
    VectorView<const float> vector,
    float* result,
    cudaStream_t stream = nullptr
)
{
    const unsigned int blocks =
        reductionGridSize(vector.size);

    const std::size_t sharedBytes =
        REDUCTION_BLOCK_SIZE * sizeof(float);

    kernel_vecred_nobr<<<
        blocks,
        REDUCTION_BLOCK_SIZE,
        sharedBytes,
        stream
    >>>(vector, result);

    checkCuda(cudaGetLastError());
}

// Launch reduction with broadcasting

inline void launch_vecred_br(
    VectorView<const float> vector,
    float* result,
    cudaStream_t stream = nullptr
)
{
    const unsigned int blocks =
        reductionGridSize(vector.size);

    const std::size_t sharedBytes =
        (REDUCTION_BLOCK_SIZE / REDUCTION_WARP_SIZE)
        * sizeof(float);

    kernel_vecred_br<<<
        blocks,
        REDUCTION_BLOCK_SIZE,
        sharedBytes,
        stream
    >>>(vector, result);

    checkCuda(cudaGetLastError());
}

// Reduction without broadcasting

inline float vecred_nobr(const Vector<float>& vector)
{
    Vector<float> result(1);

    checkCuda(cudaMemset(
        result.data(),
        0,
        sizeof(float)
    ));

    launch_vecred_nobr(
        vector.view(),
        result.data()
    );

    checkCuda(cudaDeviceSynchronize());

    return result.copyToHost()[0];
}

// Reduction with broadcasting

inline float vecred_br(const Vector<float>& vector)
{
    Vector<float> result(1);

    checkCuda(cudaMemset(
        result.data(),
        0,
        sizeof(float)
    ));

    launch_vecred_br(
        vector.view(),
        result.data()
    );

    checkCuda(cudaDeviceSynchronize());

    return result.copyToHost()[0];
}