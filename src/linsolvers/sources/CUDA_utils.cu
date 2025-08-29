#include "CUDA_utils.cuh"

__global__ void gpu_pow(float *x, uint32_t pow, uint32_t N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        x[idx] = std::pow(x[idx], pow);
        idx += blockDim.x * gridDim.x;
    }
}

__global__ void gpu_sqrt(float *x, uint32_t N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        x[idx] = std::sqrt(x[idx]);
        idx += blockDim.x * gridDim.x;
    }
}

__global__ void gpu_invert(float *x, uint32_t N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        x[idx] = 1.0f / x[idx];
        idx += blockDim.x * gridDim.x;
    }
}

__global__ void gpu_SAXPY(const float* x, float* y, const float a, const int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        y[idx] += a * x[idx];
        idx += blockDim.x * gridDim.x;
    }
}

__global__ void gpu_copyArray(const float* src, float* dst, const int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        dst[idx] = src[idx];
        idx += blockDim.x * gridDim.x;
    }
}

__global__ void gpu_scaleArray(const float a, float* x, const int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        x[idx] *= a;
        idx += blockDim.x * gridDim.x;
    }
}

__global__ void gpu_dot(float *a, float *b, float *res, uint32_t N) {
    // Global idx
    uint32_t gIdx = blockIdx.x * blockDim.x + threadIdx.x;

    // Local idx
    uint32_t tIdx = threadIdx.x;

    // Shared memory buffer
    __shared__ float cache[TILE_SIZE];

    // Fill the cache
    double tmp = static_cast<double>(0);
    while (gIdx < N) {
        tmp += static_cast<double>(a[gIdx] * b[gIdx]);
        gIdx += blockDim.x * gridDim.x;
    }

    cache[tIdx] = tmp;
    __syncthreads();

    uint32_t i = blockDim.x / 2;
    while (i != 0) {
        if (tIdx < i) {
            cache[tIdx] += cache[tIdx + i];
        }
        i /= 2;
        __syncthreads();
    }

    // Atomic Add into result
    if (tIdx == 0) {
        atomicAdd(res, cache[0]);
    }
}

__global__ void gpu_multiply(float *x, float *y, uint32_t N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    while (idx < N) {
        y[idx] *= x[idx];
        idx += blockDim.x * gridDim.x;
    }
}