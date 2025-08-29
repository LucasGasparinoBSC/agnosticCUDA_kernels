#include "test_kernels.cuh"

__global__ void sample_MatVec(float* Mat, const float* vec_in, float* vec_out, uint32_t N) {
    uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    while (row < N) {
        float sum = 0.0f;
        for (uint32_t col = 0; col < N; col++) {
            sum += Mat[row * N + col] * vec_in[col];
        }
        vec_out[row] = sum;
        row += blockDim.x * gridDim.x;
    }
}

void runSolver(uint32_t nrows, float* dMat, LinearSolvers& solver) {
    uint32_t nt = 256;
    uint32_t nb = (nrows + nt - 1) / nt;
    nb = std::min((int)nb, 10240);
    auto MatVec = [=] __host__ (const float* x_in, float* x_out) {
        sample_MatVec<<<nb , nt>>>(dMat, x_in, x_out, nrows);
    };

    solver.ConjugateGradient(MatVec);

}