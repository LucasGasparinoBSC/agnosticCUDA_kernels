#include "test_kernels.cuh"

int main() {

    // Create a dummy identity matrix
    uint32_t nrows = 40000;
    float* hMat = (float*)calloc(nrows * nrows, sizeof(float));
    for (uint32_t i = 0; i < nrows; i++) {
        hMat[i * nrows + i] = 1.0f;
    }

    // Allocate device memory
    float* dMat;
    cudaMalloc(&dMat, nrows * nrows * sizeof(float));
    cudaMemcpy(dMat, hMat, nrows * nrows * sizeof(float), cudaMemcpyHostToDevice);

    // Create an xinit and rhs
    float* xinit = (float*)calloc(nrows, sizeof(float));
    float* rhs = (float*)calloc(nrows, sizeof(float));
    for (uint32_t i = 0; i < nrows; i++) {
        xinit[i] = 1.0f;
        rhs[i] = 2.0f;
    }

    // Instantiate the solver
    LinearSolvers solver(nrows, 10, 1e-2);
    solver.setup(xinit, rhs);

    // Run the solver
    runSolver(nrows, dMat, solver);

    return 0;
}