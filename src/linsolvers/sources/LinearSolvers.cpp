#include "LinearSolvers.h"

// Empty constructor
LinearSolvers::LinearSolvers() : arrSize(0), maxIters(0), iter(0), tol(0.0f),
                                 x_sol(nullptr), d_x_sol(nullptr),
                                 x0(nullptr), d_x0(nullptr),
                                 r0(nullptr), d_r0(nullptr),
                                 p0(nullptr), d_p0(nullptr),
                                 rk(nullptr), d_rk(nullptr),
                                 zk(nullptr), d_zk(nullptr),
                                 Ax(nullptr), d_Ax(nullptr),
                                 b(nullptr), d_b(nullptr),
                                 res0(nullptr), d_res0(nullptr),
                                 resk(nullptr), d_resk(nullptr),
                                 alpha(nullptr), d_alpha(nullptr),
                                 beta(nullptr), d_beta(nullptr)
{}

// Param constructor
LinearSolvers::LinearSolvers(uint32_t arrSize, uint32_t maxIters, float tol) : arrSize(arrSize), maxIters(maxIters), iter(0), tol(tol) {
    PUSH_RANGE("LinearSolvers::constructor -> host", 1);
    // Allocate host memory using calloc (ensures init to 0)
    x_sol = (float*)calloc(arrSize, sizeof(float));
    x0 = (float*)calloc(arrSize, sizeof(float));
    r0 = (float*)calloc(arrSize, sizeof(float));
    p0 = (float*)calloc(arrSize, sizeof(float));
    rk = (float*)calloc(arrSize, sizeof(float));
    zk = (float*)calloc(arrSize, sizeof(float));
    Ax = (float*)calloc(arrSize, sizeof(float));
    b = (float*)calloc(arrSize, sizeof(float));
    res0 = (float *)calloc(1, sizeof(float));
    resk = (float *)calloc(1, sizeof(float));
    alpha = (float*)calloc(1, sizeof(float));
    beta = (float *)calloc(1, sizeof(float));
    aux = (float *)calloc(1, sizeof(float));
    POP_RANGE

    // Allocate device arrays
    PUSH_RANGE("LinearSolvers::constructor -> device", 1);
    CUDA_CHECK(cudaMalloc(&d_x_sol, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x0, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r0, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p0, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rk, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zk, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Ax, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res0, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_resk, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alpha, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_aux, 1 * sizeof(float)));
    POP_RANGE

    flag_planned = true;
    float totalMem = static_cast<float>(arrSize * sizeof(float) * 8) / 1024.0f / 1024.0f; // in MB

    std::cout << "LinearSolvers: solvers initialized!" << std::endl;
    std::cout << "--| Using " << totalMem << " MB of memory on both host and device..." << std::endl;
}

// Destructor
LinearSolvers::~LinearSolvers()
{
    // Free host memory
    PUSH_RANGE("LinearSolvers::destructor -> host", 1);
    if (x_sol) free(x_sol);
    if (x0)    free(x0);
    if (r0)    free(r0);
    if (p0)    free(p0);
    if (rk)    free(rk);
    if (zk)    free(zk);
    if (Ax)    free(Ax);
    if (b)     free(b);
    if (res0) free(res0);
    if (resk) free(resk);
    if (alpha) free(alpha);
    if (beta) free(beta);
    if (aux) free(aux);
    POP_RANGE

    PUSH_RANGE("LinearSolvers::destructor -> device", 1);
    CUDA_CHECK(cudaFree(d_x_sol));
    CUDA_CHECK(cudaFree(d_x0));
    CUDA_CHECK(cudaFree(d_r0));
    CUDA_CHECK(cudaFree(d_p0));
    CUDA_CHECK(cudaFree(d_rk));
    CUDA_CHECK(cudaFree(d_zk));
    CUDA_CHECK(cudaFree(d_Ax));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_res0));
    CUDA_CHECK(cudaFree(d_resk));
    CUDA_CHECK(cudaFree(d_alpha));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_aux));
    POP_RANGE

    flag_planned = false;
    flag_setup = false;
}

// Solver plan
void LinearSolvers::plan(uint32_t arrSize, uint32_t maxIters, float tol)
{
    this->arrSize = arrSize;
    this->maxIters = maxIters;
    this->tol = tol;

    PUSH_RANGE("LinearSolvers::plan -> host", 1);
    // Allocate host memory using calloc (ensures init to 0)
    x_sol = (float *)calloc(arrSize, sizeof(float));
    x0 = (float *)calloc(arrSize, sizeof(float));
    r0 = (float *)calloc(arrSize, sizeof(float));
    p0 = (float *)calloc(arrSize, sizeof(float));
    rk = (float *)calloc(arrSize, sizeof(float));
    zk = (float *)calloc(arrSize, sizeof(float));
    Ax = (float *)calloc(arrSize, sizeof(float));
    b = (float *)calloc(arrSize, sizeof(float));
    res0 = (float *)calloc(1, sizeof(float));
    resk = (float *)calloc(1, sizeof(float));
    alpha = (float*)calloc(1, sizeof(float));
    beta = (float*)calloc(1, sizeof(float));
    aux = (float*)calloc(1, sizeof(float));
    POP_RANGE

    // Allocate device arrays
    PUSH_RANGE("LinearSolvers::plan -> device", 1);
    CUDA_CHECK(cudaMalloc(&d_x_sol, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x0, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_r0, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p0, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rk, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_zk, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Ax, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, arrSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_res0, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_resk, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alpha, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, 1 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_aux, 1 * sizeof(float)));
    POP_RANGE

    flag_planned = true;
    float totalMem = static_cast<float>(arrSize * sizeof(float) * 8) / 1024.0f / 1024.0f; // in MB

    std::cout << "LinearSolvers: solvers initialized!" << std::endl;
    std::cout << "--| Using " << totalMem << " MB of memory on both host and device..." << std::endl;
}

void LinearSolvers::setup(float* inicond, float* rhs) {
    // Setup host
    PUSH_RANGE("LinearSolvers::setup -> host", 1);
    x0 = inicond;
    b = rhs;
    POP_RANGE

    // Setup device
    PUSH_RANGE("LinearSolvers::setup -> device", 1);
    CUDA_CHECK(cudaMemcpy(d_x0, x0, arrSize * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, b, arrSize * sizeof(float), cudaMemcpyHostToDevice));
    POP_RANGE

    flag_setup = true;
}

void LinearSolvers::printArray(float* arr) const {
    printf("Array values:\n");
    for (uint32_t i = 0; i < arrSize; i++) {
        printf("A[%d] = %f\n", i, arr[i]);
    }
    printf("\n\n");
}

void LinearSolvers::ConjugateGradient(const MatVecOp& MatVec) {
    if (flag_planned != true || flag_setup != true) {
        std::cerr << "Error: Solver not properly initialized." << std::endl;
        exit(EXIT_FAILURE);
    }

    uint32_t numThreads = 0;
    uint32_t numBlocks = 0;
    dim3 grid;
    dim3 block;

    PUSH_RANGE("LinearSolvers::ConjugateGradient", 2);

    // Compute r0 = Ax0
    PUSH_RANGE("LinearSolvers::ConjugateGradient -> compute A*x0", 1);
    MatVec(d_x0, d_r0);
    POP_RANGE

    // r0 = b - Ax0
    numThreads = 256;
    numBlocks = (arrSize + numThreads - 1) / numThreads;
    numBlocks = std::min((int)numBlocks, 10240);
    grid = dim3(numBlocks, 1, 1);
    block = dim3(numThreads, 1, 1);
    PUSH_RANGE("LinearSolvers::ConjugateGradient -> gpu_SAXPY(b,r0,-1)", 1);
    launchKernel(gpu_SAXPY, grid, block, d_b, d_r0, -1.0f, arrSize); // r0 = b - r0
    POP_RANGE

    // p0, rk, zk = r0
    PUSH_RANGE("LinearSolvers::ConjugateGradient -> p0,rk,zk", 1);
    launchKernel(gpu_copyArray, grid, block, d_r0, d_p0, arrSize);
    launchKernel(gpu_copyArray, grid, block, d_r0, d_rk, arrSize);
    launchKernel(gpu_copyArray, grid, block, d_r0, d_zk, arrSize);
    POP_RANGE

    // Initial residual res0 = sqrt(r0.r0)
    PUSH_RANGE("LinearSolvers::ConjugateGradient -> sqrt(dot(r0,r0))", 1);
    cudaMemset(d_res0, 0, 1 * sizeof(float));
    launchKernel(gpu_dot, grid, block, d_r0, d_r0, d_res0, arrSize);
    launchKernel(gpu_copyArray, dim3(1,1,1), block, d_res0, d_alpha, 1); // Store alpha = r0.r0
    launchKernel(gpu_sqrt, dim3(1,1,1), block, d_res0, 1);               // res0 = sqrt(r0.r0)
    POP_RANGE

    cudaMemcpy(res0, d_res0, 1 * sizeof(float), cudaMemcpyDeviceToHost);
    printf("Initial residual: %e\n", res0[0]);

    // Iterate
    PUSH_RANGE("LinearSolvers::ConjugateGradient -> iterations", 3);
    for (iter = 0; iter < maxIters; iter++) {
        PUSH_RANGE("LinearSolvers::ConjugateGradient -> iteration", iter);

        //Compute alpha = p.p/p.Ap:
        PUSH_RANGE("LinearSolvers::ConjugateGradient -> alpha", 1);
        MatVec(d_p0, d_Ax); // Ax = A*p
        //launchKernel(gpu_copyArray, grid, block, d_p0, d_Ax, arrSize); // For now Ax = I*p
        cudaMemset(d_resk, 0, 1 * sizeof(float));
        launchKernel(gpu_dot, grid, block, d_p0, d_Ax, d_resk, arrSize); // resk = p.Ap
        launchKernel(gpu_invert, dim3(1,1,1), block, d_resk, 1);
        launchKernel(gpu_multiply, dim3(1,1,1), block, d_resk, d_alpha, 1);
        cudaMemcpy(alpha, d_alpha, 1 * sizeof(float), cudaMemcpyDeviceToHost);
        POP_RANGE
        printf("Iter %d, alpha = %e\n", iter, alpha[0]);


        // Update x and rk
        PUSH_RANGE("LinearSolvers::ConjugateGradient -> update x and rk", 1);
        launchKernel(gpu_copyArray, grid, block, d_rk, d_zk, arrSize); // Store old residual into zk
        launchKernel(gpu_SAXPY, grid, block, d_p0, d_x0, alpha[0], arrSize); // x = x + alpha*p
        launchKernel(gpu_SAXPY, grid, block, d_zk, d_rk, -alpha[0], arrSize); // rk = rk - alpha*zk
        POP_RANGE

        // Update resk = rk.rk
        PUSH_RANGE("LinearSolvers::ConjugateGradient -> update resk", 1);
        launchKernel(gpu_dot, grid, block, d_rk, d_rk, d_resk, arrSize); // resk = rk.rk
        launchKernel(gpu_copyArray, dim3(1,1,1), block, d_resk, d_aux, 1); // Copy to aux for convergence check
        POP_RANGE

        // Check convergence
        launchKernel(gpu_sqrt, dim3(1,1,1), block, d_aux, 1);
        cudaMemcpy(aux, d_aux, 1 * sizeof(float), cudaMemcpyDeviceToHost);
        if (aux[0] < tol*res0[0]) {
            printf("Solver converged in %d iterations, residual = %e\n", iter+1, aux[0]);
            POP_RANGE
            break;
        }

        // Compute beta = rk.rk/zk.zk
        PUSH_RANGE("LinearSolvers::ConjugateGradient -> beta", 1);
        launchKernel(gpu_dot, grid, block, d_zk, d_zk, d_beta, arrSize); // beta = zk.zk
        launchKernel(gpu_invert, dim3(1,1,1), block, d_beta, 1); // beta = 1 / beta
        launchKernel(gpu_multiply, dim3(1,1,1), block, d_resk, d_beta, 1); // beta = rk.rk/zk.zk
        cudaMemcpy(beta, d_beta, 1 * sizeof(float), cudaMemcpyDeviceToHost);
        POP_RANGE
        printf("Iter %d, beta = %e\n", iter, beta[0]);

        // Update p0 = rk + beta*p0
        PUSH_RANGE("LinearSolvers::ConjugateGradient -> update p0", 1);
        launchKernel(gpu_copyArray, grid, block, d_rk, d_p0, arrSize); // p0 = rk
        launchKernel(gpu_SAXPY, grid, block, d_p0, d_zk, beta[0], arrSize); // p0 = p0 + beta*zk
        POP_RANGE

        POP_RANGE
    }
    POP_RANGE

    // EoF
    POP_RANGE
}