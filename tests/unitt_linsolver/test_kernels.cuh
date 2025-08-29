#ifndef TEST_KERNELS_H
#define TEST_KERNELS_H

#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <functional>
#include <iostream>
#include "LinearSolvers.h"

__global__ void sample_MatVec(float* Mat, uint32_t N, const float* vec_in, float* vec_out);

void runSolver(uint32_t nrows, float* dMat, LinearSolvers& solver);

#endif