#ifndef LINEARSOLVERS_H
#define LINEARSOLVERS_H

#pragma once

#include "CUDA_utils.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <iostream>
#include <vector>
#include <functional>


using MatVecOp = std::function<void(const float* x_in, float* x_out)>;
using ModVecOp = std::function<void(float* x_inout)>;

class LinearSolvers
{
    private:
        bool flag_planned = false;
        bool flag_setup = false;
        uint32_t arrSize;
        uint32_t maxIters;
        uint32_t iter;
        float tol;
        // Vectors for the linear solver
        //    Host,   Device
        float *x_sol, *d_x_sol; // Solution
        float *x0,    *d_x0;    // Initial guess
        float *r0,    *d_r0;    // Initial residual
        float *p0,    *d_p0;    // Search dir.
        float *rk,    *d_rk;    // Residual
        float *zk,    *d_zk;    // Preconditioned residual
        float *Ax,    *d_Ax;    // Matrix-vector product
        float *b,     *d_b;     // RHS
        float *res0, *d_res0;   // Initial residual
        float *resk, *d_resk;   // Initial residual
        float *alpha, *d_alpha; // Alpha param
        float *beta, *d_beta;   // Beta param
        float *aux, *d_aux;     // Auxiliary single entry array

    public:
        // Empty constructor
        LinearSolvers();

        // Param constructor
        LinearSolvers(uint32_t arrSize, uint32_t maxIters, float tol);

        // Destructor
        ~LinearSolvers();

        // Solver plan
        void plan(uint32_t arrSize, uint32_t maxIters, float tol);

        // Solver setup
        void setup(float* inicond, float* rhs);

        // Get solution
        float* get_solution() const {return x_sol;}

        // Print array (for debugging)
        void printArray(float* arr) const;

        // Conjugate Gradient
        void ConjugateGradient(const MatVecOp& MatVec);
};

#endif