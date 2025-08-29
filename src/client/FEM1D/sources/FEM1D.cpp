#include "FEM1D.h"

void Bar1D::elementLaplacian(float mu_e, float* phi_e, float* Lapl_e) {
    float gpcar[nodesPerElem];
    for (int igaus = 0; igaus < numGaussPoints; igaus++) {
        for (int inode = 0; inode < nodesPerElem; inode++) {
            gpcar[inode] = invJe * dNgp[inode][igaus];
        }
        for (int inode = 0; inode < nodesPerElem; inode++) {
            float tmp = 0.0f;
            for (int jnode = 0; jnode < nodesPerElem; jnode++) {
                tmp += gpcar[jnode] * phi_e[jnode];
            }
            Lapl_e[inode] += wgp[igaus] * Je * gpcar[inode] * mu_e * tmp;
        }
    }
}

void FEM1D::computeLaplacian(const float* phi_g, float* Lapl_g) {
    std::cout << "Computing Laplacian...\n";

    for (int i = 0; i < numPoints; ++i) {
        printf("phi_g[%d]: %f\n", i, phi_g[i]);
    }
    // Zero the global Laplacian
    for (int ipoin = 0; ipoin < numPoints; ipoin++) {
        Lapl_g[ipoin] = 0.0f;
    }

    // Create local arrays for elemental ops
    float* phi_e = (float*)calloc(elementList[0].getNodesPerElem(), sizeof(float));
    float* Lapl_e = (float*)calloc(elementList[0].getNodesPerElem(), sizeof(float));

    // Loop over elements
    for (int ielem = 0; ielem < numElements; ielem++) {
        int* elemNodes = elementList[ielem].getNodes();
        for (int inode = 0; inode < elementList[ielem].getNodesPerElem(); inode++) {
            phi_e[inode] = phi_g[elemNodes[inode]];
            Lapl_e[inode] = 0.0f;
        }
        elementList[ielem].elementLaplacian(mu, phi_e, Lapl_e);

        // Assembly
        for (int inode = 0; inode < elementList[ielem].getNodesPerElem(); inode++) {
            int globalIndex = elemNodes[inode];
            Lapl_g[globalIndex] += Lapl_e[inode];
        }
    }

    // Clean up
    free(phi_e);
    free(Lapl_e);
}

void FEM1D::solveSystem() {
    // Define an initial guess
    float* x0 = (float*)calloc(numPoints, sizeof(float));
    for (int i = 0; i < numPoints; ++i) {
        x0[i] = 1.0f; // Initial guess
    }
    x0[0] = 0.0f; // Apply Dirichlet BC at left end
    x0[numPoints - 1] = 0.0f; // Apply Dirichlet BC at right end

    // Call the solver
    float* tmp = LinearSolvers::ConjugateGradient(
        [&](const float* x_in, float* x_out) {
            computeLaplacian(x_in, x_out);
        },
        [&](float* x_inout) {
            applyBC_residual(x_inout);
        },
        100,
        numPoints,
        x0,
        rhs
    );

    for (int i = 0; i < numPoints; ++i) {
        printf("x[%d]: %f\n", i, tmp[i]);
    }

    free(tmp);
}