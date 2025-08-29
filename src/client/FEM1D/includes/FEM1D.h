#ifndef FEM1D_H
#define FEM1D_H

#pragma once

#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <iostream>

#include "LinearSolvers.h"

class Bar1D
{
    private:
        int elemID;
        int nodes[2];
        const int nodesPerElem = 2;
        const int numGaussPoints = 2;
        const int gpPerElem = 2;
        float x0;
        float x1;
        const float xgp0 = static_cast<float>(-1) / std::sqrt(static_cast<float>(3));
        const float xgp1 = static_cast<float>(1) / std::sqrt(static_cast<float>(3));
        const float wgp0 = static_cast<float>(1);
        const float wgp1 = static_cast<float>(1);
        const float wgp[2] = { wgp0, wgp1 };
        float elemLength;
        float Je;
        float invJe;
        float Ngp[2][2];
        float dNgp[2][2];

        void compute_Jacobian() {
            elemLength = x1 - x0;
            Je = elemLength / 2.0f;
            invJe = 1.0f / Je;
        }

        void compute_Ngp() {
            // Rows are inode, cols are igaus
            Ngp[0][0] = 0.5f * (1.0f - xgp0);
            Ngp[0][1] = 0.5f * (1.0f - xgp1);
            Ngp[1][0] = 0.5f * (1.0f + xgp0);
            Ngp[1][1] = 0.5f * (1.0f + xgp1);
        }

        void compute_dNgp() {
            // Rows are inode, cols are igaus
            dNgp[0][0] = -0.5f;
            dNgp[0][1] = -0.5f;
            dNgp[1][0] = 0.5f;
            dNgp[1][1] = 0.5f;
        }

    public:
        Bar1D() {
            elemID = -1;
            nodes[0] = -1;
            nodes[1] = -1;
        }

        Bar1D(int eid, int n0, int n1, float x0, float x1) {
            elemID = eid;
            nodes[0] = n0;
            nodes[1] = n1;
            this->x0 = x0;
            this->x1 = x1;
            compute_Jacobian();
            compute_Ngp();
            compute_dNgp();
        }

        ~Bar1D() {
        }

        int getElemID() const {
            return elemID;
        }

        int getNodesPerElem() const {
            return nodesPerElem;
        }

        int* getNodes() {
            return nodes;
        }

        float* getCoords() {
            static float coords[2];
            coords[0] = x0;
            coords[1] = x1;
            return coords;
        }

        float getElemLength() const {
            return elemLength;
        }

        float getJacobian() const {
            return Je;
        }

        float getInvJacobian() const {
            return invJe;
        }

        float* getShapeFcns() {
            return &Ngp[0][0];
        }

        float* getShapeDerivs() {
            return &dNgp[0][0];
        }

        void setElement(int eid, int n0, int n1, float x0, float x1)
        {
            elemID = eid;
            nodes[0] = n0;
            nodes[1] = n1;
            this->x0 = x0;
            this->x1 = x1;
            compute_Jacobian();
            compute_Ngp();
            compute_dNgp();
        }

        void elementLaplacian(float mu_e, float *phi_e, float *Lapl_e);

        void print() const {
            printf("Element ID: %d\n", elemID);
            printf("Nodes: %d, %d\n", nodes[0], nodes[1]);
            printf("Coordinates: %f, %f\n", x0, x1);
            printf("Element Length: %f\n", elemLength);
            printf("Jacobian: %f\n", Je);
            printf("Inverse Jacobian: %f\n", invJe);
        }
};

class FEM1D
{
    private:
        int numElements;
        int numPoints;
        int numWorkingPoints;
        float xLeft;
        float xRight;
        float bcDirLeft;
        float bcDirRight;
        float domLength;
        float mu;
        float *sourceTerm;
        float *rhs;
        float *phi;
        Bar1D* elementList;

        void setElements() {
            float dx = domLength / static_cast<float>(numElements);
            for (int i = 0; i < numElements; ++i) {
                float x0 = xLeft + i * dx;
                float x1 = xLeft + (i + 1) * dx;
                elementList[i].setElement(i, i, i + 1, x0, x1);
            }
        }

        void setSource() {
            for (int i = 0; i < numPoints; ++i) {
                sourceTerm[i] = 1.0f;
            }
        }

        void setRHS() {
            for (int ipoin = 0; ipoin < numPoints; ipoin++) {
                rhs[ipoin] = sourceTerm[ipoin];
            }
            rhs[1] -= (-mu * bcDirLeft) / elementList[0].getElemLength();
            rhs[numPoints-2] -= (-mu * bcDirRight) / elementList[numElements-1].getElemLength();
        }

    public:
        FEM1D() {
            numElements = -1;
            numPoints = -1;
            xLeft = 0.0f;
            xRight = 0.0f;
            bcDirLeft = 0.0f;
            bcDirRight = 0.0f;
            sourceTerm = nullptr;
            elementList = nullptr;
        }

        FEM1D(int ne, float xL, float xR, float bcL, float bcR, float mu) {
            numElements = ne;
            numPoints = ne + 1;
            numWorkingPoints = numPoints - 2;
            xLeft = xL;
            xRight = xR;
            bcDirLeft = bcL;
            bcDirRight = bcR;
            domLength = xRight - xLeft;
            this->mu = mu;
            sourceTerm = new float[numPoints];
            elementList = new Bar1D[numElements];
            rhs = (float*)calloc(numPoints, sizeof(float));
            phi = (float*)calloc(numPoints, sizeof(float));
            phi[0] = bcDirLeft;
            phi[numPoints-1] = bcDirRight;

            setElements();
            setSource();
            setRHS();
        }

        ~FEM1D() {
            delete[] sourceTerm;
            delete[] elementList;
        }

        int getNumElements() const {
            return numElements;
        }

        int getNumPoints() const {
            return numPoints;
        }

        int getNumWorkingPoints() const {
            return numWorkingPoints;
        }

        float* getRHS() const {
            return rhs;
        }

        float* getPhi() const {
            return phi;
        }

        void setPhi(float* data) {
            for (int i = 0; i < numPoints; ++i) {
                phi[i] = data[i];
            }
            phi[0] = bcDirLeft;
            phi[numPoints-1] = bcDirRight;
        }

        void applyBC(float* x_inout) {
            x_inout[0] = bcDirLeft;
            x_inout[numPoints - 1] = bcDirRight;
        }

        void applyBC_residual(float* r_inout) {
            std::cout << "Applying boundary conditions to residual...\n";
            r_inout[0] = static_cast<float>(0);
            r_inout[numPoints-1] = static_cast<float>(0);
        }

        void computeLaplacian(const float *phi_g, float *Lapl_g);

        void solveSystem();

        void printElements() const {
            for (int i = 0; i < numElements; ++i) {
                elementList[i].print();
            }
        }

        void printRHS() const {
            for (int i = 0; i < numPoints; ++i) {
                printf("RHS[%d]: %f\n", i, rhs[i]);
            }
        }

        void printPhi() const {
            for (int i = 0; i < numPoints; ++i) {
                printf("Phi[%d]: %f\n", i, phi[i]);
            }
        }
};

#endif