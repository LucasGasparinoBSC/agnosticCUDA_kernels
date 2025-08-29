#include "FEM1D.h"

int main() {
    int nE = 3;
    float xL = 0.0f;
    float xR = 3.0f;
    float mu = 10.0f;
    float bcL = 1.0f;
    float bcR = 2.0f;
    FEM1D femobj(nE, xL, xR, bcL, bcR, mu);
    femobj.printElements();
    femobj.printRHS();
    femobj.printPhi();

    femobj.solveSystem();
    return 0;
}