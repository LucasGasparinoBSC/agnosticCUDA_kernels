import numpy as np

mu = 10.0

# Matrix A[2][2]
A = np.array([[2.0, -1.0],
              [-1.0, 2.0]])
A = A*mu

print("Matrix A:")
print(A)
print("")

b = np.array([1.0, 1.0])
b[0] = 1.0+mu
b[1] = 1.0+2*mu
print("Vector b:")
print(b)
print("")

phi = np.linalg.solve(A, b)
print("Solution phi:")
print(phi)