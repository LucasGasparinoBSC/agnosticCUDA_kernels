import numpy as np

# Function to form the cyclic tridiagonal matrix
def cyclic_tridiagonal_matrix(n):
    # Diagonal = 4
    # A[i][i+1] = 1
    # A[i][i-1] = 1
    # A[0][n-1] = 1
    # A[n-1][0] = 1
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        A[i][i] = 4
        A[i][(i + 1) % n] = 1
        A[i][(i - 1) % n] = 1
    return A

# Function to form A = ai+bj
def form_matrix_a(n, a, b):
    A = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            A[i][j] = a[i] + b[j]
        A[i][i] += 2 # Add 2 to diagonal
    return A

# Test 1

## Form A[4][4]
A = cyclic_tridiagonal_matrix(4)

## b[4] = {1,2,3,4}
rhs = np.array([1, 2, 3, 4], dtype=float)

## Solve
x_sol = np.linalg.solve(A, rhs)

## Print the solution
print("Solution x_sol:")
print(x_sol)

# Test 2

## a = {2,2,2,2}
a = np.array([2, 2, 2, 2], dtype=float)

## b = {1,1,1,1}
b = np.array([1, 1, 1, 1], dtype=float)

## Form A
A = form_matrix_a(4, a, b)

## Initial guess
x0 = np.zeros(4, dtype=float)
x0[0] = 1

## Solve
x_sol = np.linalg.solve(A, rhs)

## Print the solution
print("Solution x_sol:")
print(x_sol)
