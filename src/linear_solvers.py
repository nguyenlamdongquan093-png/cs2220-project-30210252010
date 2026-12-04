import time
import numpy as np


class LinearSolverSuite:
    """
    Custom Direct & Iterative Linear Solvers for CS 2220 (Workstream A).
    NumPy linalg.solve is used ONLY for independent verification.
    """

    @staticmethod
    def residual_norm(A, x, b):
        return float(np.linalg.norm(A @ x - b, ord=2))

    @staticmethod
    def condition_number(A):
        return float(np.linalg.cond(A, p=2))

    @staticmethod
    def gaussian_elimination_pivoting(A, b):
        t0 = time.perf_counter()
        A = np.array(A, dtype=float, copy=True)
        b = np.array(b, dtype=float, copy=True)
        n = len(b)

        for k in range(n - 1):
            pivot_row = k + np.argmax(np.abs(A[k:, k]))
            if abs(A[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular or nearly singular.")
            if pivot_row != k:
                A[[k, pivot_row]] = A[[pivot_row, k]]
                b[[k, pivot_row]] = b[[pivot_row, k]]

            for i in range(k + 1, n):
                factor = A[i, k] / A[k, k]
                A[i, k:] -= factor * A[k, k:]
                b[i] -= factor * b[k]

        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (b[i] - np.dot(A[i, i + 1:], x[i + 1:])) / A[i, i]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return x, elapsed_ms

    @staticmethod
    def lu_factorization_solve(A, b):
        t0 = time.perf_counter()
        A = np.array(A, dtype=float, copy=True)
        b = np.array(b, dtype=float, copy=True)
        n = len(b)

        L = np.eye(n, dtype=float)
        U = A.copy()
        P = np.eye(n, dtype=float)

        for k in range(n - 1):
            pivot_row = k + np.argmax(np.abs(U[k:, k]))
            if abs(U[pivot_row, k]) < 1e-15:
                raise ValueError("Matrix is singular.")
            if pivot_row != k:
                U[[k, pivot_row], k:] = U[[pivot_row, k], k:]
                P[[k, pivot_row]] = P[[pivot_row, k]]
                if k > 0:
                    L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

            for i in range(k + 1, n):
                L[i, k] = U[i, k] / U[k, k]
                U[i, k:] -= L[i, k] * U[k, k:]

        Pb = P @ b
        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = Pb[i] - np.dot(L[i, :i], y[:i])

        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return x, L, U, P, elapsed_ms

    @staticmethod
    def jacobi(A, b, tol=1e-12, max_iter=5000):
        t0 = time.perf_counter()
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)
        n = len(b)
        x = np.zeros(n, dtype=float)
        D = np.diag(A)
        R = A - np.diagflat(D)
        history = []

        for it in range(1, max_iter + 1):
            x_new = (b - R @ x) / D
            res = float(np.linalg.norm(A @ x_new - b, ord=2))
            history.append(res)
            if res < tol:
                return x_new, it, history, (time.perf_counter() - t0) * 1000.0
            x = x_new

        return x, max_iter, history, (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def gauss_seidel(A, b, tol=1e-12, max_iter=5000):
        return LinearSolverSuite.sor(A, b, omega=1.0, tol=tol, max_iter=max_iter)

    @staticmethod
    def sor(A, b, omega=1.15, tol=1e-12, max_iter=5000):
        t0 = time.perf_counter()
        A = np.array(A, dtype=float)
        b = np.array(b, dtype=float)
        n = len(b)
        x = np.zeros(n, dtype=float)
        history = []

        for it in range(1, max_iter + 1):
            for i in range(n):
                s1 = np.dot(A[i, :i], x[:i])
                s2 = np.dot(A[i, i + 1:], x[i + 1:])
                x_gs = (b[i] - s1 - s2) / A[i, i]
                x[i] = (1.0 - omega) * x[i] + omega * x_gs

            res = float(np.linalg.norm(A @ x - b, ord=2))
            history.append(res)
            if res < tol:
                return x, it, history, (time.perf_counter() - t0) * 1000.0

        return x, max_iter, history, (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def build_natural_cubic_spline_system(t_nodes, y_nodes):
        n = len(t_nodes)
        h = np.diff(t_nodes)
        A = np.zeros((n, n), dtype=float)
        b = np.zeros(n, dtype=float)

        A[0, 0] = 1.0
        A[-1, -1] = 1.0

        for i in range(1, n - 1):
            A[i, i - 1] = h[i - 1]
            A[i, i] = 2.0 * (h[i - 1] + h[i])
            A[i, i + 1] = h[i]
            b[i] = 3.0 * (
                (y_nodes[i + 1] - y_nodes[i]) / h[i]
                - (y_nodes[i] - y_nodes[i - 1]) / h[i - 1]
            )
        return A, b

    @staticmethod
    def build_damped_jacobian_system(J, error_vec, lam):
        JT = J.T
        A_damped = JT @ J + lam * np.eye(J.shape[1])
        rhs = JT @ error_vec
        return A_damped, rhs
