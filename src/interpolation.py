import numpy as np
from src.linear_solvers import LinearSolverSuite


class InterpolatorSuite:
    """
    Custom Polynomial & Spline Interpolation Suite for CS 2220 (Workstream C):
    Lagrange, Newton Divided Differences, Chebyshev Nodes, and Natural Cubic Spline.
    """

    @staticmethod
    def chebyshev_nodes(a, b, n):
        """Return n Chebyshev nodes mapped from [-1, 1] to [a, b] in ascending order."""
        k = np.arange(1, n + 1)
        x_cheb = 0.5 * (a + b) + 0.5 * (b - a) * np.cos((2 * k - 1) * np.pi / (2 * n))
        return np.sort(x_cheb)

    @staticmethod
    def lagrange_eval(x_nodes, y_nodes, x_eval):
        """Evaluate global Lagrange interpolating polynomial at x_eval."""
        x_nodes = np.asarray(x_nodes, dtype=float)
        y_nodes = np.asarray(y_nodes, dtype=float)
        x_eval = np.asarray(x_eval, dtype=float)
        n = len(x_nodes)
        result = np.zeros_like(x_eval, dtype=float)

        for i in range(n):
            Li = np.ones_like(x_eval, dtype=float)
            for j in range(n):
                if i != j:
                    Li *= (x_eval - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
            result += y_nodes[i] * Li
        return result

    @staticmethod
    def newton_divided_diff_coeffs(x_nodes, y_nodes):
        """Compute Newton divided-difference coefficients."""
        n = len(x_nodes)
        coef = np.array(y_nodes, dtype=float, copy=True)
        for j in range(1, n):
            coef[j:n] = (coef[j:n] - coef[j - 1:n - 1]) / (x_nodes[j:n] - x_nodes[0:n - j])
        return coef

    @classmethod
    def newton_eval(cls, x_nodes, y_nodes, x_eval):
        """Evaluate Newton interpolating polynomial using nested Horner form."""
        coef = cls.newton_divided_diff_coeffs(x_nodes, y_nodes)
        x_eval = np.asarray(x_eval, dtype=float)
        n = len(coef)
        result = np.full_like(x_eval, coef[-1], dtype=float)
        for k in range(n - 2, -1, -1):
            result = result * (x_eval - x_nodes[k]) + coef[k]
        return result

    @staticmethod
    def natural_cubic_spline_coeffs(t_nodes, y_nodes):
        """
        Compute piecewise Natural Cubic Spline coefficients (a, b, c, d)
        using custom Gaussian elimination with partial pivoting.
        S_i(t) = a_i + b_i*(t-t_i) + c_i*(t-t_i)^2 + d_i*(t-t_i)^3
        """
        t_nodes = np.asarray(t_nodes, dtype=float)
        y_nodes = np.asarray(y_nodes, dtype=float)
        h = np.diff(t_nodes)
        A, rhs = LinearSolverSuite.build_natural_cubic_spline_system(t_nodes, y_nodes)
        c, _ = LinearSolverSuite.gaussian_elimination_pivoting(A, rhs)

        a = y_nodes[:-1].copy()
        b = (y_nodes[1:] - y_nodes[:-1]) / h - (h / 3.0) * (2.0 * c[:-1] + c[1:])
        d = (c[1:] - c[:-1]) / (3.0 * h)
        return a, b, c[:-1], d

    @classmethod
    def evaluate_cubic_spline(cls, t_nodes, y_nodes, t_eval):
        """Evaluate Natural Cubic Spline and its 1st, 2nd derivatives at t_eval."""
        a, b, c, d = cls.natural_cubic_spline_coeffs(t_nodes, y_nodes)
        t_eval = np.asarray(t_eval, dtype=float)
        y_out = np.zeros_like(t_eval)
        dy_out = np.zeros_like(t_eval)
        d2y_out = np.zeros_like(t_eval)

        idx = np.clip(np.searchsorted(t_nodes, t_eval, side="right") - 1, 0, len(a) - 1)
        dt = t_eval - t_nodes[idx]
        y_out = a[idx] + b[idx] * dt + c[idx] * dt ** 2 + d[idx] * dt ** 3
        dy_out = b[idx] + 2.0 * c[idx] * dt + 3.0 * d[idx] * dt ** 2
        d2y_out = 2.0 * c[idx] + 6.0 * d[idx] * dt
        return y_out, dy_out, d2y_out

    @classmethod
    def verify_spline_continuity(cls, t_nodes, y_nodes):
        """Verify C^0, C^1, C^2 continuity across all interior waypoints."""
        a, b, c, d = cls.natural_cubic_spline_coeffs(t_nodes, y_nodes)
        h = np.diff(t_nodes)
        max_c0, max_c1, max_c2 = 0.0, 0.0, 0.0
        for i in range(len(a) - 1):
            # Left limit at t_{i+1} from segment i
            s_left = a[i] + b[i] * h[i] + c[i] * h[i] ** 2 + d[i] * h[i] ** 3
            ds_left = b[i] + 2.0 * c[i] * h[i] + 3.0 * d[i] * h[i] ** 2
            d2s_left = 2.0 * c[i] + 6.0 * d[i] * h[i]
            # Right limit at t_{i+1} from segment i+1
            max_c0 = max(max_c0, abs(s_left - a[i + 1]))
            max_c1 = max(max_c1, abs(ds_left - b[i + 1]))
            max_c2 = max(max_c2, abs(d2s_left - 2.0 * c[i + 1]))
        return {"C0_max_jump": max_c0, "C1_max_jump": max_c1, "C2_max_jump": max_c2}
