import numpy as np


class RootFinderSuite:
    """
    Custom Nonlinear Root-Finding Solvers for CS 2220 (Workstream B):
    Bisection, Secant, Newton-Raphson, and Fixed-Point Iteration.
    """

    @staticmethod
    def wrap_angle(angle):
        """Wrap angle to (-pi, pi]."""
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    @staticmethod
    def empirical_convergence_order(history, root):
        """Estimate empirical order of convergence p from iteration errors."""
        errs = [abs(x - root) for x in history if abs(x - root) > 1e-15]
        if len(errs) < 4:
            return np.nan
        p_vals = []
        for k in range(1, len(errs) - 1):
            e_prev, e_curr, e_next = errs[k - 1], errs[k], errs[k + 1]
            if e_prev > 0 and e_curr > 0 and e_next > 0:
                denom = np.log(e_curr / e_prev)
                if abs(denom) > 1e-12:
                    p_vals.append(np.log(e_next / e_curr) / denom)
        return float(np.median(p_vals[-3:])) if p_vals else np.nan

    @staticmethod
    def bisection(f, a, b, tol=1e-12, max_iter=200):
        fa, fb = f(a), f(b)
        if fa * fb > 0:
            raise ValueError("Bisection requires f(a) and f(b) to have opposite signs.")
        history = []
        for it in range(1, max_iter + 1):
            c = 0.5 * (a + b)
            fc = f(c)
            history.append(c)
            if abs(fc) < tol or 0.5 * (b - a) < tol:
                return c, it, history
            if fa * fc < 0:
                b, fb = c, fc
            else:
                a, fa = c, fc
        return 0.5 * (a + b), max_iter, history

    @staticmethod
    def secant(f, x0, x1, tol=1e-12, max_iter=200):
        f0, f1 = f(x0), f(x1)
        history = [x0, x1]
        for it in range(1, max_iter + 1):
            if abs(f1 - f0) < 1e-15:
                break
            x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
            history.append(x2)
            if abs(f(x2)) < tol and abs(x2 - x1) < tol:
                return x2, it, history
            x0, f0 = x1, f1
            x1, f1 = x2, f(x2)
        return x1, len(history) - 2, history

    @staticmethod
    def newton_raphson(f, df, x0, tol=1e-12, max_iter=200):
        x = float(x0)
        history = [x]
        for it in range(1, max_iter + 1):
            fx = f(x)
            dfx = df(x)
            if abs(dfx) < 1e-15:
                break
            x_new = x - fx / dfx
            history.append(x_new)
            if abs(f(x_new)) < tol and abs(x_new - x) < tol:
                return x_new, it, history
            x = x_new
        return x, len(history) - 1, history

    @staticmethod
    def fixed_point(g, x0, tol=1e-12, max_iter=500):
        x = float(x0)
        history = [x]
        for it in range(1, max_iter + 1):
            x_new = g(x)
            history.append(x_new)
            if abs(x_new - x) < tol:
                return x_new, it, history
            x = x_new
        return x, max_iter, history

    @classmethod
    def solve_ik_single_variable(cls, arm, x_star, y_star, phi_star,
                                 branch="elbow_up", method="newton", tol=1e-12):
        """
        Solve 3-link planar IK via single-variable reach equation:
        f(theta1) = (xw - L1*cos(theta1))^2 + (yw - L1*sin(theta1))^2 - L2^2 = 0
        """
        xw, yw = arm.wrist_center(x_star, y_star, phi_star)
        L1, L2 = arm.L1, arm.L2
        alpha = np.arctan2(yw, xw)

        def f(th1):
            return (xw - L1 * np.cos(th1)) ** 2 + (yw - L1 * np.sin(th1)) ** 2 - L2 ** 2

        def df(th1):
            return 2.0 * L1 * (xw * np.sin(th1) - yw * np.cos(th1))

        # Guaranteed brackets: [alpha, alpha + pi] for elbow-up, [alpha - pi, alpha] for elbow-down
        if branch == "elbow_up":
            a, b = alpha, alpha + np.pi
            x0, x1 = alpha + 0.45, alpha + 0.55
        else:
            a, b = alpha - np.pi, alpha
            x0, x1 = alpha - 0.45, alpha - 0.55

        if method == "bisection":
            th1, iters, hist = cls.bisection(f, a, b, tol=tol)
        elif method == "secant":
            th1, iters, hist = cls.secant(f, x0, x1, tol=tol)
        elif method == "newton":
            th1, iters, hist = cls.newton_raphson(f, df, x0, tol=tol)
        else:
            raise ValueError(f"Unknown method: {method}")

        th1 = cls.wrap_angle(th1)
        x1_pos, y1_pos = L1 * np.cos(th1), L1 * np.sin(th1)
        th2 = cls.wrap_angle(np.arctan2(yw - y1_pos, xw - x1_pos) - th1)
        th3 = cls.wrap_angle(phi_star - th1 - th2)

        return {
            "theta1": th1,
            "theta2": th2,
            "theta3": th3,
            "iters": iters,
            "residual": abs(f(th1)),
            "history": hist,
            "order_p": cls.empirical_convergence_order(hist, th1),
        }
