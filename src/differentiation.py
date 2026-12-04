import numpy as np


class DifferentiationAnalyzer:
    """
    Numerical Differentiation, Floating-Point h-Sweep, and Taylor Linearization
    for CS 2220 (Workstream D).
    """

    @staticmethod
    def first_derivative_o2(y, dt):
        """2nd-order finite difference for 1st derivative (central interior, 2nd-order one-sided ends)."""
        y = np.asarray(y, dtype=float)
        dy = np.zeros_like(y)
        dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)
        dy[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * dt)
        dy[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * dt)
        return dy

    @staticmethod
    def first_derivative_o4(y, dt):
        """4th-order central finite difference for 1st derivative (O(h^2) fallback at 2 boundary points)."""
        y = np.asarray(y, dtype=float)
        dy = DifferentiationAnalyzer.first_derivative_o2(y, dt)
        if len(y) >= 5:
            dy[2:-2] = (-y[4:] + 8.0 * y[3:-1] - 8.0 * y[1:-3] + y[:-4]) / (12.0 * dt)
        return dy

    @staticmethod
    def second_derivative_o2(y, dt):
        """2nd-order finite difference for 2nd derivative."""
        y = np.asarray(y, dtype=float)
        d2y = np.zeros_like(y)
        d2y[1:-1] = (y[2:] - 2.0 * y[1:-1] + y[:-2]) / (dt ** 2)
        d2y[0] = (2.0 * y[0] - 5.0 * y[1] + 4.0 * y[2] - y[3]) / (dt ** 2)
        d2y[-1] = (2.0 * y[-1] - 5.0 * y[-2] + 4.0 * y[-3] - y[-4]) / (dt ** 2)
        return d2y

    @staticmethod
    def second_derivative_o4(y, dt):
        """4th-order central finite difference for 2nd derivative."""
        y = np.asarray(y, dtype=float)
        d2y = DifferentiationAnalyzer.second_derivative_o2(y, dt)
        if len(y) >= 5:
            d2y[2:-2] = (
                -y[4:] + 16.0 * y[3:-1] - 30.0 * y[2:-2] + 16.0 * y[1:-3] - y[:-4]
            ) / (12.0 * dt ** 2)
        return d2y

    @staticmethod
    def third_derivative_o2(y, dt):
        """2nd-order central finite difference for 3rd derivative (jerk)."""
        y = np.asarray(y, dtype=float)
        d3y = np.zeros_like(y)
        if len(y) >= 5:
            d3y[2:-2] = (y[4:] - 2.0 * y[3:-1] + 2.0 * y[1:-3] - y[:-4]) / (2.0 * dt ** 3)
            # Forward/backward fallback at boundary nodes
            d3y[0] = (-y[0] + 3.0 * y[1] - 3.0 * y[2] + y[3]) / (dt ** 3)
            d3y[1] = (-y[1] + 3.0 * y[2] - 3.0 * y[3] + y[4]) / (dt ** 3)
            d3y[-2] = (y[-2] - 3.0 * y[-3] + 3.0 * y[-4] - y[-5]) / (dt ** 3)
            d3y[-1] = (y[-1] - 3.0 * y[-2] + 3.0 * y[-3] - y[-4]) / (dt ** 3)
        return d3y

    @staticmethod
    def h_sweep_experiment(t0=1.0, num_points=60):
        """
        Sweep step size h from 1e-10 to 1e-1 s on analytical trajectory
        f(t) = sin(2t) + 0.5*cos(3t) to illustrate truncation vs. round-off error
        in 1st, 2nd, and 3rd numerical derivatives.
        """
        f = lambda t: np.sin(2.0 * t) + 0.5 * np.cos(3.0 * t)
        df_exact = 2.0 * np.cos(2.0 * t0) - 1.5 * np.sin(3.0 * t0)
        d2f_exact = -4.0 * np.sin(2.0 * t0) - 4.5 * np.cos(3.0 * t0)
        d3f_exact = -8.0 * np.cos(2.0 * t0) + 13.5 * np.sin(3.0 * t0)

        h_vals = np.logspace(-10, -1, num_points)
        err_d1 = np.zeros_like(h_vals)
        err_d2 = np.zeros_like(h_vals)
        err_d3 = np.zeros_like(h_vals)

        for i, h in enumerate(h_vals):
            d1_num = (f(t0 + h) - f(t0 - h)) / (2.0 * h)
            d2_num = (f(t0 + h) - 2.0 * f(t0) + f(t0 - h)) / (h ** 2)
            d3_num = (f(t0 + 2.0 * h) - 2.0 * f(t0 + h) + 2.0 * f(t0 - h) - f(t0 - 2.0 * h)) / (2.0 * h ** 3)

            err_d1[i] = abs(d1_num - df_exact)
            err_d2[i] = abs(d2_num - d2f_exact)
            err_d3[i] = abs(d3_num - d3f_exact)

        return {
            "h": h_vals,
            "err_d1": err_d1,
            "err_d2": err_d2,
            "err_d3": err_d3,
            "opt_h_d1": h_vals[np.argmin(err_d1)],
            "opt_h_d2": h_vals[np.argmin(err_d2)],
            "opt_h_d3": h_vals[np.argmin(err_d3)],
        }

    @staticmethod
    def taylor_fk_linearization(arm, theta0, dtheta):
        """
        Compare exact forward kinematics at theta0 + dtheta against
        1st-order and 2nd-order Taylor expansions around theta0.
        """
        th1, th2, th3 = theta0
        d1, d2, d3 = dtheta

        fk0 = arm.forward_kinematics(th1, th2, th3)
        p0 = np.array([fk0["x"], fk0["y"]])

        fk_exact = arm.forward_kinematics(th1 + d1, th2 + d2, th3 + d3)
        p_exact = np.array([fk_exact["x"], fk_exact["y"]])

        # 1st-order Taylor: p0 + J_xy @ dtheta
        J = arm.jacobian(th1, th2, th3)[:2, :]
        p_taylor1 = p0 + J @ np.asarray(dtheta, dtype=float)

        # 2nd-order Taylor: add 0.5 * dtheta^T * H * dtheta
        a1 = th1
        a12 = th1 + th2
        a123 = th1 + th2 + th3
        da1 = d1
        da12 = d1 + d2
        da123 = d1 + d2 + d3

        d2x = -0.5 * (
            arm.L1 * np.cos(a1) * da1 ** 2
            + arm.L2 * np.cos(a12) * da12 ** 2
            + arm.L3 * np.cos(a123) * da123 ** 2
        )
        d2y = -0.5 * (
            arm.L1 * np.sin(a1) * da1 ** 2
            + arm.L2 * np.sin(a12) * da12 ** 2
            + arm.L3 * np.sin(a123) * da123 ** 2
        )
        p_taylor2 = p_taylor1 + np.array([d2x, d2y])

        return {
            "err_taylor1": float(np.linalg.norm(p_exact - p_taylor1)),
            "err_taylor2": float(np.linalg.norm(p_exact - p_taylor2)),
        }
