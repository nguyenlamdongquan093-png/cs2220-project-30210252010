import numpy as np


class RoboticArmModel:
    """
    3-Link Planar Industrial Robotic Arm Model (PRJ-11).
    Encapsulates physical parameters, forward kinematics, Jacobian,
    gravity torque, obstacle geometry, and assigned waypoints/targets.
    """

    def __init__(self):
        # Assigned link lengths (m) -> R_max = 1.80 m
        self.L1 = 0.85
        self.L2 = 0.65
        self.L3 = 0.30
        self.R_max = self.L1 + self.L2 + self.L3

        # Assigned link masses & payload (kg)
        self.m1 = 4.2
        self.m2 = 3.1
        self.m3 = 1.5
        self.m_load = 2.0
        self.g = 9.81

        # Assigned joint limits (rad)
        self.theta1_limits = (-np.pi / 2.0, np.pi)
        self.theta2_limits = (-2.4, 2.4)

        # Trajectory duration (s)
        self.T_traj = 6.0

        # Obstacle box: (x_min, x_max, y_min, y_max) in meters
        self.obstacle = {
            "x_min": 0.45,
            "x_max": 0.85,
            "y_min": 0.00,
            "y_max": 0.55,
        }

        # 5 Workspace Targets: (name, x*, y*, phi* [rad])
        self.targets = [
            {"name": "T1_Pick",          "x": 0.25, "y": 0.45, "phi": -0.35},
            {"name": "T2_Lift",          "x": 0.40, "y": 0.85, "phi": -0.10},
            {"name": "T3_OverObstacle",  "x": 0.70, "y": 0.95, "phi":  0.00},
            {"name": "T4_Place",         "x": 1.15, "y": 0.35, "phi": -0.45},
            {"name": "T5_NearSingular",  "x": 1.75, "y": 0.38, "phi":  0.20},
        ]

        # 12 Collision-Avoidance Waypoints over t in [0, 6] s
        self.t_waypoints = np.linspace(0.0, self.T_traj, 12)
        self.x_waypoints = np.array([
            0.20, 0.24, 0.30, 0.38, 0.48, 0.60,
            0.72, 0.84, 0.96, 1.06, 1.14, 1.20
        ])
        self.y_waypoints = np.array([
            0.18, 0.38, 0.62, 0.80, 0.90, 0.94,
            0.94, 0.88, 0.74, 0.54, 0.34, 0.18
        ])

    def wrist_center(self, x_star, y_star, phi_star):
        xw = x_star - self.L3 * np.cos(phi_star)
        yw = y_star - self.L3 * np.sin(phi_star)
        return xw, yw

    def forward_kinematics(self, theta1, theta2, theta3):
        a1 = theta1
        a12 = theta1 + theta2
        a123 = theta1 + theta2 + theta3

        x1 = self.L1 * np.cos(a1)
        y1 = self.L1 * np.sin(a1)
        x2 = x1 + self.L2 * np.cos(a12)
        y2 = y1 + self.L2 * np.sin(a12)
        x3 = x2 + self.L3 * np.cos(a123)
        y3 = y2 + self.L3 * np.sin(a123)

        return {
            "joints_x": np.array([0.0, x1, x2, x3]),
            "joints_y": np.array([0.0, y1, y2, y3]),
            "x": x3,
            "y": y3,
            "phi": a123,
        }

    def jacobian(self, theta1, theta2, theta3):
        s1, c1 = np.sin(theta1), np.cos(theta1)
        s12, c12 = np.sin(theta1 + theta2), np.cos(theta1 + theta2)
        s123, c123 = np.sin(theta1 + theta2 + theta3), np.cos(theta1 + theta2 + theta3)

        return np.array([
            [-self.L1 * s1 - self.L2 * s12 - self.L3 * s123,
             -self.L2 * s12 - self.L3 * s123,
             -self.L3 * s123],
            [self.L1 * c1 + self.L2 * c12 + self.L3 * c123,
             self.L2 * c12 + self.L3 * c123,
             self.L3 * c123],
            [1.0, 1.0, 1.0]
        ], dtype=float)

    def gravity_torques(self, theta1, theta2, theta3):
        c1 = np.cos(theta1)
        c12 = np.cos(theta1 + theta2)
        c123 = np.cos(theta1 + theta2 + theta3)

        tau3 = self.g * (0.5 * self.m3 + self.m_load) * self.L3 * c123
        tau2 = tau3 + self.g * ((0.5 * self.m2 + self.m3 + self.m_load) * self.L2 * c12)
        tau1 = tau2 + self.g * ((0.5 * self.m1 + self.m2 + self.m3 + self.m_load) * self.L1 * c1)
        return np.array([tau1, tau2, tau3])

    def check_collision(self, x_arr, y_arr):
        obs = self.obstacle
        in_x = (x_arr >= obs["x_min"]) & (x_arr <= obs["x_max"])
        in_y = (y_arr >= obs["y_min"]) & (y_arr <= obs["y_max"])
        return in_x & in_y
