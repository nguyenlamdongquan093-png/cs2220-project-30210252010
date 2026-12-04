# CS 2220 Final Project (PRJ-11): Robotic Arm Inverse Kinematics, Smooth Path Interpolation & Joint Torque Dynamics

**Student:** Nguyễn Lâm Đông Quân  
**Student ID:** 30210252010  
**Course:** CS 2220 - Numerical Methods in Computing (TROY-CS 2220 A)

## Overview
This repository implements a custom OOP numerical motion-planning and kinematics engine in Python/NumPy for a 3-link planar industrial robotic arm ($L_1 = 0.85\text{ m}, L_2 = 0.65\text{ m}, L_3 = 0.30\text{ m}$), covering:
- **Workstream A:** Custom Gaussian Elimination (partial pivoting), LU Factorization, Jacobi, Gauss-Seidel, and SOR solvers for Natural Cubic Spline systems ($N=12, 40$) and Damped Jacobian conditioning.
- **Workstream B:** Custom Bisection, Secant, and Newton-Raphson root finders for 3-link Inverse Kinematics across 5 targets (including a near-singular pose).
- **Workstream C:** Global Lagrange/Newton interpolation (uniform vs. Chebyshev nodes) vs. Natural Cubic Splines, demonstrating Runge's phenomenon and obstacle collision.
- **Workstream D:** 2nd/4th-order finite differences for velocity/acceleration/jerk, log-log $h$-sweep U-curve, and 1st/2nd-order Taylor linearization.
- **Workstream E:** 6 publication-quality Matplotlib figures (300 DPI) and an interactive Bokeh HTML explorer.

## How to Reproduce
```bash
git clone https://github.com/nguyenlamdongquan093-png/cs2220-project-30210252010.git
cd cs2220-project-30210252010
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute notebooks/main_analysis.ipynb --inplace
```

## Key Visualizations
![2D Workspace & Paths](figures/fig1_workspace_paths.png)
![Runge Comparison](figures/fig2_runge_comparison.png)
