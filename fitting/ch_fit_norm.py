"""
CH fit to the polyhedral gravity of Eros with order-weighted ("normalized") modes.

Same experiment as ch_fit_mov.py (one cylinder, NUM_POINTS samples of the
constant-density polyhedron, joint acceleration + potential least squares), but
every order-m mode carries the weight w_m = exp(-BETA m) (CH.Cylinder.beta), so the
fitted coefficients of the high orders are scaled up by 1/w_m.  Reports the
coefficients (scatter, matrices, sigma by order), the error histograms and maps,
and trajectories in the polyhedral and the 25x25 / 5x5 CH fields.

Figures go to figures/ch_fit_norm/.
"""

# Import necessary libraries
import numpy as np
import os as _os, sys as _sys  # shared modules live in <repo>/common
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_sys.path.insert(0, _os.path.join(_ROOT, "common"))
if __name__ == "__main__" and _os.path.isdir(_os.path.join(_ROOT, "common")):
    _os.chdir(_ROOT)  # data paths are relative to the repo root (not in a copy run elsewhere)
import mesh_utility
import ch_raw as CH  # shared CH model
import ch_plots as CP  # shared CH figures
import matplotlib.pyplot as plt
import figstyle as FIG  # shared figure style (MCMC journal look)

CP.OUTDIR = "figures/ch_fit_norm"  # this script's figures



# Meshes from https://github.com/darioizzo/geodesyNets/tree/master/3dmeshes
vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
vertices_lp, faces_lp = mesh_utility.read_pk_file("meshes/eros_lp.pk")
vertices, faces = np.array(vertices), np.array(faces)

# Define asteroid density
DENSITY = 1.0

# 1) No rotation
CYLINDER_CENTER = np.array([0.0, 0.0, 0.28])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in LU
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in LU
CYLINDER_ROTATION = np.eye(3)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate

# 2) as before,Rotation x-axis
"""'
CYLINDER_CENTER = np.array([-0.1, -0.28, 0])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in LU
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in LU
CYLINDER_ROTATION = np.array(
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate
"""

# 3) as before,Rotation x-axis
"""
CYLINDER_CENTER = np.array([-1.26, 0, 0])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in LU
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in LU
CYLINDER_ROTATION = np.array(
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate
"""

# Hyperparameters
ALPHA = 100  # Scaling parameter for the cylinder
BETA = 0.1  # Regularization parameter for the coefficients

# Constant-density polyhedron (the truth) and the cylinder of the CH model
evaluable_eros = CH.polyhedron(vertices, faces, DENSITY)
CYL = CH.Cylinder(CYLINDER_CENTER, CYLINDER_RADIUS, CYLINDER_HEIGHT, CYLINDER_ROTATION,
                  alpha=ALPHA, beta=BETA)  # order weights w_m = exp(-BETA m)


# Generate dataset points within the cylindrical volume
cylinder_points = CH.sample_points(CYL, NUM_POINTS)

# Polyhedral potential, acceleration and gradient tensor at the samples
structured_results = CH.sample_gravity(evaluable_eros, cylinder_points)

# Save the dataset to a file
np.savez("data/cylindrical_gravity_dataset.npz", **structured_results)
print("Dataset generated and saved as 'data/cylindrical_gravity_dataset.npz'")

# Generate the matrix A and vector b
n_n, n_m = 25, 25  # Truncation parameters
num_params = 2 * n_n * n_m  # Updated for two coefficients per term (A and B)
points = structured_results["points"]
accelerations = structured_results["acceleration"]
potentials = structured_results["potential"]

# Transform Cartesian accelerations to cylindrical
cylindrical_accelerations = CH.cart_to_cyl_acc(CYL, points, accelerations)

# Prepare the system for cylindrical acceleration fitting
A_acc, b_acc = CH.acc_system(
    CYL,     points, cylindrical_accelerations, n_n, n_m
)

# Prepare the system for cylindrical potential fitting
A_pot, b_pot = CH.pot_system(
    CYL,     points, potentials, n_n, n_m
)

# Define regularization parameters
M = num_params  # Number of parameters
alpha = 1e-3  # Regularization strength
order_weights = np.zeros(M)
idx = 0
for m in range(n_m):
    for n in range(1, n_n + 1):
        # Assign weights that increase with n and m
        weight = n + m  # Simple linear scaling based on n and m
        order_weights[idx : idx + 2] = alpha * weight  # Apply to each block of 4 terms
        idx += 2
A_reg = np.diag(order_weights)
b_reg = np.zeros(M)

# Define LSQ fitting
aug_A = np.vstack([A_acc, A_pot])
aug_b = np.hstack([b_acc, b_pot])

# Numpy's lstsq
result = np.linalg.lstsq(aug_A, aug_b, rcond=None)
fitted_params = result[0]

# Compute residuals
residuals = aug_b - aug_A @ fitted_params
sigma_squared = np.sum(residuals**2) / (len(aug_b) - len(fitted_params))
cov_matrix = sigma_squared * np.linalg.pinv(aug_A.T @ aug_A)

# Reduced chi-squared
# dof = len(aug_b) - len(fitted_params)  # degrees of freedom
# chi_squared = np.sum((residuals / np.sqrt(sigma_squared)) ** 2)
# chi_squared_reduced = chi_squared / dof
# print(f"Chi-squared: {chi_squared:.6e}")
# print(f"Reduced chi-squared (χ²/dof): {chi_squared_reduced:.6e}")

# R-squared
# rss = np.sum(residuals**2)
# b_mean = np.mean(aug_b)
# ss_tot = np.sum((aug_b - b_mean)**2)
# r_squared = 1 - rss / ss_tot
# print(f"Residual Sum of Squares (RSS): {rss:.6e}")
# print(f"Total Sum of Squares (SStot): {ss_tot:.6e}")
# print(f"R-squared: {r_squared:.6f}")


# To remove the B_0n coefficients (hard-coded)
for n in range(n_n):
    fitted_params[2 * n] = fitted_params[2 * n]  # A_0n, keep
    fitted_params[2 * n + 1] = 0.0  # B_0n, zero out
idx = 0
for m in range(n_m):
    for n in range(1, n_n + 1):
        if m == 0:
            B_idx = idx + 1  # B_0n index
            cov_matrix[B_idx, :] = 0.0
            cov_matrix[:, B_idx] = 0.0
        idx += 2

print("Fitted parameters for cylindrical acceleration fitting:", fitted_params)


# Coefficient 1-sigma against the order
CP.plot_sigma_by_order(cov_matrix, n_n, n_m)


# Coefficient matrices A[m, n-1], B[m, n-1] (printed) and their plots
A, B = CH.unpack(fitted_params, n_n, n_m, verbose=True)
CP.plot_coefficients_semilogy(A, B, n_n, n_m)
CP.plot_coefficient_matrices(A, B)
# CP.plot_spectrum_by_order(A, B, n_n, n_m, power=True)

## Plot percentage error


# Compute fitted cylindrical acceleration
fitted_acceleration = CH.acc_from_params(
    CYL, cylinder_points, fitted_params, n_n, n_m
)

# Calculate error in acceleration
acceleration_error = np.linalg.norm(
    fitted_acceleration - cylindrical_accelerations, axis=1
)
percentage_acceleration_error = (
    100 * acceleration_error / np.linalg.norm(cylindrical_accelerations, axis=1)
)

# Plot histogram of acceleration error
CP.plot_histogram_with_lognormal(percentage_acceleration_error, title="Acceleration Error")


# Plot error distribution in the cylinder
CP.plot_error_on_cylinder(
    cylinder_points, percentage_acceleration_error, vertices, faces, title="Acceleration Error"
)

## Study on potential

# Calculate percentage error
fitted_potentials = A_pot @ fitted_params
percentage_error = 100 * np.abs((fitted_potentials - b_pot) / b_pot)
print("Percentage Error:", percentage_error)

# Call the function to plot the histogram with Chi Squared fit
CP.plot_histogram_with_lognormal(percentage_error, title="Potential Error")


# Call the function to plot the percentage error
CP.plot_error_on_cylinder(cylinder_points, percentage_error, vertices, faces, title="Potential Error")

plt.show()

## Compare Trajectories


# Initial conditions
initial_position = np.array(
    [
        -5.45118663e-02,
        -6.08104828e-02,
        7.29726385e-01,
    ]
)  # Adjust as needed
initial_velocity = np.array(
    [9.74202292e-07, 1.09203903e-06, -7.28180036e-06]
)  # Adjust as needed
t_span = np.linspace(0, 55000, 100)

# Polyhedral acceleration as a function of position, for the propagator
acceleration_poly = CH.poly_acc_fn(evaluable_eros)


# === RUN BOTH MODELS ===
print("Propagating trajectories...")
print("  - Fitted 25x25 Model")
t_fitted_25, y_fitted_25 = CH.fit_and_propagate(
    CYL, points, cylindrical_accelerations, potentials, 25, 25,
    initial_position, initial_velocity, t_span,
)
print("  - Fitted 5x5 Model")
t_fitted_5, y_fitted_5 = CH.fit_and_propagate(
    CYL, points, cylindrical_accelerations, potentials, 5, 5,
    initial_position, initial_velocity, t_span,
)
print("  - Poly Model")
t_poly, y_poly = CH.propagate(
    initial_position, initial_velocity, acceleration_poly, t_span
)

CP.plot_trajectories_multiple(
    t_poly,
    y_poly,
    {
        "Interior Cylindrical Harmonics (25x25)": y_fitted_25,
        "Interior Cylindrical Harmonics (5x5)": y_fitted_5,
    },
    vertices,
    faces,
    CYL,
)

CP.plot_trajectory_differences(t_poly, y_poly, {"25x25": y_fitted_25, "5x5": y_fitted_5})
