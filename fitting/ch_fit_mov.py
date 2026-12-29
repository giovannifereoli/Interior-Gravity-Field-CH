"""
CH fit to the polyhedral gravity of Eros in one cylinder, and what the fit is worth.

The baseline experiment of the CMDA chapter (Dissertation CH-Pt.1): sample NUM_POINTS
points in the cylinder, evaluate the constant-density polyhedron there, fit an
(n_n, n_m) raw CH model to acceleration and potential jointly (common/ch_raw.py),
and report

* the coefficients, their empirical covariance and spectra,
* the relative acceleration and potential errors at the samples (histograms, maps),
* trajectories propagated in the polyhedral and in the 25x25 / 5x5 CH fields.

Writes data/cylindrical_gravity_dataset.npz, data/fitted_params_both.npy and
data/covariance_matrix.npy (read by ch_uq.py), and figures to figures/ch_fit_mov/.
The chapter's figures are made by scripts/make_figures.py of the chapter repository,
which runs a copy of this script per case: keep the lines it patches as they are
(the ALPHA and n_n, n_m assignments, the empirical-spectrum call, and the comment that
opens the trajectory section, which it cuts at and so must appear only once).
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
from matplotlib.patches import Patch
import figstyle as FIG  # shared figure style (MCMC journal look)

# Figures are drawn at the width the chapter prints them (sn-jnl \textwidth = 372 TeX pt)
TEXTWIDTH = CP.TEXTWIDTH  # [in]
FIG_DIR = "figures/ch_fit_mov"  # this script's figures
CP.OUTDIR = FIG_DIR  # ... and the shared plot functions' too
_os.makedirs(FIG_DIR, exist_ok=True)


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
CYLINDER_ROTATION = np.eye(
    3
)  # Rotation matrix (identity matrix by default), used .T wrt paper!
NUM_POINTS = 1000  # Number of points to generate

# 2) as before, rotation x-axis
"""'
CYLINDER_CENTER = np.array([-0.1, -0.28, 0])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in LU
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in LU
CYLINDER_ROTATION = np.array(
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate
"""

# 3) as before, rotation z-axis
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

# Constant-density polyhedron (the truth) and the cylinder of the CH model
evaluable_eros = CH.polyhedron(vertices, faces, DENSITY)
CYL = CH.Cylinder(CYLINDER_CENTER, CYLINDER_RADIUS, CYLINDER_HEIGHT, CYLINDER_ROTATION, alpha=ALPHA)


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
cov_matrix_formal = np.linalg.pinv(aug_A.T @ aug_A)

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
            cov_matrix_formal[B_idx, :] = 0.0
            cov_matrix[B_idx, :] = 0.0
            cov_matrix_formal[:, B_idx] = 0.0
            cov_matrix[:, B_idx] = 0.0
        idx += 2
np.save("data/fitted_params_both.npy", fitted_params)
np.save("data/covariance_matrix.npy", cov_matrix)
print("Fitted parameters for cylindrical acceleration fitting:", fitted_params)


# Call the function to compute and plot standard deviations
# CP.plot_sigma_by_order(cov_matrix, n_n, n_m)


def plot_power_spectrum_by_degree(A, B, n_n, n_m):
    """
    RMS amplitude of the coefficients per degree n, sqrt(sum_m A_mn^2 + B_mn^2) over
    m <= n, log scale (rms_spectrum_by_degree.pdf).

    Args:
        A, B: Coefficient matrices of shape (n_m, n_n).
        n_n: Number of terms in the n (degree) series.
        n_m: Number of terms in the m (order) series.
    """
    rms_by_n = np.array([
        np.sqrt(np.sum(A[: min(n + 1, n_m), n] ** 2 + B[: min(n + 1, n_m), n] ** 2))
        for n in range(n_n)
    ])
    fig, ax = plt.subplots(figsize=CP.WIDE, layout="constrained")
    CP.spectrum_lines(ax, np.arange(1, n_n + 1),
                      [(rms_by_n, r"$\sqrt{\sum_m (\mathscr{A}_{mn}^2 + \mathscr{B}_{mn}^2)}$")])
    CP.order_axis(ax, n_n, "Degree $n$  [-]", start=1)
    ax.set_ylabel("RMS Amplitude per Degree  [-]")
    FIG.legend_above(ax, fontsize=FIG.FS_NOTE)
    CP.finish(fig, "rms_spectrum_by_degree.pdf")


# Function to plot RMS uncertainty per order m using the covariance matrix
def plot_uncertainty_power_spectrum(cov_matrix, n_n, n_m):
    """
    RMS 1-sigma per order m from the covariance matrix
    (rms_uncertainty_spectrum_by_order.pdf).

    Args:
        cov_matrix: Covariance matrix of fitted parameters.
        n_n: Number of degree terms.
        n_m: Number of order terms.
    """
    sd = np.sqrt(np.clip(np.diag(cov_matrix), 0.0, None))
    sigma_A = sd[0::2].reshape(n_m, n_n)  # p[2 (m n_n + n - 1)] = A_mn, then B_mn
    sigma_B = sd[1::2].reshape(n_m, n_n)
    rms_uncertainty_by_m = CP.rms_by_order(sigma_A, sigma_B)

    fig, ax = plt.subplots(figsize=CP.WIDE, layout="constrained")
    CP.spectrum_lines(ax, np.arange(n_m), [(
        rms_uncertainty_by_m,
        r"$\sqrt{\sum_n (\sigma^2(\mathscr{A}_{mn}) + \sigma^2(\mathscr{B}_{mn}))}$",
    )])
    CP.order_axis(ax, n_m)
    ax.set_ylabel("RMS Uncertainty per Order  [-]")
    FIG.legend_above(ax, fontsize=FIG.FS_NOTE)
    CP.finish(fig, "rms_uncertainty_spectrum_by_order.pdf")


def plot_power_spectrum_with_empirical_cov(
    A, B, cov_matrix_empirical, n_n, n_m, plot_snr=True
):
    """
    Compute and plot RMS of coefficients and RMS of empirical uncertainty.
    Optionally plot SNR per order m (on logarithmic scale).

    Args:
        A, B: Fitted coefficient matrices (n_m x n_n)
        cov_matrix_empirical: Empirical covariance matrix from residuals
        n_n: Number of degree terms
        n_m: Number of order terms
        plot_snr (bool): If True, include SNR plot (default: True)
    """
    # Compute RMS of coefficients with proper normalization
    rms_coeffs = np.zeros(n_m)
    for m in range(n_m):
        K_m = n_n if m == 0 else 2 * n_n
        rms_coeffs[m] = np.sqrt(np.sum(A[m, :] ** 2 + B[m, :] ** 2) / K_m)

    # Unpack variances from covariance matrix
    std_devs_empirical = np.sqrt(
        np.clip(np.diag(cov_matrix_empirical), a_min=0, a_max=None)
    )
    sigma_A_empirical = np.zeros((n_m, n_n))
    sigma_B_empirical = np.zeros((n_m, n_n))
    idx = 0
    for m in range(n_m):
        for n in range(n_n):
            sigma_A_empirical[m, n] = std_devs_empirical[idx]
            sigma_B_empirical[m, n] = std_devs_empirical[idx + 1]
            idx += 2

    # RMS of empirical uncertainty with normalization
    rms_empirical = np.zeros(n_m)
    for m in range(n_m):
        K_m = n_n if m == 0 else 2 * n_n
        rms_empirical[m] = np.sqrt(
            np.sum(sigma_A_empirical[m, :] ** 2 + sigma_B_empirical[m, :] ** 2) / K_m
        )

    # Plotting (printed at 0.75 \linewidth): the uncertainty as the grey floor the
    # density spectra use (density/global_pt1.power_spectrum_plot), the coefficients over it
    fig, ax1 = plt.subplots(figsize=(0.75 * TEXTWIDTH, 2.35), layout="constrained")
    m_axis = np.arange(n_m)
    xe = np.r_[-0.6, m_axis, n_m - 0.4]
    ye = np.r_[rms_empirical[0], rms_empirical, rms_empirical[-1]]
    ax1.fill_between(xe, 0.0, ye, facecolor="0.88", edgecolor="none", zorder=1)
    ax1.plot(xe, ye, color="0.6", lw=0.5, zorder=2)
    l2 = Patch(fc="0.88", ec="0.6", lw=0.5)
    CP.spectrum_lines(ax1, m_axis, [(rms_coeffs, "RMS Coefficients")])
    l1 = ax1.get_lines()[-1]
    CP.order_axis(ax1, n_m)
    ax1.set_ylabel("RMS Amplitude  [-]")
    ax1.set_ylim(0.3 * min(rms_coeffs.min(), rms_empirical.min()), None)

    if plot_snr:
        # Compute SNR (linear ratio)
        snr = rms_coeffs / rms_empirical
        ax2 = ax1.twinx()
        ax2.spines["right"].set_visible(True)
        (l3,) = ax2.plot(m_axis, snr, "-D", ms=2.8, lw=0.9, ls="-.", zorder=6, **FIG.marker(FIG.GREEN))
        ax2.set_yscale("log")
        ax2.set_ylabel("SNR  [-]")
        FIG.legend_above(
            ax1, [l1, l2, l3], ["RMS Coefficients", r"RMS Empirical Uncertainty (1$\sigma$)", "SNR"],
            ncol=3, fontsize=FIG.FS_NOTE,
        )
        CP.finish(fig, "power_spectrum_empirical_snr_logscale.pdf")
    else:
        FIG.legend_above(
            ax1, [l1, l2], ["RMS Coefficients", r"RMS Empirical Uncertainty (1$\sigma$)"],
            ncol=2, fontsize=FIG.FS_NOTE,
        )
        CP.finish(fig, "power_spectrum_empirical_nosnr.pdf")


# Coefficient matrices A[m, n-1], B[m, n-1] (printed) and their spectra
A, B = CH.unpack(fitted_params, n_n, n_m, verbose=True)
# plot_power_spectrum_with_empirical_cov(A, B, cov_matrix, n_n, n_m, False)
# CP.plot_coefficients_semilogy(A, B, n_n, n_m)
# CP.plot_coefficient_matrices(A, B)
CP.plot_spectrum_by_order(A, B, n_n, n_m)
# plot_uncertainty_power_spectrum(cov_matrix, n_n, n_m)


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
