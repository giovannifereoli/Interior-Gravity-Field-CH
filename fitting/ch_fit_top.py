"""
Which CH coefficients carry the field: a 25x25 fit of Eros in one cylinder, taken apart.

Fits the raw CH model (common/ch_raw.py) to the constant-density polyhedron's
acceleration and potential in one cylinder, as ch_fit_mov.py, then

* shows the coefficients (scatter and matrices) and the fit-error histograms
  (Gaussian and lognormal) and maps,
* propagates one trajectory backwards in the polyhedral and in the CH field and
  plots the state differences,
* splits the potential into its axial (m = 0), "symmetric" (m = n) and other
  modes and maps the error of each part alone,
* ranks the 20 largest coefficients.

Figures go to figures/ch_fit_top/.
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
from scipy.special import jv as BesselJ
import figstyle as FIG  # shared figure style (MCMC journal look)
from scipy.stats import lognorm

FIG_DIR = "figures/ch_fit_top"  # this script's figures
CP.OUTDIR = FIG_DIR  # ... and the shared plot functions' too
_os.makedirs(FIG_DIR, exist_ok=True)



# Meshes from https://github.com/darioizzo/geodesyNets/tree/master/3dmeshes
vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
vertices_lp, faces_lp = mesh_utility.read_pk_file("meshes/eros_lp.pk")
vertices, faces = np.array(vertices), np.array(faces)

# Define asteroid density
DENSITY = 1.0

# Define cylinder parameters
CYLINDER_CENTER = np.array([0.0, 0.0, 0.28])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in LU
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in LU
CYLINDER_ROTATION = np.eye(3)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate
ALPHA = 100  # Scaling parameter for the cylinder

# Define cylinder parameters (2)
"""
CYLINDER_CENTER = np.array([0.0, -0.3, 0])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in LU
CYLINDER_RADIUS = 0.08  # Radius of the cylinder in LU
CYLINDER_ROTATION = np.array(
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate
ALPHA = 100  # Scaling parameter for the cylinder
"""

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

##  Extract fitted parameters
# 1) SciPy's lsq_linear
# bounds = (-10, 10)  # Constrain coefficients
# result = lsq_linear(aug_A, aug_b, bounds=bounds, verbose=2)
# fitted_params = result.x

# 2) Numpy's lstsq
result = np.linalg.lstsq(aug_A, aug_b, rcond=None)
fitted_params = result[0]

# 3) Regularized least squares
# fitted_params = np.linalg.solve(
#    aug_A.T @ aug_A + 1e-18 * np.eye(aug_A.shape[1]), aug_A.T @ aug_b
# )

# 4) SVD-based least squares (as 2ish)
# U, Sigma, Vt = np.linalg.svd(aug_A, full_matrices=False)
# Sigma_inv = np.diag(1 / Sigma * (Sigma > 1e-10))
# fitted_params = Vt.T @ Sigma_inv @ U.T @ aug_b

# (data/fitted_params_both.npy, read by ch_uq.py, is written by ch_fit_mov.py only,
# next to the covariance it goes with)
print("Fitted parameters for cylindrical acceleration fitting:", fitted_params)


# Coefficient matrices A[m, n-1], B[m, n-1] (printed) and their plots
A, B = CH.unpack(fitted_params, n_n, n_m, verbose=True)
CP.plot_coefficients_semilogy(A, B, n_n, n_m)
CP.plot_coefficient_matrices(A, B)

## Plot percentage error


def plot_histogram_with_lognormal(data, title="Log-Normal Fit"):
    """
    Histogram of `data` with its log-normal fit (anchored at zero, loc = 0: the
    maximum-likelihood Gaussian in ln x), in the shared house look, and print the
    fit's parameters in log space and its mean and standard deviation in linear space.

    Args:
        data: (N,) positive values (relative errors [%]).
        title: names the error ('Acceleration Error - LogNormal' -> x label
            'Relative Acceleration Error') and the file histo_lognormal_<title>.pdf.
    """
    quantity = title.split(" - ")[0]
    CP.error_histogram(data, quantity, "lognormal", f"histo_lognormal_{CP._slug(title)}.pdf")

    # Fit parameters (scipy's MLE with loc = 0: mu = mean ln x, sigma = std ln x)
    shape, loc, scale = lognorm.fit(data, floc=0)
    mu, sigma = np.log(scale), shape
    original_mean = np.exp(mu + (sigma**2) / 2)
    original_std = np.sqrt(np.exp(2 * mu + sigma**2) * (np.exp(sigma**2) - 1))
    print(f"Log-Normal Parameters (Log Space): μ = {mu:.6f}, σ = {sigma:.6f}")
    print(
        f"Original Space Parameters: Mean = {original_mean:.6f}, Std Dev = {original_std:.6f}"
    )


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
CP.plot_histogram_with_gaussian(percentage_acceleration_error, title="Acceleration Error")
plot_histogram_with_lognormal(
    percentage_acceleration_error, title="Acceleration Error - LogNormal"
)


# Plot error distribution in the cylinder
CP.plot_error_on_cylinder(
    cylinder_points, percentage_acceleration_error, vertices, faces, title="Acceleration Error"
)

## Study on potential

# Calculate percentage error
fitted_potentials = A_pot @ fitted_params
percentage_error = 100 * np.abs((fitted_potentials - b_pot) / b_pot)
print("Percentage Error:", percentage_error)

# Call the function to plot the histogram with Gaussian fit
CP.plot_histogram_with_gaussian(percentage_error, title="Potential Error")


# Call the function to plot the percentage error
CP.plot_error_on_cylinder(cylinder_points, percentage_error, vertices, faces, title="Potential Error")


## Compare Trajectories


# Initial conditions
""" Final State:
        -5.45118663e-02,
        -6.08104828e-02,
        7.29726385e-01,
        9.74202292e-07,
        1.09203903e-06,
        -7.28180036e-06,"""
initial_position = np.array([0.0, 0.0, 0.27])  # Adjust as needed
initial_velocity = np.array([1e-6, 1e-6, -0.00001])  # Adjust as needed
t_span = np.linspace(0, -55000, 100)

# CH (25x25) and polyhedral accelerations as functions of position, for the propagator
acceleration_fitted = CH.acc_cart_fn(CYL, fitted_params, n_n, n_m)
acceleration_poly = CH.poly_acc_fn(evaluable_eros)

# Propagate trajectories using SciPy's ODE solver (backwards; tolerances 1e-6)
print("Propagating trajectories...")
print("  - Fitted Model")
t_fitted, y_fitted = CH.propagate(
    initial_position, initial_velocity, acceleration_fitted, t_span, rtol=1e-6, atol=1e-6
)
print(" Done with fitted model.")
print("  - Poly Model")
t_poly, y_poly = CH.propagate(
    initial_position, initial_velocity, acceleration_poly, t_span, rtol=1e-6, atol=1e-6
)
print(" Done with constant-density polyhedron model.")

# Plot trajectories
CP.plot_trajectories(t_poly, y_poly, t_fitted, y_fitted, vertices, faces, CYL,
                     label=f"Interior Cylindrical Harmonics ({n_n}x{n_m})")


# Differences between the constant-density polyhedron and fitted trajectories
CP.plot_trajectory_differences(
    t_poly, y_poly, {f"{n_n}x{n_m}": y_fitted}, fname="trajectory_differences.pdf"
)


# Show plots
plt.show()


## Analayze Contributions


def compute_potential_by_harmonic_type(points, fitted_params, n_n, n_m, harmonic_type):
    """
    Compute the potential using only specified harmonic types.

    Args:
        points: Cartesian points (N, 3).
        fitted_params: Fitted coefficients (1D array).
        n_n, n_m: Truncation parameters.
        harmonic_type: 'Axial', 'AzimuthalSym', or 'AzimuthalASym'.

    Returns:
        Potential at each point (N,).
    """
    R_alpha = CYL.R_alpha  # alpha R
    rho, phi, z = CH.to_local(CYL, points)  # cylinder-frame coordinates
    potential = np.zeros(len(points))

    idx = 0  # p[idx] = A_mn, p[idx + 1] = B_mn
    for m in range(n_m):
        for n in range(1, n_n + 1):
            k_mn = CH.bessel_zero(m, n)  # n-th zero of J_m

            # Cylindrical basis function components
            exp_term = np.exp(-k_mn * z / R_alpha)
            bessel_j = BesselJ(m, k_mn * rho / R_alpha)
            cos_m_phi = np.cos(m * phi)
            sin_m_phi = np.sin(m * phi)

            # Filter contributions based on harmonic type
            if harmonic_type == "Axial" and m == 0:
                potential += exp_term * bessel_j * fitted_params[idx]
            elif harmonic_type == "AzimuthalSym" and m == n:
                potential += (
                    exp_term
                    * bessel_j
                    * (
                        fitted_params[idx] * cos_m_phi
                        + fitted_params[idx + 1] * sin_m_phi
                    )
                )
            elif harmonic_type == "AzimuthalASym" and m != 0 and m != n:
                potential += (
                    exp_term
                    * bessel_j
                    * (
                        fitted_params[idx] * cos_m_phi
                        + fitted_params[idx + 1] * sin_m_phi
                    )
                )

            idx += 2

    return potential


def compute_potential_error_contributions(
    points, fitted_params, n_n, n_m, ground_truth_potentials
):
    """
    Compute percentage error for Axial, AzimuthalSym, and AzimuthalASym contributions.

    Args:
        points: Cartesian points (N, 3).
        fitted_params: Fitted coefficients (1D array).
        n_n, n_m: Truncation parameters.
        ground_truth_potentials: Ground-truth gravitational potentials (N,).

    Returns:
        errors: Dictionary with percentage errors for 'Axial', 'AzimuthalSym', and 'AzimuthalASym'.
    """
    errors = {}

    for harmonic_type in ["Axial", "AzimuthalSym", "AzimuthalASym"]:
        # Compute potential for the harmonic type
        potential_harmonic = compute_potential_by_harmonic_type(
            points, fitted_params, n_n, n_m, harmonic_type
        )

        # Calculate percentage error
        error = np.abs(potential_harmonic - ground_truth_potentials) / np.abs(
            ground_truth_potentials
        )
        errors[harmonic_type] = 100 * error  # Convert to percentage

    return errors


HARMONIC_NAMES = {  # panel keys of the potential-error figure
    "Axial": "Axial ($m = 0$)",
    "AzimuthalSym": "Azimuthal ($m = n$)",
    "AzimuthalASym": r"Azimuthal ($m \neq 0, n$)",
}


def plot_potential_error_cylinder(points, errors):
    """
    Relative potential error of each harmonic family alone at the sample points,
    over the stone asteroid: one 3-D panel per family, a log colour bar under each
    (the families' errors differ by orders of magnitude).

    Args:
        points: Cartesian points (N, 3).
        errors: Dictionary with percentage errors for each harmonic type.
    """
    from matplotlib.colors import LogNorm

    fig = plt.figure(figsize=(7.5, 2.9))
    n = len(errors)
    axes, caxes = [], []
    for i, (harmonic_type, error) in enumerate(errors.items()):
        ax = FIG.new_3d(fig, [i / n, 0.22, 1.0 / n, 0.78])
        e = np.asarray(error, float)
        pos = e[e > 0]
        sc = CP.error_on_cylinder(
            ax, points, e, vertices, faces, norm_=LogNorm(pos.min(), pos.max()), s=1.6
        )
        cax = fig.add_axes([i / n + 0.05, 0.1, 0.8 / n, 0.03])
        CP._colorbar(
            fig, sc, cax,
            HARMONIC_NAMES.get(harmonic_type, harmonic_type) + ": Error  " + CP.PCT,
            orientation="horizontal",
        )
        if i < n - 1:
            ax.set_zlabel("")  # one z label, on the last panel
        axes.append(ax)
        caxes.append(cax)

    def attach(boxes):
        """Each colour bar centred under its panel's drawn box (figure inches)."""
        W, H = fig.get_size_inches()
        for bb, cax in zip(boxes, caxes):
            w = 0.7 * bb.width
            cax.set_position([(bb.x0 + 0.5 * (bb.width - w)) / W, (bb.y0 - 0.16) / H, w / W, 0.06 / H])

    crop = CP.fit_3d_axes(fig, axes, CP.TEXTWIDTH, attach, decorations=caxes)
    FIG.save(fig, f"{FIG_DIR}/potential_error_by_harmonic_type.pdf", bbox_inches=crop)


# Compute potential errors for each harmonic type
potential_errors = compute_potential_error_contributions(
    cylinder_points, fitted_params, n_n, n_m, structured_results["potential"]
)

# Plot the potential error cylinders
plot_potential_error_cylinder(cylinder_points, potential_errors)

## Analyze Contributions


def extract_top_coefficients(fitted_params, n_n, n_m, top_n=20):
    """
    Extract the top N largest coefficients (A_mn, B_mn) sorted by magnitude.

    Args:
        fitted_params: Flattened array of fitted coefficients (1D array).
        n_n: Number of terms in the n series (truncation parameter).
        n_m: Number of terms in the m series.
        top_n: Number of top coefficients to extract.

    Returns:
        top_coefficients: List of tuples [(m, n, type, magnitude)] sorted by magnitude.
    """
    coefficients = []
    idx = 0
    for m in range(n_m):
        for n in range(1, n_n + 1):
            # Extract A_mn and B_mn
            A_mn = fitted_params[idx]
            B_mn = fitted_params[idx + 1]
            coefficients.append((m, n, "A", A_mn))
            coefficients.append((m, n, "B", B_mn))
            idx += 2

    # Sort by magnitude
    coefficients = sorted(coefficients, key=lambda x: abs(x[3]), reverse=True)
    return coefficients[:top_n]


def plot_top_coefficients(top_coefficients):
    """
    The largest coefficients by magnitude, labelled A_{m,n} / B_{m,n}: A in BLUE,
    B in VERMILLION (the house colours of the two families).

    Args:
        top_coefficients: List of tuples [(m, n, type, magnitude)].
    """
    from matplotlib.patches import Patch

    labels = [rf"$\mathscr{{{t}}}_{{{m},{n}}}$" for m, n, t, _ in top_coefficients]
    magnitudes = [abs(c[3]) for c in top_coefficients]
    cols = [FIG.BLUE if t == "A" else FIG.VERMILLION for _, _, t, _ in top_coefficients]

    k = int(np.floor(np.log10(max(magnitudes))))  # power of ten in the axis label
    fig, ax = plt.subplots(figsize=CP.FULL, layout="constrained")
    ax.bar(range(len(magnitudes)), np.array(magnitudes) / 10.0**k, 0.72, color=cols, edgecolor="w",
           lw=0.3, zorder=3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=FIG.FS_NOTE)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Coefficient  (Ranked by Magnitude)")
    ax.set_ylabel(rf"Coefficient Magnitude  [$10^{{{k}}}$]")
    CP.ygrid(ax)
    FIG.legend_above(
        ax, [Patch(fc=FIG.BLUE, ec="w"), Patch(fc=FIG.VERMILLION, ec="w")],
        [r"$|\mathscr{A}_{mn}|$", r"$|\mathscr{B}_{mn}|$"], ncol=2, fontsize=FIG.FS_NOTE,
        handlelength=1.0,
    )
    CP.finish(fig, "top_coefficients.pdf")


# Extract the top 20 coefficients
top_coefficients = extract_top_coefficients(fitted_params, n_n, n_m, top_n=20)

# Plot the top coefficients
plot_top_coefficients(top_coefficients)

# Print the top coefficients for inspection
print("Top Coefficients:")
for m, n, t, value in top_coefficients:
    print(f"{t}_{m},{n}: {value:.6e}")
