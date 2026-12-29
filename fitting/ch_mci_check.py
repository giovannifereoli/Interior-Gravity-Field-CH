"""
CH coefficients by projection (Monte Carlo integration) instead of least squares.

Uses the orthogonality of the Bessel modes to compute A_mn, B_mn of the
polyhedral potential of Eros as integrals over the cylinder, estimated by Monte
Carlo on NUM_POINTS uniform samples (monte_carlo_integration).  Alternatives kept
for reference: adaptive quadrature (compute_coefficients_nquad, slow) and an
integral over the extended lid z = H, rho < alpha R (monte_carlo_integration_surface).
The coefficients are then used to predict the potential at the samples, and the
relative error is plotted (figures/ch_mci_check/).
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
from tqdm import tqdm
from scipy.special import jv as BesselJ
import scipy.integrate as integrate
import matplotlib.pyplot as plt
import figstyle as FIG  # shared figure style (MCMC journal look)

CP.OUTDIR = "figures/ch_mci_check"  # this script's figures

# TODO: integral should be within o and alpha * R
# TODO: you're using monte carlo integration ....


# Meshes from https://github.com/darioizzo/geodesyNets/tree/master/3dmeshes
vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
vertices_lp, faces_lp = mesh_utility.read_pk_file("meshes/eros_lp.pk")
vertices, faces = np.array(vertices), np.array(faces)

# Define asteroid density
DENSITY = 1.0

# Define cylinder parameters
CYLINDER_CENTER = np.array([0.0, 0.0, 0.28])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in meters
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in meters
ALPHA = 100  # scaling parameter
CYLINDER_ROTATION = np.eye(3)  # Rotation matrix (identity matrix by default)


def random_rotation_matrix():
    """Random proper rotation (QR of a Gaussian matrix, det = +1)."""
    # Generate a random 3x3 matrix.
    A = np.random.randn(3, 3)
    # Perform QR decomposition on A.
    Q, R = np.linalg.qr(A)
    # Ensure that Q is a proper rotation matrix with det(Q)=1.
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


# CYLINDER_ROTATION = random_rotation_matrix()

# CYLINDER_ROTATION = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])

NUM_POINTS = 1000  # Number of points to generate


# Constant-density polyhedron (the truth) and the cylinder of the CH model
evaluable_eros = CH.polyhedron(vertices, faces, DENSITY)
CYL = CH.Cylinder(CYLINDER_CENTER, CYLINDER_RADIUS, CYLINDER_HEIGHT, CYLINDER_ROTATION, alpha=ALPHA)


# Generate dataset points within the cylindrical volume
cylinder_points = CH.sample_points(CYL, NUM_POINTS)


# Modified random point generator for the extended_lid domain:
def generate_points_in_cylinder_extended_lid(
    center, radius, height, rotation, num_points
):
    """
    Points uniformly distributed on the extended lid of the cylinder: the disk
    z_local = CYLINDER_HEIGHT, rho <= ALPHA radius (the integration domain of
    monte_carlo_integration_surface).  Same arguments and seed as ch_raw.sample_points.
    """
    np.random.seed(1)  # For reproducibility
    theta = np.random.uniform(0, 2 * np.pi, num_points)
    # Sample radius from 0 to ALPHA * radius
    r = np.sqrt(np.random.uniform(0, (ALPHA * radius) ** 2, num_points))
    z = CYLINDER_HEIGHT + 0 * np.random.uniform(0, 2 * np.pi, num_points)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    local_points = np.column_stack((x, y, z))
    rotated_points = local_points @ rotation.T
    translated_points = rotated_points + center
    return translated_points


# Use the extended_lid generator for Monte Carlo integration:
extended_lid_cylinder_points = generate_points_in_cylinder_extended_lid(
    CYLINDER_CENTER, CYLINDER_RADIUS, CYLINDER_HEIGHT, CYLINDER_ROTATION, NUM_POINTS
)

# Polyhedral potential, acceleration and gradient tensor at the samples
structured_results = CH.sample_gravity(evaluable_eros, cylinder_points)

# ... and on the extended lid
structured_extended_lid_results = CH.sample_gravity(evaluable_eros, extended_lid_cylinder_points)


# Generate the matrix A and vector b
n_n, n_m = 20, 20  # Truncation parameters
num_params = 2 * n_n * n_m  # Updated for two coefficients per term (A and B)
points = structured_results["points"]
potentials = structured_results["potential"]
A_mat, b = CH.pot_system(CYL, points, potentials, n_n, n_m)  # potential design matrix


# Monte Carlo Integration for Coefficients
def monte_carlo_integration(n_n, n_m, points, potentials):
    """
    A_mn, B_mn as Monte Carlo estimates of the projection integrals of the
    potential on the Bessel modes over the cylinder volume.

    Args:
        n_n, n_m: truncation.
        points: (N, 3) uniform samples of the cylinder.
        potentials: (N,) potential at the samples.

    Returns:
        A_mn, B_mn: (n_m, n_n) coefficient matrices.
    """
    A_mn, B_mn = np.zeros((n_m, n_n)), np.zeros((n_m, n_n))
    volume = np.pi * CYLINDER_RADIUS**2 * CYLINDER_HEIGHT
    k = CH.bessel_zero  # k(m, n): n-th zero of J_m

    transformed_points = (points - CYLINDER_CENTER) @ CYLINDER_ROTATION.T
    rho, phi, z = (
        np.linalg.norm(transformed_points[:, :2], axis=1),
        np.arctan2(transformed_points[:, 1], transformed_points[:, 0]),
        transformed_points[:, 2],
    )

    for m in tqdm(range(n_m), desc="Monte Carlo Integration: m-loop"):
        for n in range(1, n_n + 1):
            k_mn = k(m, n)
            J_mn_squared = BesselJ(m + 1, k_mn) ** 2
            R_alpha = ALPHA * CYLINDER_RADIUS

            J_values = BesselJ(m, k_mn * rho / (R_alpha))
            exp_values = np.exp(k_mn * z / (R_alpha))
            cos_values, sin_values = np.cos(m * phi), np.sin(m * phi)

            A_mn_integral = (
                volume
                * np.sum(rho * potentials * J_values * cos_values * exp_values)
                / len(points)
            )
            B_mn_integral = (
                volume
                * np.sum(rho * potentials * J_values * sin_values * exp_values)
                / len(points)
            )

            # Angular normalization: 2π for m = 0, π for m >= 1.
            THETA_COS = 2 * np.pi if m == 0 else np.pi
            THETA_SIN = np.inf if m == 0 else np.pi

            A_mn[m, n - 1] = (
                2
                / (
                    THETA_COS
                    * CYLINDER_HEIGHT
                    * (ALPHA * CYLINDER_RADIUS) ** 2
                    * J_mn_squared
                )
            ) * A_mn_integral
            B_mn[m, n - 1] = (
                2
                / (
                    THETA_SIN
                    * CYLINDER_HEIGHT
                    * (ALPHA * CYLINDER_RADIUS) ** 2
                    * J_mn_squared
                )
            ) * B_mn_integral

    return A_mn, B_mn


# Efficient nquad-based coefficient computation
def compute_coefficients_nquad(n_n, n_m, unused_points, unused_potentials):
    """
    A_mn, B_mn from the same projection integrals as monte_carlo_integration,
    by adaptive quadrature (scipy nquad) of the polyhedral potential: exact but slow.
    The points and potentials arguments are unused (same signature).
    """
    A_mn, B_mn = np.zeros((n_m, n_n)), np.zeros((n_m, n_n))
    total_evals = n_m * n_n
    progress_bar = tqdm(total=total_evals, desc="nquad Integration", unit="evals")

    def Phi_alpha(rho, phi, z):
        """Evaluates the gravitational potential at cylindrical coordinates (rho, phi, z)."""
        x = rho * np.cos(phi)
        y = rho * np.sin(phi)
        cartesian_point = np.array([x, y, z]) @ CYLINDER_ROTATION + CYLINDER_CENTER
        potential, _, _ = evaluable_eros(
            computation_points=cartesian_point, parallel=False
        )
        return potential

    def integrand_A(rho, phi, z, m, n):
        """Integrand of the A_mn projection: rho Phi J_m(k rho / R_alpha) cos(m phi) exp(k z / R_alpha)."""
        k_mn = CH.bessel_zero(m, n)
        R_alpha = ALPHA * CYLINDER_RADIUS
        return (
            rho
            * Phi_alpha(rho, phi, z)
            * BesselJ(m, k_mn * rho / R_alpha)
            * np.cos(m * phi)
            * np.exp(k_mn * z / R_alpha)
        )

    def integrand_B(rho, phi, z, m, n):
        """Integrand of the B_mn projection: rho Phi J_m(k rho / R_alpha) sin(m phi) exp(k z / R_alpha)."""
        k_mn = CH.bessel_zero(m, n)
        R_alpha = ALPHA * CYLINDER_RADIUS
        return (
            rho
            * Phi_alpha(rho, phi, z)
            * BesselJ(m, k_mn * rho / R_alpha)
            * np.sin(m * phi)
            * np.exp(k_mn * z / R_alpha)
        )

    for m in range(n_m):
        for n in range(1, n_n + 1):
            k_mn = CH.bessel_zero(m, n)
            J_mn_squared = BesselJ(m + 1, k_mn) ** 2
            R_alpha = ALPHA * CYLINDER_RADIUS
            A_mn_integral, _ = integrate.nquad(
                integrand_A,
                [[0, CYLINDER_RADIUS], [0, 2 * np.pi], [0, CYLINDER_HEIGHT]],
                args=(m, n),
            )
            B_mn_integral, _ = integrate.nquad(
                integrand_B,
                [[0, CYLINDER_RADIUS], [0, 2 * np.pi], [0, CYLINDER_HEIGHT]],
                args=(m, n),
            )

            # Angular normalization: 2π for m = 0, π for m >= 1.
            THETA_COS = 2 * np.pi if m == 0 else np.pi
            THETA_SIN = np.inf if m == 0 else np.pi

            A_mn[m, n - 1] = (
                2 / (THETA_COS * CYLINDER_HEIGHT * (R_alpha) ** 2 * J_mn_squared)
            ) * A_mn_integral
            B_mn[m, n - 1] = (
                2 / (THETA_SIN * CYLINDER_HEIGHT * (R_alpha) ** 2 * J_mn_squared)
            ) * B_mn_integral
            progress_bar.update(1)

    progress_bar.close()
    return A_mn, B_mn


def monte_carlo_integration_surface(n_n, n_m, points, potentials):
    """
    A_mn, B_mn from a Monte Carlo projection over the extended lid (z = H,
    rho <= alpha R), compensating the modes' exp(-k z / R_alpha) decay at z = H.

    Args:
        n_n, n_m: truncation.
        points: (N, 3) uniform samples of the lid.
        potentials: (N,) potential at the samples.

    Returns:
        A_mn, B_mn: (n_m, n_n) coefficient matrices.
    """
    # Allocate coefficient matrices.
    A_mn, B_mn = np.zeros((n_m, n_n)), np.zeros((n_m, n_n))

    # Integration over the top surface (area of a circle)
    area = np.pi * (ALPHA * CYLINDER_RADIUS) ** 2
    k = CH.bessel_zero  # k(m, n): n-th zero of J_m

    # Transform points to cylindrical coordinates.
    transformed_points = (points - CYLINDER_CENTER) @ CYLINDER_ROTATION.T
    rho = np.linalg.norm(transformed_points[:, :2], axis=1)
    phi = np.arctan2(transformed_points[:, 1], transformed_points[:, 0])

    # Loop over the (m,n) modes.
    for m in tqdm(range(n_m), desc="Monte Carlo Integration: m-loop"):
        for n in range(1, n_n + 1):
            k_mn = k(m, n)
            R_alpha = ALPHA * CYLINDER_RADIUS
            J_mn_squared = BesselJ(m + 1, k_mn) ** 2

            # Evaluate the radial part of the basis function.
            J_values = BesselJ(m, k_mn * rho / R_alpha)
            # Compensate for the forward model’s exp(k_mn*L/R_alpha)
            comp_factor = np.exp(k_mn * CYLINDER_HEIGHT / R_alpha)
            cos_values = np.cos(m * phi)
            sin_values = np.sin(m * phi)

            # Monte Carlo estimate of the projection integrals over the disk.
            A_mn_integral = (
                area * np.sum(rho * potentials * J_values * cos_values) / len(points)
            )
            B_mn_integral = (
                area * np.sum(rho * potentials * J_values * sin_values) / len(points)
            )

            # Angular normalization: 2π for m = 0, π for m >= 1.
            THETA_COS = 2 * np.pi if m == 0 else np.pi
            THETA_SIN = np.inf if m == 0 else np.pi

            # Normalize the coefficients using the Bessel orthogonality relation.
            A_mn[m, n - 1] = (
                2
                * comp_factor
                / (THETA_COS * (ALPHA * CYLINDER_RADIUS) ** 2 * J_mn_squared)
            ) * A_mn_integral
            B_mn[m, n - 1] = (
                2
                * comp_factor
                / (THETA_SIN * (ALPHA * CYLINDER_RADIUS) ** 2 * J_mn_squared)
            ) * B_mn_integral

    return A_mn, B_mn


A_mn, B_mn = monte_carlo_integration(
    n_m,
    n_n,
    structured_results["points"],
    structured_results["potential"],
)


"""
A_mn, B_mn = monte_carlo_integration_surface(
    n_m,
    n_n,
    structured_extended_lid_results["points"],
    structured_extended_lid_results["potential"],
)"""


# Calculate percentage error
fitted_params = CH.pack(A_mn, B_mn)  # ch_raw layout
fitted_potentials = 100 * A_mat @ fitted_params
percentage_error = 100 * np.abs((fitted_potentials - b) / b)
print("Percentage Error:", percentage_error)


# Coefficients: scatter against the order, and as matrices
CP.plot_coefficients_semilogy(A_mn, B_mn, n_n, n_m)
CP.plot_coefficient_matrices(A_mn, B_mn)

## Plot percentage error


# Call the function to plot the histogram with Gaussian fit
CP.plot_histogram_with_gaussian(percentage_error, title="Potential Error")


# Call the function to plot the percentage error
CP.plot_error_on_cylinder(cylinder_points, percentage_error, vertices, faces, title="Potential Error")
plt.show()
