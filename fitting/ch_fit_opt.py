"""
Optimal cylinder scale alpha for the 25x25 CH fit of Eros (CMDA chapter: alpha* = 12.1865).

The CH radial scale is R_alpha = alpha R.  For the cylinder, samples and polyhedral
data of ch_fit_mov.py, this script minimises over alpha in [1, 1e6] the squared
residual of the joint acceleration + potential least-squares fit (bounded scalar
search, xatol 1e-12) and prints the optimum.  No figures.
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
from scipy.optimize import minimize_scalar


# Meshes from https://github.com/darioizzo/geodesyNets/tree/master/3dmeshes
vertices, faces = mesh_utility.read_pk_file("meshes/eros.pk")
vertices_lp, faces_lp = mesh_utility.read_pk_file("meshes/eros_lp.pk")
vertices, faces = np.array(vertices), np.array(faces)

# Define asteroid density
DENSITY = 1.0

# 1) No rotation
CYLINDER_CENTER = np.array([0.0, 0.0, 0.28])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in meters
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in meters
CYLINDER_ROTATION = np.eye(3)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate

# 2) as before,Rotation x-axis
"""'
CYLINDER_CENTER = np.array([-0.1, -0.28, 0])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in meters
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in meters
CYLINDER_ROTATION = np.array(
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate
"""

# 3) as before,Rotation x-axis
"""
CYLINDER_CENTER = np.array([-1.26, 0, 0])  # Center of the cylinder base in XYZ
CYLINDER_HEIGHT = 0.5  # Height of the cylinder in meters
CYLINDER_RADIUS = 0.1  # Radius of the cylinder in meters
CYLINDER_ROTATION = np.array(
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
)  # Rotation matrix (identity matrix by default)
NUM_POINTS = 1000  # Number of points to generate
"""

# Constant-density polyhedron (the truth)
evaluable_eros = CH.polyhedron(vertices, faces, DENSITY)


# Generate dataset points within the cylindrical volume
cylinder_points = CH.sample_points(
    CH.Cylinder(CYLINDER_CENTER, CYLINDER_RADIUS, CYLINDER_HEIGHT, CYLINDER_ROTATION), NUM_POINTS
)

# Polyhedral potential, acceleration and gradient tensor at the samples
structured_results = CH.sample_gravity(evaluable_eros, cylinder_points)


def compute_error_for_alpha(alpha, n_n=25, n_m=25):
    """
    Squared residual of the joint acceleration + potential CH fit at scale alpha.

    Args:
        alpha: cylinder scale (R_alpha = alpha R).
        n_n, n_m: truncation.

    Returns:
        sum of squared residuals of the stacked (acceleration, potential) system.
    """
    cyl = CH.Cylinder(CYLINDER_CENTER, CYLINDER_RADIUS, CYLINDER_HEIGHT, CYLINDER_ROTATION, alpha=alpha)
    points = structured_results["points"]
    cyl_acc = CH.cart_to_cyl_acc(cyl, points, structured_results["acceleration"])
    A_acc, b_acc = CH.acc_system(cyl, points, cyl_acc, n_n, n_m)
    A_pot, b_pot = CH.pot_system(cyl, points, structured_results["potential"], n_n, n_m)

    # Joint least squares (the B_0n columns are zero; lstsq leaves them at 0)
    aug_A = np.vstack([A_acc, A_pot])
    aug_b = np.hstack([b_acc, b_pot])
    fitted_params = np.linalg.lstsq(aug_A, aug_b, rcond=None)[0]
    return np.sum((aug_A @ fitted_params - aug_b) ** 2)


error_function = lambda alpha: compute_error_for_alpha(alpha)  # objective in alpha

res = minimize_scalar(
    error_function,
    bounds=(1, 1e6),
    method="bounded",
    options={"xatol": 1e-12, "disp": True},
)
optimal_alpha = res.x
minimum_error = res.fun
print(f"Optimal alpha: {optimal_alpha}")
print(f"Minimum error: {minimum_error}")
